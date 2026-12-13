"""Small real-kernel tests with private independent runs of the public forward solver."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, HancockSolver, MUSCLEulerSolver


def case(method, *, perturb=0., device="cpu", mode="sparse", mixed=False, predictor=None):
    ny, nx = 5, 12
    rng = np.random.default_rng(3424)
    n = ny*nx
    h = rng.uniform(.09, .2, (ny, nx))
    bed = rng.uniform(-.01, .01, h.shape)
    q = np.column_stack([h.ravel(), rng.uniform(-.02, .02, n), rng.uniform(-.02, .02, n)])
    d = dict(q=rng.normal(size=(n, 3))*.05, manning=rng.normal(size=n)*.012,
             rain_rates=rng.normal(size=3)*.004, multiplier=rng.normal(size=n)*.3,
             fd=rng.normal(size=n)*.002, conductivity=rng.normal(size=n)*.0001,
             f0=rng.normal(size=n)*.0001)
    opts = {}
    if mixed:
        opts["manning_precision"] = "fp32_power"
    if predictor is not None:
        opts["flux_precision"] = "fp32_wet"
        opts["predictor_precision"] = predictor
    s = method(nx=nx, ny=ny, dx=1., dy=.9, bed_elevation=bed, active_mask=np.ones_like(h),
               manning_n=.03+perturb*d["manning"].reshape(h.shape), maximum_dt=.02,
               device=device, execution_mode=mode, **opts)
    s.q.assign(q + perturb*d["q"])
    s.set_rainfall_hyetograph(times_s=[0., .075, 1.],
                              rates_m_s=np.array([.002, .003, .001])+perturb*d["rain_rates"])
    s.set_rainfall_spatial_multiplier(multiplier=1.+perturb*d["multiplier"].reshape(h.shape))
    s.set_exponential_infiltration(f0=.001+perturb*d["f0"].reshape(h.shape),
                                   fd=.002+perturb*d["fd"].reshape(h.shape),
                                   conductivity=.0001+perturb*d["conductivity"].reshape(h.shape))
    rows = [Observation(.06, np.arange(n)), Observation(.13, [1, 12, 17], "q", 1),
            Observation(.13, [2, 11, 19], "volume_x"), Observation(.13, [8, 9], "flux_y"),
            Observation(.13, [3, 8], "soil"), Observation(.13, [9, 5, 41])]
    return s, rows, d, rng.normal(size=n+13)


def forward(s):
    while s.time < .06:
        s.step(remaining_time=.06-s.time)
    depths = s.q.numpy()[:, 0].copy()
    while s.time < .13:
        s.step(remaining_time=.13-s.time)
    f = s._fields
    return np.concatenate([depths, s.q.numpy()[[1, 12, 17], 1], f["volume_x"].numpy()[[2, 11, 19]],
                           f["flux_y"].numpy()[[8, 9], 0], f["soil"].numpy()[[3, 8]],
                           s.q.numpy()[[9, 5, 41], 0]])


@pytest.mark.parametrize("method,mode", [(HancockSolver, "sparse"), (FV2Solver, "dynamic"),
                                         (FullSWESolver, "sparse"), (MUSCLEulerSolver, "dense")])
def test_discrete_sweep(method, mode):
    solver, rows, d, w = case(method, mode=mode)
    m = HydraulicLinearization(solver, rows, checkpoint_budget=3)
    np.testing.assert_array_equal(m.replay(), m.predictions)
    tangent = m.jvp(d)
    grad = m.vjp(w, fields=d)
    np.testing.assert_allclose(tangent @ w, sum(np.sum(v*grad[k]) for k, v in d.items()), atol=2.e-13)
    assert m.diagnostics["checkpoints"] <= 3
    np.testing.assert_array_equal(tangent, m.jvp(d))
    errors = []
    for eps in [2.e-5, 2.e-6]:
        hi = forward(case(method, mode=mode, perturb=eps)[0])
        lo = forward(case(method, mode=mode, perturb=-eps)[0])
        np.testing.assert_allclose((hi-lo)/(2*eps), tangent, rtol=1.e-6, atol=2.e-9)
        errors.append(abs((hi-m.predictions) @ w - eps*(tangent @ w)))
    assert errors[-1] < .03*errors[0] + 1.e-14


def test_hancock_stage_and_repeated_gauges():
    def stage(level, mode):
        s = case(HancockSolver, mode=mode, mixed=True)[0]
        types = np.zeros((s.ny, s.nx+1), int)
        types[:, 0] = 3
        s.set_boundary_type_qx(boundary_type=types)
        s.set_stage_series(axis="x", series=([0., .05, 1.], level))
        return s

    levels = np.array([.18, .19, .16])
    d = np.array([.04, -.03, .02])
    rows = [Observation(.12, [0, 12, 12])]
    values = []
    for count, mode in ((1, "dense"), (4, "tiles")):
        m = HydraulicLinearization(stage(levels, mode), rows, checkpoint_budget=count)
        np.testing.assert_array_equal(m.predictions, m.replay())
        v = m.jvp({"levels_x": d})
        g = m.vjp([1., -.1, -.4], fields=["levels_x"])["levels_x"]
        np.testing.assert_allclose(g @ d, v[0]-.5*v[1], atol=2.e-10)
        values.append(v)
    np.testing.assert_allclose(*values, rtol=1.e-11)
    reference = []
    for eps in (-1.e-4, 1.e-4):
        s = stage(levels+eps*d, "dense")
        while s.time < .12:
            s.step(remaining_time=.12-s.time)
        reference.append(s.q.numpy()[[0, 12, 12], 0])
    np.testing.assert_allclose(v, (reference[1]-reference[0])/2.e-4, atol=1.e-7, rtol=1.e-5)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_cuda():
    results = []
    for device in ("cpu", "cuda"):
        s, rows, d, w = case(HancockSolver, device=device)
        m = HydraulicLinearization(s, rows)
        results.append(np.concatenate([m.predictions, m.jvp(d), m.vjp(w, fields=["q"])["q"].ravel()]))
    np.testing.assert_allclose(*results, rtol=1.e-9, atol=1.e-11)



def test_dry_floodplain_and_cfl_schedule():
    from benchmarks.hydraulic_adjoint import measure

    r = measure(12, 36, "tiles", duration=.63, maximum_dt=.5, checkpoints=2)
    assert r["replay_error"] == 0. and r["checkpoint_recomputations"] > 0
    np.testing.assert_allclose(r["jvp"], r["frozen_fd"], atol=2.e-10, rtol=1.e-5)
    assert np.isfinite(r["adaptive_fd"])

def test_saved_window_and_budget_agree():
    answers = []
    for budget in (2, 32):
        s, rows, d, w = case(HancockSolver, mode="dynamic")
        path = HydraulicLinearization(s, rows, checkpoint_budget=budget)
        answers.append(path.vjp(w, fields=d))
        assert (path.diagnostics["checkpoint_recomputations"] == 0) == (budget == 32)
    for key in d:
        np.testing.assert_array_equal(answers[0][key], answers[1][key])


@pytest.mark.parametrize("predictor", ["fp64", "fp32_advection"])
def test_mixed_wet_contact(predictor):
    def build(delta):
        return case(HancockSolver, mode="tiles", perturb=delta, mixed=True, predictor=predictor)

    solver, rows, direction, weights = build(0.)
    m = HydraulicLinearization(solver, rows, checkpoint_budget=3)
    np.testing.assert_array_equal(m.replay(), m.predictions)
    tangent = m.jvp(direction)
    grad = m.vjp(weights, fields=direction)
    product = sum(np.sum(v * grad[key]) for key, v in direction.items())
    np.testing.assert_allclose(product, tangent @ weights, rtol=2.e-7, atol=1.e-9)
    # Smaller perturbations are dominated by the FP32 rounding staircase.
    eps = 3.e-5
    fd = (forward(build(eps)[0]) - forward(build(-eps)[0])) / (2 * eps)
    assert np.linalg.norm(fd - tangent) / np.linalg.norm(tangent) < 2.e-4


def test_stationary_wet_volume():
    def build(momentum):
        bed = np.zeros((5, 11))
        solver = HancockSolver(nx=11, ny=5, dx=1., dy=.9, bed_elevation=bed,
                               active_mask=np.ones_like(bed), manning_n=np.full_like(bed, .03),
                               maximum_dt=.02, device="cpu", execution_mode="tiles")
        q = np.zeros((55, 3))
        q[:, 0] = .3
        q[:, 1] = momentum
        solver.q.assign(q)
        return solver

    m = HydraulicLinearization(build(0.), [Observation(.015, [29], "volume_x")])
    d = np.zeros((55, 3))
    d[:, 1] = 1.
    np.testing.assert_allclose(m.jvp({"q": d}), [.015 * .9], rtol=1.e-12)
    grad = m.vjp([1.], fields=["q"])
    eps = 1.e-6
    values = []
    for delta in (-eps, eps):
        solver = build(delta)
        solver.step(remaining_time=.015)
        values.append(solver._fields["volume_x"].numpy()[29])
    np.testing.assert_allclose(np.sum(grad["q"] * d), (values[1] - values[0]) / (2 * eps), rtol=1.e-8)


def test_tiled_channel_checkpoint_reuse():
    from benchmarks.hydraulic_adjoint import channel, simulate

    # Misaligned tile edges and an unforced dry floodplain.
    def build(delta):
        return channel(32, 79, "cpu", "tiles", perturb=delta, channel_rain=True)

    solver, d = build(0.)
    row = Observation(.52, [16 * 79 + 2, 0])
    m = HydraulicLinearization(solver, [row], checkpoint_budget=3)
    assert m.diagnostics["tiled_replay"]
    first = m.vjp([1., .5], fields=["manning"])["manning"]
    initial_cost = m.diagnostics["checkpoint_recomputations"]
    tangent = m.jvp({"manning": d})
    assert m.step.tiles.diagnostics()["evaluated_cells"] < solver.q.size
    second = m.vjp([1., .5], fields=["manning"])["manning"]
    np.testing.assert_array_equal(first, second)
    assert m.diagnostics["checkpoint_recomputations"] <= initial_cost
    assert m.diagnostics["checkpoint_replays_saved"] > 0
    np.testing.assert_array_equal(m.predictions, m.replay())
    np.testing.assert_allclose(first @ d, tangent @ [1., .5], atol=1.e-13)
    eps = 1.e-4
    values = []
    for delta in (-eps, eps):
        solver, _ = build(delta)
        simulate(solver, .52)
        values.append(solver.q.numpy()[row.nodes, 0])
    np.testing.assert_allclose(tangent, (values[1] - values[0]) / (2 * eps), rtol=1.e-6, atol=1.e-11)


@pytest.mark.parametrize("limited", [False, True])
def test_hancock_shared_structure_endpoint(limited):
    # A sharp-crested weir and circular barrel share a donor. The wide
    # openings exercise head limits independently of the open-flow test.
    def build(delta):
        rng = np.random.default_rng(134)
        bed = rng.normal(0., .01, (5, 11))
        records = [
            dict(id="weir", type="weir", weir_type="sharp_crested",
                 inlet_row=1, inlet_col=2, outlet_row=1, outlet_col=6,
                 crest_elevation_m=.06, crest_length_m=(70. if limited else 1.) + delta * .2,
                 discharge_coefficient=.6),
            dict(id="pipe", type="culvert", shape="circular",
                 inlet_row=1, inlet_col=2, outlet_row=2, outlet_col=8,
                 diameter_m=1.4 if limited else .52, inlet_invert_m=.02,
                 outlet_invert_m=.01, length_m=1.2, manning_n=.03 + delta * .01),
            dict(id="bridge", type="bridge", opening_width_m=30. if limited else 1.,
                 opening_height_m=.4, opening_invert_m=.01,
                 inlet_row=2, inlet_col=2, outlet_row=3, outlet_col=7,
                 length_m=1.2 + delta * .35, manning_n=.03),
        ]
        solver = HancockSolver(nx=11, ny=5, dx=1., dy=.9, bed_elevation=bed,
                               active_mask=np.ones_like(bed), manning_n=np.full_like(bed, .03),
                               maximum_dt=.02, device="cpu", execution_mode="tiles", structures=records)
        q = rng.uniform(-.02, .02, (55, 3))
        q[:, 0] = np.tile(np.linspace(.3, .1, 11), 5) + rng.normal(size=55) * .01
        d = rng.normal(size=q.shape) * .05
        solver.q.assign(q + delta * d)
        return solver, d

    end = .019 if limited else .115
    gauges = [13, 17, 24, 30, 40]
    rows = [Observation(end, gauges), Observation(end, [0, 1, 2], "structure_discharge"),
            Observation(end, [1], "structure_volume")]
    solver, d = build(0.)
    m = HydraulicLinearization(solver, rows, checkpoint_budget=2)
    np.testing.assert_array_equal(m.replay(), m.predictions)
    direction = dict(q=d, structure_crest_length=np.array([.2, 0., 0.]),
                     structure_manning=np.array([0., .01, 0.]), structure_length=np.array([0., 0., .35]))
    t = m.jvp(direction)
    w = np.arange(1., 10.)
    g = m.vjp(w, fields=direction, device=True)
    np.testing.assert_allclose(sum(np.sum(g[k].numpy() * v) for k, v in direction.items()),
                               t @ w, rtol=1.e-11, atol=1.e-13)
    eps = 1.e-5
    values = []
    for delta in (-eps, eps):
        solver, _ = build(delta)
        while solver.time < end:
            solver.step(remaining_time=end - solver.time)
        links = solver._structures
        values.append(np.concatenate([solver.q.numpy()[gauges, 0],
                                      links.records.numpy()[:, 0], links.actual.numpy()[[1]]]))
    np.testing.assert_allclose(t, (values[1] - values[0]) / (2 * eps), rtol=1.e-7, atol=1.e-9)


def test_narrow_ids_repeated_and_native_invalid_direction():
    solver, _, d, _ = case(FullSWESolver)
    ids = np.array([59, 0, 59], dtype=np.int8)
    path = HydraulicLinearization(solver, [Observation(.06, ids)])
    np.testing.assert_array_equal(path.predictions, solver.q.numpy()[ids, 0])
    q = d["q"].copy()
    q[59, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        path.jvp({"q": wp.array(q, dtype=wp.vec3d, device="cpu")})
    v = path.jvp(d)
    seed = np.array([1., -2., .3])
    g = path.vjp(seed, fields=d)
    np.testing.assert_allclose(v @ seed, sum(np.vdot(d[k], g[k]) for k in d), atol=1.e-11)


def test_loss_replay_and_bad_weights():
    solver, rows, d, _ = case(FullSWESolver)
    path = HydraulicLinearization(solver, rows, checkpoint_budget=2)
    view = path.sample(rows)
    y = path.predictions + .02
    y[-1] += 1.
    w = np.linspace(0., 100., len(y))
    for bad in (-1., np.nan, np.ones(1)):
        with pytest.raises(ValueError):
            view.objective_gradient(y, bad)
    with pytest.raises(ValueError):
        view.objective_gradient(y[:1], w)
    value, g = view.objective_gradient(y, w, fields=d, cutoff=2.)
    def cost(e):
        r = w * (forward(case(FullSWESolver, perturb=e)[0])-y)
        return 4.*np.sum(np.hypot(1., r/2.)-1.)
    np.testing.assert_allclose(value, cost(0.))
    np.testing.assert_allclose(sum(np.vdot(d[k], g[k]) for k in d),
        (cost(1.e-5)-cost(-1.e-5))/2.e-5, rtol=2.e-5)
