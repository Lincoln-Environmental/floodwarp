"""Small real-kernel tests with private independent runs of the public forward solver."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, HancockSolver, MUSCLEulerSolver


def case(method, *, perturb=0., device="cpu", mode="sparse", mixed=False):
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
