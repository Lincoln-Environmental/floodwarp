"""Local-inertial products compared with independent native forward runs."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.config import PRECISION_MODE
from floodwarp.local_inertial_adjoint import LocalInertialLinearization, Observation
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.model import Hyetograph

pytestmark = pytest.mark.skipif(PRECISION_MODE != "fp64", reason="coarse FP64 derivative path")


def channel(delta=0., *, profile=None, series=False, drain=False, method="green_ampt", device="cpu"):
    shape = (11, 17)
    rng = np.random.default_rng(332)
    bed = rng.uniform(.01, .04, shape)
    h = rng.uniform(.06, .18, shape)
    active = np.ones(shape, dtype=int)
    if not drain and not series:
        active[2:5, 6:9] = 0
        h[active == 0] = 0.
    fields = {"water_depth": h}
    if method == "green_ampt":
        fields["green_ampt_ks"] = rng.uniform(1.e-5, 4.e-5, shape)
    elif method == "exponential":
        fields["infiltration_f0"] = rng.uniform(.0001, .0003, shape)
        fields["infiltration_fd"] = rng.uniform(.002, .003, shape)
        fields["infiltration_k"] = rng.uniform(1.e-6, 5.e-6, shape)
    elif method == "constant":
        fields["infiltration_capacity"] = rng.uniform(1.e-6, 2.e-5, shape)
    fields["manning_n"] = rng.uniform(.015, .04, shape)
    fields["boundary_stage_qx"] = np.full((11, 18), .22)
    d = {k: rng.normal(size=v.shape) * v * .05 for k, v in fields.items()}
    v = {k: val + delta*d[k] for k, val in fields.items()}
    s = LocalInertialSolver(*shape, 1.1, .94, bed, v["manning_n"], active, device=device,
                            validation_profile=profile, maximum_dt=.055 if series else .03,
                            infiltration_method="none" if method == "none" else "constant",
                            track_cumulative_face_volumes=True)
    if method == "green_ampt":
        s.set_green_ampt_infiltration(v["green_ampt_ks"], .1, .32)
    elif method == "exponential":
        s.set_exponential_infiltration(v["infiltration_f0"], v["infiltration_fd"], v["infiltration_k"])
    elif method == "constant":
        s.set_source_rates(infil=v["infiltration_capacity"])
    s.set_water_depth(v["water_depth"])
    bx = s.boundary_type_qx.numpy().copy()
    bx[:, 0], bx[:, -1] = 3, 2
    s.set_boundary_type_qx(bx)
    v["boundary_stage_qx"][:, -1] = 0.
    d["boundary_stage_qx"][:, -1] = 0.
    s.set_boundary_stage_qx(v["boundary_stage_qx"])
    if drain:
        qx = np.zeros((11, 18))
        qx[4:8, 5] = 9.
        s.set_face_fluxes(qx, np.zeros((12, 17)))
    options = {}
    if series:
        d["rain_rates"] = np.array([.00002, .00008, -.00001, .00003])
        d["levels_x"] = np.array([.01, -.03, .02, -.01])
        d["rainfall_spatial_multiplier"] = np.full(shape, .3)
        s.set_rainfall_spatial_multiplier(1. + delta*d["rainfall_spatial_multiplier"])
        times = np.array([0., .075, .32, 1.])
        rates = np.array([.0001, .0002, .00005, .0002]) + delta*d["rain_rates"]
        rain = Hyetograph(node_times_s=times, node_rates_m_per_s=rates, storm_type="direct", metadata={})
        stages = times, np.array([.22, .28, .23, .19]) + delta*d["levels_x"]
        options.update(rainfall_hyetograph=rain, stage_series_qx=stages)
    return s, d, options


def forward(delta, schedule, **case):
    s, _, forcing = channel(delta, **case)
    series = case.get("series", False)
    values = []
    index = 0
    for end in (.18, .55):
        if series and schedule is None:
            s.run_device_loop(duration=end-s.simulation_time, **forcing)
        else:
            while s.simulation_time < end:
                dt = None
                if series:
                    start, dt = schedule[index]
                    rain = forcing["rainfall_hyetograph"]
                    sample = start if s.apply_sources_after_momentum else start + .5*dt
                    s.set_uniform_rainfall_rate(np.interp(sample, rain.node_times_s, rain.node_rates_m_per_s))
                    levels = s.boundary_stage_qx.numpy().copy()
                    levels[:, 0] = np.interp(start + .5*dt, *forcing["stage_series_qx"])
                    s.set_boundary_stage_qx(levels)
                s.step(fixed_dt=dt, remaining_time=end-s.simulation_time)
                index += 1
        values.append(s.water_depth.numpy().ravel().copy())
    values.extend([s.qx.numpy().ravel(), s.cumulative_net_qx_volume_m3.numpy().ravel()])
    if not series:
        values.append(s.cumulative_abs_qx_volume_m3.numpy().ravel())
    return np.concatenate(values)


@pytest.mark.parametrize("case", [
    dict(series=True), dict(series=True, profile="lisflood_fp_acc"),
    dict(drain=True), dict(drain=True, profile="lisflood_fp_acc"),
    dict(method="exponential"), dict(method="constant"), dict(method="none"),
])
def test_routed_products(case):
    s, d, options = channel(**case)
    rows = [Observation(.18, np.arange(187)), Observation(.55, np.arange(187)),
            Observation(.55, np.arange(198), "qx"),
            Observation(.55, np.arange(198), "cumulative_net_qx_volume_m3")]
    if not options:
        rows.append(Observation(.55, np.arange(198), "cumulative_abs_qx_volume_m3"))
    path = LocalInertialLinearization(s, rows, checkpoint_budget=3, **options)
    np.testing.assert_array_equal(path.replay(), path.predictions)
    w = np.random.default_rng(344).normal(size=path.predictions.shape)
    t = path.jvp(d)
    g = path.vjp(w, fields=d)
    np.testing.assert_allclose(t @ w, sum(np.sum(v*g[k]) for k, v in d.items()), atol=1.e-12, rtol=1.e-11)
    assert path.diagnostics["checkpoints"] == 3
    assert path.diagnostics["checkpoint_recomputations"] > 0
    view = path.sample([Observation(.18, [14, 10, 14])])
    np.testing.assert_array_equal(view.jvp(d), t[[14, 10, 14]])
    repeated = path.vjp(w, fields=d)
    for name in g:
        np.testing.assert_array_equal(repeated[name], g[name])
    errors = []
    # With no infiltration, 1e-4 changes the controlling face elevation
    # at a near tie. Stay within the same branch for this smooth check.
    sizes = (3.e-5, 3.e-6) if case.get("method") == "none" else (1.e-4, 1.e-5)
    for eps in sizes:
        plus = forward(eps, path.schedule, **case)
        minus = forward(-eps, path.schedule, **case)
        fd = (plus - minus) / (2*eps)
        assert np.linalg.norm(fd - t) < 1.e-7 * np.linalg.norm(fd)
        errors.append(abs((plus - path.predictions) @ w - eps*(t @ w)))
    assert errors[1] < .05 * errors[0] + 1.e-13
    if options:
        adaptive = (forward(eps, None, **case) - forward(-eps, None, **case)) / (2*eps)
        discrepancy = np.linalg.norm(adaptive - t) / np.linalg.norm(adaptive)
        assert .05 < discrepancy < .12


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_routed_cuda():
    rows = [Observation(.18, np.arange(187))]
    results = []
    for device in ("cpu", "cuda"):
        s, d, _ = channel(device=device)
        m = LocalInertialLinearization(s, rows, checkpoint_budget=3)
        g = m.vjp(np.ones(187), fields=["green_ampt_ks"])
        results.append(np.concatenate([m.predictions, m.jvp(d), g["green_ampt_ks"].ravel()]))
    np.testing.assert_allclose(*results, atol=1.e-10, rtol=1.e-8)


@pytest.mark.parametrize("drained", [False, True])
def test_shared_donor_links(drained):
    def run(delta):
        rng = np.random.default_rng(186)
        shape = 6, 11
        bed = rng.uniform(.004, .02, shape)
        d = dict(water_depth=rng.normal(0., .008, shape), bed_elevation=rng.normal(0., .001, shape),
                 structure_crest_length=np.array([.1, 0., 0.]),
                 structure_width=np.array([0., .03, .02]), structure_invert_a=np.array([0., .002, .003]))
        stage = np.tile(np.linspace(.25, .09, 11), (6, 1))
        h = stage - bed + rng.normal(0., .002, shape)
        records = [
            dict(id="weir", type="weir", weir_type="sharp_crested", discharge_coefficient=.56,
                 crest_elevation_m=.078, crest_length_m=(200. if drained else .65)+delta*.1,
                 inlet_row=1, inlet_col=1, outlet_row=1, outlet_col=8),
            dict(id="pipe", type="culvert", shape="circular", diameter_m=.38+delta*.03,
                 inlet_invert_m=.02+delta*.002, outlet_invert_m=.01, length_m=1., manning_n=.03,
                 inlet_row=1, inlet_col=1, outlet_row=3, outlet_col=9),
            dict(id="bridge", type="bridge", opening_width_m=.78+delta*.02, opening_height_m=.2,
                 opening_invert_m=.09+delta*.003, inlet_row=3, inlet_col=8, outlet_row=4, outlet_col=2,
                 length_m=1., manning_n=.03),
        ]
        s = LocalInertialSolver(*shape, 1., .85, bed+delta*d["bed_elevation"],
                                np.full(shape, .03), np.ones(shape, int), device="cpu",
                                maximum_dt=.022, structures=records)
        s.set_water_depth(h+delta*d["water_depth"])
        return s, d

    end = .021 if drained else .123
    rows = [Observation(end, np.arange(66)), Observation(end, np.arange(3), "structure_volume"),
            Observation(end, np.arange(3), "structure_requested_discharge")]
    s, d = run(0.)
    with pytest.raises(ValueError, match="host stepping"):
        LocalInertialLinearization(s, rows, device_loop=True)
    model = LocalInertialLinearization(s, rows, checkpoint_budget=2)
    assert bool(s.get_structure_diagnostics()[0]["limiter_activations"]) == drained
    np.testing.assert_array_equal(model.replay(), model.predictions)
    tangent = model.jvp(d)
    w = np.sin(np.arange(tangent.size))
    reverse = model.vjp(w, fields=d)
    dual = sum(np.vdot(value, reverse[name]) for name, value in d.items())
    np.testing.assert_allclose(tangent @ w, dual, atol=1.e-11, rtol=1.e-11)
    for eps in (1.e-4, 2.e-5):
        runs = []
        for delta in (eps, -eps):
            perturbed, _ = run(delta)
            while perturbed.simulation_time < end:
                perturbed.step(remaining_time=end-perturbed.simulation_time)
            runs.append(np.concatenate([perturbed.get_water_depth().ravel(),
                        perturbed._structure_actual.numpy(), perturbed._structure_q.numpy()]))
        reference = (runs[0] - runs[1])/(2*eps)
        error = np.linalg.norm(tangent-reference)/np.linalg.norm(reference)
        print(drained, eps, error)
        assert error < 1.e-7


def test_masked_native_input_and_weighted_gauges():
    solver, direction, options = channel()
    path = LocalInertialLinearization(solver, [Observation(.18, [1, 2, 1])], **options)
    h = direction["water_depth"].copy()
    h[3, 7] = np.nan  # A dry inactive cell would vanish in the hydraulic update.
    with pytest.raises(ValueError, match="finite"):
        path.jvp({"water_depth": wp.array(h, dtype=wp.float64, device="cpu")})
    w = np.array([2., 0., 4.])
    y = path.predictions + np.array([1., .5, -.1])
    value, g = path.objective_gradient(y, w, fields=direction, cutoff=2.)
    r = w*(path.predictions-y)
    np.testing.assert_allclose(value, 4.*np.sum(np.hypot(1., r/2.)-1.))
    np.testing.assert_allclose(sum(np.vdot(direction[k], g[k]) for k in g),
        path.jvp(direction) @ (w*r/np.hypot(1., r/2.)), atol=1.e-12)
