"""Shallow water reference states, conservation, dry fronts and evaporation."""

import os
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from floodwarp import full_swe_kernels as kernels
from floodwarp.full_swe_reference import numpy_step
from floodwarp.full_swe_solver import FullSWESolver


def build_solver(*, bed, depth, hu=None, hv=None, roughness=0.0, device="cpu", spacing=1.0, cap=0.03):
    active = np.ones(bed.shape, dtype=bool)
    solver = FullSWESolver(
        stage_boundary_momentum='discharge_extrapolation',
        flux_scheme='legacy_hll',
        ny=bed.shape[0],
        nx=bed.shape[1],
        dx=spacing,
        dy=spacing,
        bed_elevation=bed,
        manning_n=roughness,
        active_mask=active,
        device=device,
        maximum_dt=cap,
    )
    solver.set_water_depth(depth=depth)
    if hu is not None:
        solver.set_momentum(hu=hu, hv=hv)
    return solver


def test_rejected_inputs_leave_raster_unchanged(device):
    depth = np.array([[0., 1.], [0.5, 0.]])
    solver = build_solver(bed=np.zeros_like(depth), depth=depth, device=device)
    solver.set_source_rates(rain=0.3, infil=0.1)
    solver.set_momentum(hu=depth, hv=-depth)
    saved = solver.capture_state()
    with pytest.raises(ValueError, match="dry cell"):
        solver.set_momentum(hu=1., hv=0.)
    with pytest.raises(ValueError, match="finite"):
        solver.set_momentum(hu=0., hv=np.nan)
    with pytest.raises(ValueError, match="nonnegative"):
        solver.set_source_rates(rain=0.8, infil=-1.)
    with pytest.raises(ValueError, match="control"):
        solver.restore_state(state=dict(saved, control=np.zeros(1)))
    for name, value in solver.capture_state()["arrays"].items():
        np.testing.assert_array_equal(value, saved["arrays"][name])
    for array in (solver.get_water_depth(), *solver.get_momentum(), solver.get_conservative_state()):
        array.fill(99.)
    np.testing.assert_array_equal(solver.get_water_depth(), depth)
    np.testing.assert_array_equal(solver.get_momentum(), (depth, -depth))


@pytest.mark.parametrize("graded", [False, True])
def test_compact_raster_totals_match_direct_integration(device, graded):
    from floodwarp._swe_readback import raster_totals

    shape = (37, 41)
    rng = np.random.default_rng(43)
    active = rng.random(shape) > .2
    dx = rng.uniform(.2, 3., shape[1]) if graded else 1.8
    dy = rng.uniform(.7, 2., shape[0]) if graded else 2.3
    area = np.asarray(dy).reshape(-1, 1)*dx
    solver = FullSWESolver(ny=shape[0], nx=shape[1], dx=dx, dy=dy, bed_elevation=0.,
                           manning_n=.03, active_mask=active, device=device, surface_evaporation=graded)
    solver.set_source_rates(rain=.03, infil=np.where(active, .01, np.nan))
    values = [np.where(active, rng.random(shape), 0.) for _ in range(6)]
    solver.set_water_depth(depth=values[2])
    for i, name in enumerate(("rain_sum", "soil", "q", "inflow", "outflow", "evaporation_sum")):
        if name != "q" and name in solver._fields:
            solver._fields[name].assign(values[i].ravel())
    expected = [np.sum(values[i] * (1. if i in (3, 4) else area)) for i in range(6)]
    if not graded:
        expected[-1] = 0.
    np.testing.assert_allclose(raster_totals(solver), expected, rtol=2e-14)
    saved = solver.capture_state()
    for name, value in (("rain", .03), ("infil", .01)):
        np.testing.assert_array_equal(saved["arrays"][name], (active*value).ravel())
    solver.set_source_rates(rain=0., infil=0.)
    solver.restore_state(state=saved)
    account = solver.cumulative_accounting()
    names = ("rain", "infiltration", "storage", "boundary_inflow", "boundary_outflow", "evaporation")
    np.testing.assert_allclose([account.get(key, 0.) for key in names], expected, rtol=2e-14)


def test_numpy_warp_step_parity_and_budget():
    boundary = 3
    rng = np.random.default_rng(seed=235)
    shape = (7, 9)
    bed = rng.uniform(-0.2, 0.2, shape)
    depth = rng.uniform(0.01, 0.6, shape)
    hu, hv = rng.uniform(-0.05, 0.05, (2, *shape))
    roughness = rng.uniform(0.01, 0.08, shape)
    solver = build_solver(bed=bed, depth=depth, hu=hu, hv=hv, roughness=roughness)
    bx, by = np.zeros((7, 10), int), np.zeros((8, 9), int)
    bx[:, [0, -1]], by[[0, -1], :] = boundary, boundary
    sx, sy = np.full(bx.shape, 0.1), np.full(by.shape, 0.1)
    bx[:] = 0
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=sx)
    solver.set_boundary_stage_qy(stage=sy)
    solver.set_source_rates(rain=np.full(shape, 3.0e-5), infil=np.full(shape, 2.0e-5))
    q = solver.get_conservative_state()
    dt = solver.step(fixed_dt=0.003)
    expected, budget = numpy_step(
        stage_boundary_momentum='discharge_extrapolation',
        flux_scheme='legacy_hll',
        state=q,
        bed=bed,
        active=np.ones(shape, bool),
        manning=roughness,
        dx=1.0,
        dy=1.0,
        gravity=9.81,
        dry_depth=1.0e-4,
        dt=dt,
        boundary_type_x=bx,
        boundary_type_y=by,
        boundary_stage_x=sx,
        boundary_stage_y=sy,
        rain_rate=np.full(shape, 3.0e-5),
        infiltration_rate=np.full(shape, 2.0e-5),
    )
    np.testing.assert_allclose(solver.get_conservative_state(), expected, atol=3.0e-16, rtol=3.0e-14)
    account = solver.cumulative_accounting()
    for key in budget:
        assert account[key] == pytest.approx(budget[key], abs=3.0e-15)
    assert abs(account["residual"]) < 2.0e-14


def test_lake_at_rest_including_dry_shore():
    datum = 1000.0
    y, x = np.indices((9, 14))
    bed = datum + (0.2 * np.sin(x) + 0.3 * np.cos(y))
    depth = np.maximum(0.0, datum + 0.15 - bed)
    solver = build_solver(bed=bed, depth=depth)
    solver.run_device_loop(duration=1.0)
    np.testing.assert_allclose(solver.get_water_depth(), depth, atol=4.0e-13, rtol=0.0)
    hu, hv = solver.get_momentum()
    assert max(np.abs(hu).max(), np.abs(hv).max()) < 5.0e-13
    assert abs(solver.cumulative_accounting()["residual"]) < 2.0e-12


def test_mask_and_exact_source_integral():
    shape = (5, 9)
    active = np.ones(shape, bool)
    active[2, 3:6] = False
    solver = FullSWESolver(
        stage_boundary_momentum='discharge_extrapolation',
        flux_scheme='legacy_hll',
        ny=5,
        nx=9,
        dx=2.0,
        dy=3.0,
        bed_elevation=np.zeros(shape),
        manning_n=0.0,
        active_mask=active,
        maximum_dt=0.12,
    )
    solver.set_rainfall_hyetograph(
        times_s=np.array([0.0, 0.37, 0.81, 1.0]), rates_m_s=np.array([0.0, 0.001, 0.002, 0.0])
    )
    solver.set_exponential_infiltration(f0=1.0e-5, fd=0.04, conductivity=1.0e-6)
    solver.run_device_loop(duration=1.0)
    account = solver.cumulative_accounting()
    exact = np.trapezoid(solver._rates, solver._times) * active.sum() * 6.0
    assert account["rain"] == pytest.approx(exact, abs=3.0e-16)
    assert account["infiltration"] > 0
    assert abs(account["residual"]) < 3.0e-16
    assert np.count_nonzero(solver.get_water_depth()[~active]) == 0


def test_vector_manning_decay_in_oblique_flow():
    shape = (9, 11)
    solver = build_solver(
        bed=np.zeros(shape),
        depth=np.ones(shape),
        hu=np.full(shape, 0.3),
        hv=np.full(shape, 0.4),
        roughness=0.05,
        cap=0.001,
    )
    # Matching exterior depths and extrapolated momenta preserve the uniform
    # state; reflecting walls would launch waves into this friction control.
    bx, by = np.zeros((9, 12), int), np.zeros((10, 11), int)
    bx[:, [0, -1]], by[[0, -1], :] = 3, 3
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=np.ones(bx.shape))
    solver.set_boundary_stage_qy(stage=np.ones(by.shape))
    solver.run_device_loop(duration=0.1)
    hu, hv = solver.get_momentum()
    factor = 1.0 + 0.1 * 9.81 * 0.05**2 * 0.5
    assert hu[4, 5] == pytest.approx(0.3 / factor, abs=2.0e-12)
    assert hv[4, 5] == pytest.approx(0.4 / factor, abs=2.0e-12)


def test_dam_break_rotation_positivity_and_transport():
    right_depth = 0.0
    y, x = np.indices((30, 30))
    depth = np.where(x < 15, 1.0, right_depth)
    solver = build_solver(bed=np.zeros(depth.shape), depth=depth)
    rotated = build_solver(bed=np.zeros(depth.shape), depth=depth.T)
    solver.run_device_loop(duration=0.8)
    rotated.run_device_loop(duration=0.8)
    q, r = solver.get_conservative_state(), rotated.get_conservative_state()
    np.testing.assert_allclose(q[..., 0], r[..., 0].T, atol=3.0e-15)
    np.testing.assert_allclose(q[..., 1], r[..., 2].T, atol=3.0e-15)
    assert q[..., 0].min() >= 0
    assert q[:, 15:, 1].max() > 0.1
    assert abs(solver.cumulative_accounting()["residual"]) < 3.0e-12


def test_complete_disk_restart_and_configuration_rejection(tmp_path: Path):
    y, x = np.indices((8, 13))
    bed = 0.01 * y
    depth = np.where(x < 6, 0.2, 0.01)
    first = build_solver(bed=bed, depth=depth, roughness=0.04)
    first.set_source_rates(rain=1.0e-4, infil=1.0e-5)
    first.run_device_loop(duration=0.3)
    path = tmp_path / "state.npz"
    first.save_checkpoint(path=path)
    restored = build_solver(bed=bed, depth=depth, roughness=0.04)
    restored.load_checkpoint(path=path)
    first.run_device_loop(duration=0.3)
    restored.run_device_loop(duration=0.3)
    for name, array in first.capture_state()["arrays"].items():
        np.testing.assert_array_equal(restored.capture_state()["arrays"][name], array)
    bad = build_solver(bed=bed + 1.0, depth=depth, roughness=0.04)
    with pytest.raises(ValueError, match="physical input"):
        bad.load_checkpoint(path=path)


def fv1_cuda_enabled():
    return os.environ.get("OVERLANDER_TEST_FULL_SWE_CUDA") == "1" and wp.is_cuda_available()


requires_fv1_cuda = pytest.mark.skipif(
    not fv1_cuda_enabled(), reason="FV1 CUDA requires a GPU and OVERLANDER_TEST_FULL_SWE_CUDA=1"
)


@requires_fv1_cuda
def test_cuda_graph_matches_cpu_and_complete_restart(tmp_path: Path):
    y, x = np.indices((17, 23))
    bed = 0.03 * np.sin(x / 4.0) + 0.02 * np.cos(y / 3.0)
    depth = np.maximum(0.15 - bed + 0.1 * (x < 10), 0.0)
    cpu = build_solver(bed=bed, depth=depth, roughness=0.04, device="cpu")
    gpu = build_solver(bed=bed, depth=depth, roughness=0.04, device="cuda:0")
    restored = build_solver(bed=bed, depth=depth, roughness=0.04, device="cuda:0")
    for solver in (cpu, gpu):
        solver.set_rainfall_hyetograph(
            times_s=np.array([0.0, 0.17, 0.5, 1.0]), rates_m_s=np.array([0.0, 0.001, 0.0001, 0.0])
        )
        solver.set_exponential_infiltration(f0=1.0e-5, fd=0.04, conductivity=1.0e-6)
        solver.run_device_loop(duration=0.4)
    np.testing.assert_allclose(
        gpu.get_conservative_state(), cpu.get_conservative_state(), atol=2.0e-15, rtol=2.0e-13
    )
    path = tmp_path / "gpu_checkpoint.npz"
    gpu.save_checkpoint(path=path)
    restored.load_checkpoint(path=path)
    for solver in (cpu, gpu, restored):
        solver.run_device_loop(duration=0.3)
    np.testing.assert_allclose(
        gpu.get_conservative_state(), cpu.get_conservative_state(), atol=3.0e-15, rtol=3.0e-13
    )
    np.testing.assert_array_equal(gpu.get_conservative_state(), restored.get_conservative_state())
    assert abs(gpu.cumulative_accounting()["residual"]) < 5.0e-13


def test_free_boundary_is_one_way_and_conservative():
    normal_momentum = -0.2
    shape = (4, 5)
    solver = build_solver(
        bed=np.zeros(shape), depth=np.ones(shape), hu=np.zeros(shape), hv=np.full(shape, normal_momentum)
    )
    types = np.zeros((5, 5), int)
    types[-1] = 2
    solver.set_boundary_type_qy(boundary_type=types)
    dt = solver.step(fixed_dt=0.001)
    budget = solver.cumulative_accounting()
    assert budget["boundary_inflow"] == 0.0
    assert budget["boundary_outflow"] == pytest.approx(max(0.0, normal_momentum) * shape[1] * dt)
    assert abs(budget["residual"]) < 4.0e-15


@requires_fv1_cuda
def test_shallow_donor_limits_the_complete_flux_vector_and_conserves_volume_on_cuda():
    # Isolated limiter fixture, never used as a catchment restart/initial state.
    state = np.array([[5.0e-5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    values = np.zeros((3, 3))
    values[1] = [0.001, 0.002, -0.003]
    q = wp.array(state, dtype=wp.vec3d, device='cuda:0')
    fx = wp.array(values, dtype=wp.vec3d, device='cuda:0')
    fy = wp.zeros(4, dtype=wp.vec3d, device='cuda:0')
    theta = wp.ones(2, dtype=wp.float64, device='cuda:0')
    active = wp.ones(2, dtype=wp.int32, device='cuda:0')
    volume = wp.zeros(3, dtype=wp.float64, device='cuda:0')
    control = np.zeros(15)
    control[2] = 0.5
    ctrl = wp.array(control, dtype=wp.float64, device='cuda:0')
    wp.launch(kernel=kernels.draining, dim=2, inputs=[q, fx, fy, theta, ctrl, 2, 1.0, 1.0], device='cuda:0')
    wp.launch(
        kernel=kernels.limit_faces,
        dim=3,
        inputs=[fx, theta, active, volume, ctrl, 2, 1, 0, 1.0, wp.empty(0, dtype=wp.vec3d, device="cuda:0")],
        device='cuda:0',
    )
    limited = fx.numpy()[1]
    assert theta.numpy()[0] < 1.0
    np.testing.assert_allclose(actual=limited, desired=values[1] * 0.1, rtol=2.0e-15, atol=0.0)
    transported = volume.numpy()[1]
    assert transported == pytest.approx(state[0, 0], rel=2.0e-15)
    assert state[0, 0] - transported >= 0.0


def evaporating_reservoir(*, execution):
    shape = (3, 4)
    return FullSWESolver(
        ny=shape[0],
        nx=shape[1],
        dx=100.0,
        dy=100.0,
        bed_elevation=np.zeros(shape=shape),
        manning_n=0.0,
        active_mask=np.ones(shape=shape, dtype=bool),
        maximum_dt=0.01,
        device="cuda:0" if fv1_cuda_enabled() else "cpu",
        execution_mode=execution,
        surface_evaporation=True,
    )


def test_closed_reservoir_exact_decline_and_finite_supply():
    execution = 'sparse'
    duration = 1.2
    model = evaporating_reservoir(execution=execution)
    model.set_water_depth(depth=0.01)
    model.set_evaporation_rate(rate_m_s=0.01)
    model.run_device_loop(duration=duration)
    expected = max(0.01 - 0.01 * duration, 0.0)
    np.testing.assert_allclose(actual=model.get_water_depth(), desired=expected, atol=2.0e-16, rtol=0.0)
    np.testing.assert_allclose(
        actual=model.cumulative_evaporation_m(), desired=0.01 - expected, atol=2.0e-16, rtol=0.0
    )
    account = model.cumulative_accounting()
    assert account['infiltration'] == 0.0
    assert account['rain'] == 0.0
    assert abs(account['residual']) < 1.0e-9


def test_competing_sources_have_separate_exact_ledgers():
    execution = 'dense'
    model = evaporating_reservoir(execution=execution)
    model.set_source_rates(rain=0.003, infil=0.001)
    model.set_evaporation_rate(rate_m_s=0.004)
    model.run_device_loop(duration=0.1)
    np.testing.assert_allclose(actual=model.get_water_depth(), desired=0.0, atol=1.0e-18)
    np.testing.assert_allclose(actual=model.cumulative_infiltration_m(), desired=0.0001, atol=1.0e-18)
    np.testing.assert_allclose(actual=model.cumulative_evaporation_m(), desired=0.0002, atol=1.0e-18)
    assert abs(model.cumulative_accounting()['residual']) < 1.0e-11
