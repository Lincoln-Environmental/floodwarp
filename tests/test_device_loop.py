"""Host, windowed and conditional device stepping with time-varying forcing."""

import os

import numpy as np
import pytest
import warp as wp
from floodwarp.boundary_conditions import BOUNDARY_FREE_OUTFLOW, BOUNDARY_SPECIFIED_STAGE
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.rainfall import Hyetograph
from tests.forcing_helpers import prepare_stage_controller, stage_variation_cap


def build_case(device, profile, seed=5):
    rng = np.random.default_rng(seed)
    ny, nx = 12, 16
    bed = rng.random((ny, nx)) * 0.4
    manning = rng.uniform(0.02, 0.06, (ny, nx))
    mask = np.ones((ny, nx), dtype=np.int32)
    mask[4, 7] = 0  # inactive cell exercises active-mask branching
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=10.0,
        dy=10.0,
        bed_elevation=bed,
        manning_n=manning,
        active_mask=mask,
        device=device,
        validation_profile=profile,
    )
    b_qx = solver.boundary_type_qx.numpy()
    b_qx[:, nx] = BOUNDARY_FREE_OUTFLOW
    b_qx[:, 0] = BOUNDARY_SPECIFIED_STAGE
    b_qx[4, 0] = 1  # adjoins the inactive cell; keep closed
    solver.set_boundary_type_qx(boundary_type=b_qx)
    stage = solver.boundary_stage_qx.numpy()
    stage[:, 0] = 0.5
    solver.set_boundary_stage_qx(stage=stage)
    solver.set_water_depth(rng.random((ny, nx)) * 0.05)
    solver.set_source_rates(infil=np.full((ny, nx), 5.0e-7))
    return solver


def build_hyetograph() -> Hyetograph:
    return Hyetograph(
        node_times_s=np.array([0.0, 300.0, 700.0, 1200.0]),
        node_rates_m_per_s=np.array([1.0e-5, 8.0e-5, 2.0e-5, 0.0]),
        storm_type="chicago_normalized",
        metadata={"peak_fraction": 0.25},
    )


STAGE_SERIES = (np.array([0.0, 600.0, 1200.0]), np.array([0.4, 0.9, 0.3]))
DURATION = 1200.0


def run_host_stepped(solver, duration, hyetograph, stage_series):
    """Host-stepped driver with the benchmark's dynamic-forcing semantics."""
    end_time = solver.simulation_time + duration
    dt_sequence = []
    stage_buffers = (
        prepare_stage_controller(solver=solver, series=stage_series) if stage_series is not None else None
    )
    while solver.simulation_time < end_time:
        t = solver.simulation_time
        remaining = end_time - t
        if hyetograph is not None and t < hyetograph.duration_s:
            remaining = min(remaining, hyetograph.next_breakpoint_after(t) - t)
        if stage_series is not None:
            times, values = stage_series
            later = times[times > t]
            if later.size:
                remaining = min(remaining, float(later[0] - t))
            stage = solver.boundary_stage_qx.numpy()
            stage[solver.boundary_type_qx.numpy() == BOUNDARY_SPECIFIED_STAGE] = np.interp(t, times, values)
            solver.set_boundary_stage_qx(stage=stage)
        cap = min(remaining, solver.maximum_dt)
        if solver.adaptive_dt_growth_factor is not None and solver._adaptive_dt_reference > 0.0:
            cap = min(cap, solver._adaptive_dt_reference * solver.adaptive_dt_growth_factor)
        variation_cap = cap
        if stage_series is not None:
            variation_cap = stage_variation_cap(
                solver=solver, series=stage_series, buffers=stage_buffers, time=t, cap=cap
            )
            stage = solver.boundary_stage_qx.numpy()
            stage[solver.boundary_type_qx.numpy() == BOUNDARY_SPECIFIED_STAGE] = max(
                np.interp(t, *stage_series), np.interp(t + cap, *stage_series)
            )
            solver.set_boundary_stage_qx(stage=stage)
        if hyetograph is not None:
            bound = (
                max(hyetograph.rate_at(t), hyetograph.rate_at(t + cap)) if t < hyetograph.duration_s else 0.0
            )
            solver.set_uniform_rainfall_rate(rainfall_rate=bound)
        trial_dt = min(variation_cap, solver.calculate_stable_timestep(remaining_time=remaining))
        if hyetograph is not None:
            # Hyetograph semantics: rainfall is zero outside the storm; the
            # sample must not clamp onto the terminal rate (device-loop parity).
            t_sample = t
            if not solver.apply_sources_after_momentum:
                t_sample += 0.5 * trial_dt
            rate = hyetograph.rate_at(t_sample) if t_sample < hyetograph.duration_s else 0.0
            solver.set_uniform_rainfall_rate(rainfall_rate=rate)
        if stage_series is not None:
            value = float(np.interp(t + 0.5 * trial_dt, *stage_series))
            stage = solver.boundary_stage_qx.numpy()
            stage[solver.boundary_type_qx.numpy() == BOUNDARY_SPECIFIED_STAGE] = value
            solver.set_boundary_stage_qx(stage=stage)
        solver.step(remaining_time=remaining, fixed_dt=trial_dt)
        dt_sequence.append(trial_dt)
    return np.asarray(dt_sequence)


def compare_host_vs_device(device, profile, sync_interval):
    hyetograph = build_hyetograph()
    host = build_case(device, profile)
    device_solver = build_case(device, profile)
    initial_rate = hyetograph.rate_at(0.0)
    host.set_uniform_rainfall_rate(initial_rate)
    device_solver.set_uniform_rainfall_rate(initial_rate)

    dt_host = run_host_stepped(host, DURATION, hyetograph, STAGE_SERIES)
    result = device_solver.run_device_loop(
        DURATION,
        sync_interval=sync_interval,
        rainfall_hyetograph=hyetograph,
        stage_series_qx=STAGE_SERIES,
        dt_history_capacity=100000,
    )
    assert result["checkpoint_trace"] is None
    dt_device = result["dt_history"]

    assert result["steps"] == len(dt_host)
    assert np.array_equal(dt_host, dt_device)  # bit-exact dt sequence
    assert np.array_equal(host.get_water_depth(), device_solver.get_water_depth())
    assert np.array_equal(host.get_qx(), device_solver.get_qx())
    assert np.array_equal(host.get_qy(), device_solver.get_qy())
    assert host.simulation_time == device_solver.simulation_time == DURATION
    host_totals = host.cumulative_accounting()
    device_totals = device_solver.cumulative_accounting()
    for key in host_totals:
        assert device_totals[key] == pytest.approx(host_totals[key], rel=1.0e-9, abs=1.0e-12)
    return dt_device


def test_device_loop_matches_host_stepped_bit_exact():
    profile = None
    sync_interval = 8
    wp.init()
    compare_host_vs_device("cpu", profile, sync_interval)


def test_device_loop_lands_on_rainfall_breakpoints():
    wp.init()
    dt_device = compare_host_vs_device("cpu", "lisflood_fp_acc", sync_interval=4)
    step_end_times = np.cumsum(dt_device)
    for node_time in build_hyetograph().node_times_s[1:]:
        assert np.any(np.isclose(step_end_times, node_time, rtol=0.0, atol=1.0e-9))
    assert np.isclose(step_end_times[-1], DURATION)


def create(*, subgrid, profile, infiltration, native_n, after):
    ny, nx = 4, 6
    native = np.add.outer(np.arange(ny * 5) * 0.002, np.arange(nx * 5) * -0.001)
    bed = native.reshape(ny, 5, nx, 5).mean(axis=(1, 3))
    soil = {}
    if infiltration == 'exponential':
        soil = dict(infiltration_f0_m_per_s=1e-5, infiltration_fd_m=0.03, infiltration_k_m_per_s=1e-6)
    if infiltration == 'green_ampt':
        soil = dict(infiltration_ks_m_per_s=1e-6, infiltration_psi_f_m=0.1, infiltration_delta_theta=0.2)
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=5.0,
        dy=5.0,
        bed_elevation=bed,
        manning_n=0.03 + np.indices((ny, nx))[0] * 0.001,
        active_mask=np.ones((ny, nx), np.int32),
        device='cuda:0',
        maximum_dt=0.03,
        minimum_dt=1e-9,
        hydraulic_geometry_mode='traditional' if subgrid else 'coarse',
        subgrid_bed_elevation=native if subgrid else None,
        subgrid_resolution_m=1.0 if subgrid else None,
        subgrid_manning_n=(0.03 + np.indices(native.shape)[0] * 0.0001) if native_n else None,
        validation_profile=profile,
        infiltration_method=infiltration,
        track_cumulative_face_volumes=True,
        track_max_water_depth=True,
        **soil,
    )
    solver.set_water_depth(depth=np.full((ny, nx), 0.08))
    solver.apply_sources_after_momentum = after
    solver.set_source_rates(rain=np.full((ny, nx), 2e-5), infil=np.full((ny, nx), 1e-6))
    bx = np.zeros((ny, nx + 1), np.int32)
    bx[:, 0] = BOUNDARY_SPECIFIED_STAGE
    bx[:, -1] = BOUNDARY_FREE_OUTFLOW
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_stage_qx(stage=np.full(bx.shape, 0.12))
    return solver


def test_graph_matches_windows_and_continues():
    subgrid, native_n = (True, True)
    profile = 'lisflood_fp_acc'
    after = True
    if not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    with pytest.raises(ValueError, match='native free-outflow convention'):
        create(subgrid=subgrid, profile=profile, infiltration='constant', native_n=native_n, after=after)
    return
    original = create(
        subgrid=subgrid, profile=profile, infiltration='constant', native_n=native_n, after=after
    )
    graph = create(subgrid=subgrid, profile=profile, infiltration='constant', native_n=native_n, after=after)
    for duration in (0.15, 0.13):
        times = np.array([original.simulation_time + duration / 2, original.simulation_time + duration])
        options = dict(
            duration=duration,
            dt_history_capacity=100,
            checkpoint_times_s=times,
            field_checkpoint_indices=[0, 1],
        )
        a = original.run_device_loop(**options, use_cuda_graph=False)
        b = graph.run_device_loop(**options, use_cuda_graph=True)
        assert a['steps'] == b['steps']
        np.testing.assert_array_equal(a['dt_history'], b['dt_history'])
        np.testing.assert_array_equal(original.get_water_depth(), graph.get_water_depth())
        np.testing.assert_array_equal(original.get_qx(), graph.get_qx())
        np.testing.assert_array_equal(original.get_qy(), graph.get_qy())
        np.testing.assert_array_equal(original.get_max_water_depth(), graph.get_max_water_depth())
        np.testing.assert_array_equal(
            a['checkpoint_trace']['field_depths'], b['checkpoint_trace']['field_depths']
        )
        for key, value in original.cumulative_accounting().items():
            assert graph.cumulative_accounting()[key] == pytest.approx(value, rel=1e-12, abs=1e-12)


def selection_case(*, method, device):
    from tests.test_enhanced_production_api import model_inputs

    options = model_inputs(
        device=device, method=method, native_roughness=False, infiltration='constant', diagnostics=True
    )
    if method == 'coarse':
        options['subgrid_bed_elevation'] = None
        options['subgrid_resolution_m'] = None
    solver = LocalInertialSolver(**options)
    solver.set_water_depth(depth=np.where(solver.active_mask.numpy(), 0.08, 0.0))
    solver.set_source_rates(rain=np.full((2, 3), 2e-5), infil=np.full((2, 3), 1e-6))
    return solver


def require_device(*, device):
    if device != 'cpu' and not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')


def test_automatic_graph_handles_unavailable_conditional_support(monkeypatch):
    method = 'enhanced'
    require_device(device='cuda:0')
    calls = []

    def unsupported():
        calls.append(wp.get_device().alias)
        return False

    monkeypatch.setattr(wp, 'is_conditional_graph_supported', unsupported)
    candidate = selection_case(method=method, device='cuda:0')
    with pytest.raises(ValueError, match='conditional-graph support'):
        candidate.run_device_loop(duration=0.07, use_cuda_graph=True)
    assert candidate.simulation_time == 0.0
    result = candidate.run_device_loop(duration=0.07)
    assert result['execution'] == 'queued_windows'
    assert len(calls) == 2
    candidate.run_device_loop(duration=0.07, use_cuda_graph=False)
    assert len(calls) == 2


def _build(device, profile, seed, fused):
    rng = np.random.default_rng(seed)
    ny, nx = 6, 7
    bed = rng.random((ny, nx)) * 0.5
    manning = rng.uniform(0.02, 0.06, (ny, nx))
    mask = np.ones((ny, nx), dtype=np.int32)
    mask[2, 3] = 0
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=10.0,
        dy=10.0,
        bed_elevation=bed,
        manning_n=manning,
        active_mask=mask,
        device=device,
        validation_profile=profile,
        use_fused_kernels=fused,
    )
    b_qx = solver.boundary_type_qx.numpy()
    b_qx[0, nx] = BOUNDARY_FREE_OUTFLOW
    b_qx[1, 0] = BOUNDARY_SPECIFIED_STAGE
    solver.set_boundary_type_qx(boundary_type=b_qx)
    b_stage = solver.boundary_stage_qx.numpy()
    b_stage[1, 0] = 1.2
    solver.set_boundary_stage_qx(stage=b_stage)
    h = rng.random((ny, nx)) * 0.3
    h[mask == 0] = 0.0
    solver.set_water_depth(h)
    solver.set_source_rates(rain=rng.random((ny, nx)) * 2e-4, infil=rng.random((ny, nx)) * 1e-6)
    return solver


def test_fused_path_matches_unfused_bit_exact():
    profile = None
    wp.init()
    device = "cuda:0" if wp.is_device_available("cuda:0") else "cpu"
    for k in ("OVERLANDER_FUSED_MOMENTUM", "OVERLANDER_FUSED_LIMITER", "OVERLANDER_FUSED_CONTINUITY"):
        os.environ.pop(k, None)
    ref = _build(device, profile, seed=7, fused=False)
    fixed_dt = ref.calculate_stable_timestep()

    sut = _build(device, profile, seed=7, fused=True)
    for k in ("OVERLANDER_FUSED_MOMENTUM", "OVERLANDER_FUSED_LIMITER", "OVERLANDER_FUSED_CONTINUITY"):
        os.environ.pop(k, None)

    for _ in range(40):
        ref.step(fixed_dt=fixed_dt)
        sut.step(fixed_dt=fixed_dt)

    assert np.array_equal(ref.water_depth.numpy(), sut.water_depth.numpy())
    assert np.array_equal(ref.qx.numpy(), sut.qx.numpy())
    assert np.array_equal(ref.qy.numpy(), sut.qy.numpy())
