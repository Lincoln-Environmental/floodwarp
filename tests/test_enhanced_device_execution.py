"""Forcing, checkpoint parity and CFL retries on the component solver."""

import numpy as np
import pytest
import warp as wp
from floodwarp.config import WP_FLOAT
from floodwarp.enhanced_geometry import component_volumes
from floodwarp.inputs import terrain_from_array
from floodwarp.model import create_model, diagnostics
from floodwarp.rainfall import Hyetograph
from tests.forcing_helpers import prepare_stage_controller, stage_variation_cap
from tests.test_enhanced_production_state import STATE_ATOL, STATE_RTOL, VOLUME_ATOL, create


@pytest.fixture
def execution(device):
    return device, device != "cpu" and wp.is_conditional_graph_supported()


def component_model(*, device, formulation, transport, infiltration, after):
    bed = np.ones((5, 15))
    bed[1, :] = 0.0
    bed[3, :] = 0.0
    bed[2, :] = 0.1
    soil = {}
    if infiltration == 'exponential':
        soil = dict(infiltration_f0_m_per_s=0.0003, infiltration_fd_m=0.01, infiltration_k_m_per_s=0.00005)
    if infiltration == 'green_ampt':
        soil = dict(infiltration_ks_m_per_s=0.00005, infiltration_psi_f_m=0.05, infiltration_delta_theta=0.2)
    model = create(
        bed=bed,
        factor=5,
        device=device,
        method=infiltration,
        momentum_formulation=formulation,
        momentum_transport=transport,
        subgrid_manning_n=0.03 + np.indices(bed.shape)[1] * 0.0001,
        **soil,
    )
    model.apply_sources_after_momentum = after
    mask = model.boundary_type_qx.numpy()
    mask[:, 0] = 3
    mask[:, -1] = 2
    model.set_boundary_type_qx(boundary_type=mask)
    model.set_boundary_stage_qx(stage=np.full(mask.shape, 0.2))
    initial = np.zeros_like(bed)
    initial[1, :5] = 0.25
    model.set_component_state(
        volume=component_volumes(geometry=model._enhanced_geometry, native_depth=initial)
    )
    model.set_source_rates(
        infil=np.array([[0.0001, 0.0002, 0.00015]]), other=np.array([[0.00001, 0.0, 0.00002]])
    )
    model.set_additional_source_rate(rate=np.array([[0.0, 0.00002, 0.00001]]))
    model.set_infiltration_exclusion_mask(mask=np.array([[1, 0, 0]], np.int32))
    model.set_infiltration_storage_limit_m(limit_m=np.array([[0.00001, 0.00002, 0.000005]]))
    model.set_rainfall_spatial_multiplier(multiplier=np.array([[1.0, 0.7, 1.3]]))
    return model


def forcing():
    rain = Hyetograph(
        node_times_s=np.array([0.0, 0.04, 0.085, 0.13]),
        node_rates_m_per_s=np.array([0.0002, 0.0004, 0.0001, 0.0]),
        storm_type='test',
        metadata={},
    )
    stage = (np.array([0.0, 0.07, 0.15]), np.array([0.2, 0.15, 0.27]))
    return rain, stage


def run_host(*, model, duration, rain, stage, checkpoints):
    history = []
    fields = []
    volume = []
    end = model.simulation_time + duration
    initial_rate = rain.rate_at(model.simulation_time)
    model.set_uniform_rainfall_rate(rainfall_rate=initial_rate)
    index = 0
    buffers = prepare_stage_controller(solver=model, series=stage)
    while model.simulation_time < end - 1e-13:
        t = model.simulation_time
        remaining = end - t
        if t < rain.duration_s:
            remaining = min(remaining, rain.next_breakpoint_after(t) - t)
        if index < len(checkpoints):
            remaining = min(remaining, checkpoints[index] - t)
        later = stage[0][stage[0] > t]
        if later.size:
            remaining = min(remaining, float(later[0] - t))
        boundary = model.boundary_stage_qx.numpy()
        types = model.boundary_type_qx.numpy()
        boundary[types == 3] = np.interp(t, *stage)
        model.set_boundary_stage_qx(stage=boundary)
        cap = min(model.maximum_dt, remaining)
        if model.adaptive_dt_growth_factor is not None and model._adaptive_dt_reference > 0.0:
            cap = min(cap, model._adaptive_dt_reference * model.adaptive_dt_growth_factor)
        variation_cap = stage_variation_cap(solver=model, series=stage, buffers=buffers, time=t, cap=cap)
        boundary[types == 3] = max(np.interp(t, *stage), np.interp(t + cap, *stage))
        model.set_boundary_stage_qx(stage=boundary)
        bound = max(rain.rate_at(t), rain.rate_at(t + cap)) if t < rain.duration_s else 0.0
        model.set_uniform_rainfall_rate(rainfall_rate=bound)
        dt = min(variation_cap, model.calculate_stable_timestep(remaining_time=remaining))
        sample = t if model.apply_sources_after_momentum else t + 0.5 * dt
        rate = rain.rate_at(sample) if sample < rain.duration_s else 0.0
        model.set_uniform_rainfall_rate(rainfall_rate=rate)
        boundary = model.boundary_stage_qx.numpy()
        types = model.boundary_type_qx.numpy()
        boundary[types == 3] = np.interp(t + 0.5 * dt, *stage)
        model.set_boundary_stage_qx(stage=boundary)
        model.step(remaining_time=remaining, fixed_dt=dt)
        history.append(dt)
        if index < len(checkpoints) and abs(model.simulation_time - checkpoints[index]) < 1e-12:
            fields.append(model.get_water_depth().copy())
            volume.append(model.get_component_state()['volume_m3'].sum(dtype=np.float64))
            index += 1
    assert index == len(checkpoints)
    return np.asarray(history), np.asarray(fields), np.asarray(volume)


def test_host_device_complete_forcing_soil_and_checkpoint_parity(execution):
    formulation, transport = ('transport_star', 'kinetic')
    infiltration = 'green_ampt'
    after = True
    device, graph = execution
    host = component_model(
        device=device, formulation=formulation, transport=transport, infiltration=infiltration, after=after
    )
    candidate = component_model(
        device=device, formulation=formulation, transport=transport, infiltration=infiltration, after=after
    )
    rain, stage = forcing()
    checkpoints = np.array([0.05, 0.105, 0.15])
    expected_dt, expected_fields, expected_volume = run_host(
        model=host, duration=0.15, rain=rain, stage=stage, checkpoints=checkpoints
    )
    candidate.set_uniform_rainfall_rate(rainfall_rate=rain.rate_at(0.0))
    result = candidate.run_device_loop(
        duration=0.15,
        sync_interval=7,
        rainfall_hyetograph=rain,
        stage_series_qx=stage,
        checkpoint_times_s=checkpoints,
        field_checkpoint_indices=[0, 1, 2],
        checkpoint_outlet_rows=[1],
        dt_history_capacity=4096,
        use_cuda_graph=graph,
    )
    assert result['steps'] == len(expected_dt)
    np.testing.assert_allclose(result['dt_history'], expected_dt, rtol=2e-13, atol=1e-14)
    for key, value in host.get_component_state().items():
        np.testing.assert_allclose(
            candidate.get_component_state()[key], value, rtol=STATE_RTOL, atol=STATE_ATOL, err_msg=key
        )
    np.testing.assert_allclose(candidate.get_qx(), host.get_qx(), rtol=STATE_RTOL, atol=STATE_ATOL)
    np.testing.assert_array_equal(result['checkpoint_trace']['times_s'], checkpoints)
    np.testing.assert_allclose(
        result['checkpoint_trace']['field_depths'], expected_fields, rtol=STATE_RTOL, atol=STATE_ATOL
    )
    np.testing.assert_allclose(
        result['checkpoint_trace']['volume_m3'], expected_volume, rtol=STATE_RTOL, atol=STATE_ATOL
    )
    for key, value in host.cumulative_accounting().items():
        assert candidate.cumulative_accounting()[key] == pytest.approx(value, rel=STATE_RTOL, abs=STATE_ATOL)
    for key, value in host.get_cumulative_face_volumes().items():
        actual = candidate.get_cumulative_face_volumes()[key]
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(actual, value, rtol=STATE_RTOL, atol=STATE_ATOL)
        elif value is not None:
            assert actual == pytest.approx(value, rel=STATE_RTOL, abs=STATE_ATOL)
    state = candidate.get_component_state()
    a = candidate.cumulative_accounting()
    residual = (
        state['volume_m3'].sum(dtype=np.float64)
        - candidate.initial_volume
        - a['rain']
        - a['other_sources']
        - a['additional_sources']
        - a['boundary_inflow']
        + a['infiltration']
        + a['boundary_outflow']
    )
    assert abs(residual) < VOLUME_ATOL * 10
    assert state['volume_m3'].min() >= 0.0
    assert candidate.simulation_time == pytest.approx(0.15, abs=1e-13)


def source_model(*, device, method, after=False, momentum_integration='legacy'):
    options = {}
    if method == 'exponential':
        options = dict(infiltration_f0_m_per_s=0.0008, infiltration_fd_m=0.001, infiltration_k_m_per_s=0.0001)
    if method == 'green_ampt':
        options = dict(
            infiltration_ks_m_per_s=0.0001, infiltration_psi_f_m=0.05, infiltration_delta_theta=0.2
        )
    model = create(
        bed=np.zeros((5, 15)),
        factor=5,
        device=device,
        method=method,
        component_timestep='provisional',
        maximum_dt=60.0,
        adaptive_dt_growth_factor=None,
        momentum_integration=momentum_integration,
        **options,
    )
    model.apply_sources_after_momentum = after
    model.set_source_rates(rain=np.array([[0.003, 0.0015, 0.003]]), infil=np.full((1, 3), 0.0002))
    return model


def test_global_source_retries_preserve_accounting_and_accepted_cfl(device):
    graph = None
    method = 'exponential'
    after = True
    momentum_integration = 'analytic'
    model = source_model(device=device, method=method, after=after, momentum_integration=momentum_integration)
    result = model.run_device_loop(duration=120.0, use_cuda_graph=graph, dt_history_capacity=10000)
    stats = model.provisional_timestep_statistics()
    ledger = model.cumulative_accounting()
    state = model.get_component_state()
    assert result['steps'] > 0 and stats['checks'] >= result['steps']
    assert stats['maximum_accepted_courant'] <= float(model.cfl_number) * (1 + 1e-12)
    assert state['volume_m3'].min() >= 0.0
    expected = (
        model.initial_volume
        + ledger['rain']
        - ledger['infiltration']
        + ledger['boundary_inflow']
        - ledger['boundary_outflow']
    )
    np.testing.assert_allclose(
        state['volume_m3'].sum(dtype=np.float64), expected, rtol=STATE_RTOL, atol=VOLUME_ATOL
    )
    assert ledger['rain'] == pytest.approx(120.0 * 75.0 * 0.0025, rel=STATE_RTOL)
    np.testing.assert_array_equal(model._ec_source_ledger.numpy(), 0.0)


def flat_model(*, device, method='li', **options):
    terrain = terrain_from_array(
        elevation=np.zeros((2, 4)), dx=1.0, dy=1.0, row_order='south_to_north', vertical_datum='local'
    )
    return create_model(terrain=terrain, device=device, solver_method=method, **options)


def test_stage_pulse_is_sampled_before_cfl_and_nodes_are_visited(device):
    graph = None
    profile = 'lisflood_fp_acc'
    model = flat_model(
        device=device, explicit_maximum_dt=60.0, adaptive_dt_growth_factor=None, validation_profile=profile
    )
    solver = model.solver
    boundary = solver.boundary_type_qx.numpy().copy()
    boundary[:, 0] = 3
    solver.set_boundary_type_qx(boundary_type=boundary)
    result = solver.run_device_loop(
        duration=4.0,
        use_cuda_graph=graph,
        stage_series_qx=(np.array([0.0, 1.0, 2.0, 4.0]), np.array([0.0, 1.0, 0.0, 0.0])),
        dt_history_capacity=1000,
    )
    times = np.cumsum(result['dt_history'])
    assert np.min(np.abs(times - 1.0)) < 1e-12 and np.min(np.abs(times - 2.0)) < 1e-12
    assert solver.cumulative_accounting()['boundary_inflow'] > 0.001
    peak_index = int(np.argmin(np.abs(times - 1.0))) + 1
    assert result['dt_history'][peak_index] <= float(solver.cfl_number) / np.sqrt(float(solver.gravity)) * (
        1 + 1e-12
    )
    assert abs(diagnostics(model=model)['residual_m3']) < 1e-10


def test_lts_graph_recaptures_changed_parameters_and_buffers():
    if not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    solver = create(
        bed=np.zeros((2, 4)),
        factor=2,
        device='cuda:0',
        track_max_water_depth=False,
        track_cumulative_face_volumes=False,
    )
    solver.run_spatially_adaptive_loop(duration=0.04, max_levels=0, wet_max_level=0, use_device_graph=True)
    first = solver._lts_subcycle_graph
    solver.gravity = WP_FLOAT(8.0)
    solver.run_spatially_adaptive_loop(duration=0.04, max_levels=0, wet_max_level=0, use_device_graph=True)
    assert solver._lts_subcycle_graph is not first
    second = solver._lts_subcycle_graph
    solver.rainfall_rate = wp.clone(solver.rainfall_rate)
    solver.run_spatially_adaptive_loop(duration=0.04, max_levels=0, wet_max_level=0, use_device_graph=True)
    assert solver._lts_subcycle_graph is not second
