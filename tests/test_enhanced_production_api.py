"""Same production model inputs, with only hydraulic method selection changed."""

import numpy as np
import pytest
from floodwarp.enhanced_solver import EnhancedSGSSolver
from floodwarp.local_inertial_solver import LocalInertialSolver
from tests.test_enhanced_production_state import STATE_RTOL, VOLUME_ATOL


def model_inputs(*, device, method, native_roughness, infiltration, diagnostics):
    native = np.indices((4, 6))[1] * 0.01
    shape = (2, 3)
    active = np.array([[1, 1, 1], [0, 1, 1]], np.int32)
    bx = np.array([[1, 0, 0, 2], [1, 5, 0, 2]], np.int32)
    by = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 1]], np.int32)
    inputs = dict(
        ny=2,
        nx=3,
        dx=2.0,
        dy=2.0,
        bed_elevation=native.reshape(2, 2, 3, 2).mean(axis=(1, 3)),
        manning_n=np.array([[0.03, 0.04, 0.05], [0.04, 0.03, 0.05]]),
        active_mask=active,
        device=device,
        hydraulic_geometry_mode=method,
        subgrid_bed_elevation=native,
        subgrid_resolution_m=1.0,
        minimum_dt=1e-8,
        maximum_dt=0.02,
        accounting_interval=4,
        boundary_type_qx=bx,
        boundary_type_qy=by,
        infiltration_method=infiltration,
        track_max_water_depth=diagnostics,
        track_cumulative_face_volumes=diagnostics,
    )
    if native_roughness:
        inputs['subgrid_manning_n'] = 0.03 + np.indices(native.shape)[0] * 0.001
    if infiltration == 'exponential':
        inputs.update(
            infiltration_f0_m_per_s=0.0003 + np.arange(6).reshape(shape) * 0.00001,
            infiltration_fd_m=np.full(shape, 0.01),
            infiltration_k_m_per_s=np.full(shape, 0.00005),
        )
    if infiltration == 'green_ampt':
        inputs.update(
            infiltration_ks_m_per_s=np.full(shape, 0.00005),
            infiltration_psi_f_m=np.full(shape, 0.05),
            infiltration_delta_theta=np.full(shape, 0.2),
        )
    return inputs


def test_enhanced_local_stepping_balances_rain_and_green_ampt_infiltration(device, monkeypatch):
    method = 'enhanced'
    native_roughness = True
    infiltration = 'green_ampt'
    # Force deferred accounting even on this small domain.
    monkeypatch.setenv('OVERLANDER_REDUCE_MASS', '1')
    model = LocalInertialSolver(
        **model_inputs(
            device=device,
            method=method,
            native_roughness=native_roughness,
            infiltration=infiltration,
            diagnostics=False,
        )
    )
    assert isinstance(model, EnhancedSGSSolver)
    assert model.hydraulic_geometry_mode == method
    active = model.active_mask.numpy()
    initial = np.where(active, 0.1, 0.0)
    model.set_water_depth(depth=initial)
    model.set_boundary_stage_qx(stage=np.full((2, 4), 0.15))
    rain = np.where(active, 0.0002, 0.0)
    model.set_source_rates(
        rain=rain, infil=np.where(active, 0.0001, 0.0), other=np.where(active, 0.00002, 0.0)
    )
    duration = 0.1
    model.run_spatially_adaptive_loop(duration=duration, max_levels=2, wet_max_level=1)
    assert model.simulation_time == pytest.approx(duration, abs=1e-12)
    depth = model.get_water_depth()
    ledger = model.cumulative_accounting()
    assert np.all(np.isfinite(depth)) and depth.min() >= 0.0
    np.testing.assert_array_equal(depth[active == 0], 0.0)
    residual = (
        depth.sum(dtype=np.float64) * 4.0
        - model.initial_volume
        - ledger['rain']
        - ledger['other_sources']
        - ledger['additional_sources']
        - ledger['boundary_inflow']
        + ledger['infiltration']
        + ledger['boundary_outflow']
    )
    assert abs(residual) < VOLUME_ATOL * 100
    assert ledger['rain'] > 0.0 and ledger['other_sources'] > 0.0
    assert ledger['infiltration'] == pytest.approx(
        model.cumulative_infiltration_m.sum(dtype=np.float64) * 4.0, rel=STATE_RTOL, abs=VOLUME_ATOL
    )
    assert model.get_component_state()['volume_m3'].min() >= 0.0
    native_depth = model.get_native_water_depth()
    np.testing.assert_allclose(
        native_depth.sum(dtype=np.float64),
        model.get_water_depth().sum(dtype=np.float64) * 4.0,
        rtol=STATE_RTOL,
        atol=VOLUME_ATOL * 10,
    )
