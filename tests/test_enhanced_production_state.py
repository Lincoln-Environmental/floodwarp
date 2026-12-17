"""Subgrid storage components, geometric connectivity and structures."""

import numpy as np
import pytest
import warp as wp
from floodwarp.config import NP_FLOAT
from floodwarp.enhanced_cache import load_geometry_cache, save_geometry_cache
from floodwarp.enhanced_geometry import build_component_geometry, pack_coefficients
from floodwarp.enhanced_solver import EnhancedSGSSolver
from floodwarp.subgrid_geometry import build_subgrid_geometry, storage_from_stage
from tests.test_hydraulic_structures import culvert

STATE_RTOL = 4e-6 if NP_FLOAT == np.float32 else 2e-12
STATE_ATOL = 1e-8 if NP_FLOAT == np.float32 else 1e-15
VOLUME_ATOL = 2e-6 if NP_FLOAT == np.float32 else 1e-13


def create(*, bed, factor, device, method='constant', mask=None, **kwargs):
    shape = tuple(n // factor for n in bed.shape)
    options = dict(
        ny=shape[0],
        nx=shape[1],
        dx=float(factor),
        dy=float(factor),
        bed_elevation=bed.reshape(shape[0], factor, shape[1], factor).mean(axis=(1, 3)),
        manning_n=np.full(shape, 0.03),
        active_mask=np.ones(shape, np.int32) if mask is None else mask,
        subgrid_bed_elevation=bed,
        subgrid_resolution_m=1.0,
        device=device,
        minimum_dt=1e-7,
        maximum_dt=0.02,
        track_max_water_depth=True,
        track_cumulative_face_volumes=True,
        infiltration_method=method,
    )
    options.update(kwargs)
    return EnhancedSGSSolver(maximum_stage_m=float(bed.max() + 2.0), **options)


def parallel():
    bed = np.ones((5, 5))
    bed[1, :] = 0.0
    bed[3, :] = 0.0
    return bed


def test_open_outlet_does_not_draw_from_other_independent_storage(device):
    s = create(bed=parallel(), factor=5, device=device)
    s.set_component_state(volume=np.array([1.5, 0.0]))
    bx = s.boundary_type_qx.numpy()
    bx[:, 1] = 2
    s.set_boundary_type_qx(boundary_type=bx)
    for _ in range(20):
        s.step(fixed_dt=0.02)
    state = s.get_component_state()
    ledger = s.cumulative_accounting()
    assert state['volume_m3'][0] < 1.5 and state['volume_m3'][1] == 0.0
    assert ledger['boundary_outflow'] > 0.0
    assert float(state['volume_m3'].sum(dtype=np.float64)) + ledger['boundary_outflow'] == pytest.approx(
        1.5, abs=VOLUME_ATOL
    )
    assert s.get_qx()[0, 1] * 5 == pytest.approx(
        state['discharge_m3_per_s'][s._enhanced_geometry.external_side == 1].sum()
    )


def test_global_checkpoint_covers_component_momentum_peak_and_soil(device):
    bed = parallel()
    bed[2, :] = 0.1
    s = create(bed=bed, factor=5, device=device)
    s.set_component_state(volume=np.array([1.5, 0.0]))
    s.set_source_rates(rain=np.array([[0.001]]), infil=np.array([[0.0002]]))
    for _ in range(3):
        s.step(fixed_dt=0.02)
    snapshot = s.capture_state()
    before = {name: value.numpy().copy() for name, value in vars(s).items() if isinstance(value, wp.array)}
    s.step(fixed_dt=0.01)
    expected = s.get_component_state()
    s.restore_state(state=snapshot)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(s, name).numpy(), value, err_msg=name)
    s.step(fixed_dt=0.01)
    after = s.get_component_state()
    for name, value in expected.items():
        np.testing.assert_allclose(after[name], value, rtol=STATE_RTOL, atol=STATE_ATOL)


def geometry_arguments(*, unbounded):
    bed = np.array([[0.0, 0.3, 0.0, 0.4], [0.1, 0.2, 0.1, 0.5], [0.0, 0.4, 0.0, 0.3], [0.1, 0.2, 0.1, 0.4]])
    return dict(
        bed_m=bed,
        factor=2,
        resolution_m=1.0,
        manning_n=0.03 + np.arange(bed.size).reshape(bed.shape) * 0.001,
        maximum_stage_m=2.0,
        open_sides=(0, 1, 2, 3),
        formulation='transport_star',
        interpolation_tolerance=0.02,
        maximum_ports_per_cell=512,
        maximum_rows_per_port=32768,
        unbounded_stage=unbounded,
    )


def test_cache_roundtrip_and_corruption_are_explicit(tmp_path):
    geometry = pack_coefficients(
        geometry=build_component_geometry(**geometry_arguments(unbounded=True)), relative_tolerance=0.005
    )
    key = 'test_geometry'
    assert load_geometry_cache(directory=tmp_path, key=key) is None
    save_geometry_cache(geometry=geometry, directory=tmp_path, key=key)
    result, elapsed = load_geometry_cache(directory=tmp_path, key=key)
    assert elapsed >= 0.0
    for name, value in vars(geometry).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, getattr(result, name), err_msg=name)
        else:
            assert value == getattr(result, name)
    path = tmp_path / (key + '.npz')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays['sill'] = arrays['sill'].copy()
    arrays['sill'][0] += 0.001
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='checksum'):
        load_geometry_cache(directory=tmp_path, key=key)


def test_component_multirate_momentum_is_conservative_and_reduces_updates(device):
    model = create(
        bed=np.zeros((2, 32)),
        factor=2,
        device=device,
        method='none',
        track_max_water_depth=False,
        track_cumulative_face_volumes=False,
        maximum_dt=1.0,
        adaptive_dt_growth_factor=None,
    )
    model.set_water_depth(depth=np.array([[1.5] + [0.02] * 15]))
    observed = []

    def record_levels(macro_steps, time_s, schedule):
        observed.append(model._ec_lts_levels.numpy().copy())

    result = model.run_spatially_adaptive_loop(
        duration=2.0, max_levels=3, wet_max_level=3, drainage_max_level=-1, on_macro_sync=record_levels
    )
    volume = model.get_component_state()['volume_m3']
    assert volume.min() >= 0.0
    assert volume.sum(dtype=np.float64) == pytest.approx(model.initial_volume, abs=VOLUME_ATOL * 100)
    assert any(np.any(levels > 0) for levels in observed)
    assert result['component_momentum_updates'] < model._connection_count * result['base_steps']
    assert result['component_volume_updates'] == model._component_count * result['base_steps']
    assert result['component_continuity_base_clock']
    assert result['cell_work_fraction'] == 1.0


def test_lts_never_pools_disconnected_storage(device):
    bed = np.ones((5, 15))
    bed[1, :] = 0.0
    bed[3, :] = 0.0
    model = create(
        bed=bed,
        factor=5,
        device=device,
        track_max_water_depth=False,
        track_cumulative_face_volumes=False,
        maximum_dt=0.2,
    )
    model.set_component_state(volume=np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0]))
    boundary = model.boundary_type_qx.numpy()
    boundary[:, -1] = 2
    model.set_boundary_type_qx(boundary_type=boundary)
    model.run_spatially_adaptive_loop(duration=2.0, max_levels=3, wet_max_level=2)
    volume = model.get_component_state()['volume_m3']
    np.testing.assert_array_equal(volume[1::2], 0.0)
    assert volume.sum(dtype=np.float64) + model.cumulative_accounting()['boundary_outflow'] == pytest.approx(
        1.5, abs=VOLUME_ATOL * 20
    )


def close_interfaces(*, model):
    model.set_boundary_type_qx(boundary_type=np.ones((model.ny, model.nx + 1), dtype=np.int32))
    model.set_boundary_type_qy(boundary_type=np.ones((model.ny + 1, model.nx), dtype=np.int32))


def test_structures_compete_for_only_their_component_donor_volume(device):
    records = tuple(culvert(id=str(k), outlet_col=k + 1) for k in range(4))
    bed = np.zeros((2, 10))
    model = create(bed=bed, factor=2, device=device, structures=records)
    close_interfaces(model=model)
    model.set_water_depth(depth=np.array([[0.001, 0.0, 0.0, 0.0, 0.0]]))
    model._apply_structure_transfers(dt=100.0)
    result = model.get_component_state()['volume_m3']
    assert result.min() >= 0.0
    assert result.sum(dtype=np.float64) == pytest.approx(0.004, abs=VOLUME_ATOL)
    np.testing.assert_allclose(result[1:], 0.001, rtol=STATE_RTOL, atol=STATE_ATOL)
    assert all(record['limiter_activations'] == 1 for record in model.get_structure_diagnostics())


def test_native_input_unchanged_and_geometry_matches_original():
    shape = (3, 4)
    ny, nx = shape
    factor = 3
    rng = np.random.default_rng(204)
    original = rng.uniform(0, 3, (ny * factor, nx * factor))
    native = original[::-1, ::-1]
    before = native.copy()
    expected_z = np.sort(
        before.reshape(ny, factor, nx, factor).transpose(0, 2, 1, 3).reshape(ny, nx, -1), axis=2
    )
    for repeat in range(2):
        geometry = build_subgrid_geometry(
            ny=ny, nx=nx, dx=3.0, dy=3.0, subgrid_bed_elevation=native, subgrid_resolution_m=1.0
        )
        np.testing.assert_array_equal(native, before)
        np.testing.assert_array_equal(geometry.cell_z, expected_z)
        assert not np.shares_memory(geometry.cell_z, native)
        eta = np.full(shape, 1.5)
        expected_storage = np.maximum(1.5 - before, 0).reshape(ny, factor, nx, factor).mean(axis=(1, 3))
        np.testing.assert_allclose(
            storage_from_stage(geometry=geometry, stage=eta), expected_storage, atol=1e-15
        )
        np.testing.assert_array_equal(geometry.face_z_x[:, 0], before[:, 0].reshape(ny, factor))
        np.testing.assert_array_equal(geometry.face_z_y[0], before[0].reshape(nx, factor))
