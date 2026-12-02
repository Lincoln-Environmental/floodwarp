"""Tighter FV1 CFL controls for reconstructed depths and source updates."""

import json

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable"),
)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(("method", "options"), [
    pytest.param("fv1", {"execution_mode": "dense"}, id="fv1-dense"),
    pytest.param("fv1", {}, id="fv1-sparse"),
    pytest.param("fv1_hancock", {}, id="hancock"),
    pytest.param("fv1_hancock", {"flux_precision": "fp32_wet", "predictor_precision": "fp32_advection"},
                 id="hancock-combined"),
])
def test_closed_thin_film_transport_and_lake_balance(device, axis, method, options):
    shape = (3, 1) if axis == 0 else (1, 3)
    film_depth = 0.00005
    initial = np.array([0.0, film_depth, 0.0]).reshape(shape)
    bed = np.zeros(shape)
    for elevation in (bed, -initial):
        terrain = terrain_from_array(elevation=elevation, dx=1.0, dy=1.0,
                                     row_order="south_to_north", vertical_datum="local")
        solver = create_model(terrain=terrain, solver_method=method, device=device,
                              initial_depth=initial, explicit_maximum_dt=1.0,
                              dry_depth=0.0001, **options).solver
        solver.run_device_loop(duration=1.0)
        depth = solver.get_water_depth().ravel()
        assert solver.time == 1.0
        assert np.isfinite(depth).all() and depth.min() >= 0.0
        assert depth.sum() == pytest.approx(film_depth, abs=1e-18)
        budget = solver.cumulative_accounting()
        assert budget["boundary_inflow"] == budget["boundary_outflow"] == 0.0
        assert abs(budget["residual"]) < 1e-18
        if elevation is bed:
            transfer = 0.5 * film_depth * np.sqrt(solver.gravity * film_depth)
            np.testing.assert_allclose(depth[[0, 2]], transfer, rtol=2e-14, atol=0.0)
        else:
            np.testing.assert_array_equal(depth, initial.ravel())
            np.testing.assert_array_equal(solver.get_momentum(), np.zeros((2, *shape)))


@pytest.mark.parametrize("method", ["fv1", "fv1_hancock"])
def test_thin_film_checkpoint_requires_recorded_revision(tmp_path, method):
    terrain = terrain_from_array(elevation=np.zeros((1, 3)), dx=1., dy=1.,
                                 row_order="south_to_north", vertical_datum="local")
    options = dict(terrain=terrain, solver_method=method, initial_depth=[[0., 0.00005, 0.]],
                   dry_depth=0.0001, explicit_maximum_dt=1.)
    model = create_model(**options)
    path = tmp_path / "film.npz"
    save_checkpoint(model=model, path=path)
    replay = create_model(**options)
    load_checkpoint(model=replay, path=path)
    advance(model=replay, end_time=1.)
    depth = replay.solver.get_water_depth().ravel()
    assert depth[0] == pytest.approx(depth[2], rel=2e-14)
    assert depth[0] > 0. and depth.min() >= 0.
    assert depth.sum() == pytest.approx(0.00005, abs=1e-18)

    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    for name, key in (("metadata", "configuration"), ("_direct_manifest", "identity")):
        receipt = json.loads(str(arrays[name]))
        config = receipt[key] if name == "metadata" else receipt[key]["numerical"]
        assert config.pop("thin_film_flux_revision") == 2
        arrays[name] = np.asarray(json.dumps(receipt))
    historical = tmp_path / "unversioned.npz"
    np.savez(file=historical, **arrays)
    with pytest.raises(ValueError, match="thin-film flux revision"):
        replay.solver.load_checkpoint(path=historical)
    with pytest.raises(ValueError, match="thin-film flux revision"):
        load_checkpoint(model=replay, path=historical)
    assert replay.solver.time == 1.


def test_trace_cfl_uses_undoubled_uniform_depth(tmp_path):
    shape = (6, 7)
    options = dict(
        nx=shape[1], ny=shape[0], dx=1.0, dy=2.0, maximum_dt=1.0,
        bed_elevation=np.full(shape, 1.0e6), manning_n=0.035,
        active_mask=np.ones(shape, dtype=bool), bed_reconstruction="limited_linear",
    )
    original = FullSWESolver(**options, cfl_depth_bound="doubled")
    envelope = FullSWESolver(**options, cfl_depth_bound="trace_envelope")
    for solver in (original, envelope):
        solver.set_water_depth(depth=1.0)
    old_dt = original.step()
    dt = envelope.step()
    np.testing.assert_allclose(dt, 0.4 / (np.sqrt(9.81) * 1.5), rtol=2e-14)
    np.testing.assert_allclose(dt / old_dt, np.sqrt(2.0), rtol=2e-14)
    np.testing.assert_array_equal(envelope.get_water_depth(), np.ones(shape))
    np.testing.assert_array_equal(envelope.get_momentum(), np.zeros((2, *shape)))
    with pytest.raises(ValueError, match="configuration"):
        original.restore_state(state=envelope.capture_state())
    path = tmp_path / "trace_cfl.npz"
    envelope.save_checkpoint(path=path)
    resumed = FullSWESolver(**options, cfl_depth_bound="trace_envelope")
    resumed.load_checkpoint(path=path)
    assert resumed.step() == envelope.step()
    np.testing.assert_array_equal(resumed.get_conservative_state(), envelope.get_conservative_state())


def test_trace_cfl_includes_unforced_characteristic_stage():
    solver = FullSWESolver(
        nx=1, ny=1, dx=1.0, dy=1.0, bed_elevation=np.zeros((1, 1)),
        manning_n=0.035, active_mask=np.ones((1, 1), dtype=bool),
        bed_reconstruction="limited_linear", cfl_depth_bound="trace_envelope",
        stage_boundary_momentum="characteristic",
    )
    solver.set_water_depth(depth=1.0)
    solver.set_boundary_type_qx(boundary_type=np.array([[1, 3]], dtype=np.int32))
    solver.set_boundary_stage_qx(stage=np.zeros((1, 2)))
    dt = solver.step()
    # Sonic outflow has depth 4/9 and normal signal 4/3 of the interior c.
    np.testing.assert_allclose(dt, 0.4 / ((7.0 / 3.0) * np.sqrt(9.81)), rtol=2e-14)
    assert solver.cumulative_accounting()["boundary_outflow"] > 0.0


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable"),
)])
def test_trace_cfl_conserves_rising_rain_and_stage_on_dry_mask(device):
    y, x = np.indices((9, 17))
    active = (x > 0) & ~((x == 4) & (y < 4))
    options = dict(
        nx=x.shape[1], ny=x.shape[0], dx=1.0, dy=2.0,
        bed_elevation=1.0e6 - 0.03*x + 0.01*y, manning_n=0.035,
        active_mask=active, bed_reconstruction="limited_linear",
        cfl_depth_bound="trace_envelope", device=device, maximum_dt=1.0,
    )
    bx = np.zeros((x.shape[0], x.shape[1] + 1), dtype=np.int32)
    bx[:, 1], bx[:, -1] = 3, 2
    sparse = FullSWESolver(**options)
    dense = FullSWESolver(**options, execution_mode="dense")
    for solver in (sparse, dense):
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_stage_qx(stage=np.full(bx.shape, 1.0e6 + 0.10))
        solver.set_rainfall_hyetograph(times_s=[0.0, 0.17, 2.4, 4.0],
                                      rates_m_s=[0.0, 0.04, 0.025, 0.0])
        solver.set_rainfall_spatial_multiplier(multiplier=np.where(x < 8, 0.0, 0.4))
        solver.set_exponential_infiltration(f0=0.02, fd=0.03, conductivity=0.001)
        solver.run_device_loop(duration=6.0)
        h = solver.get_water_depth()
        assert np.isfinite(h).all() and h.min() >= 0.0
        balance = solver.cumulative_accounting()
        assert balance["boundary_inflow"] > 0.0
        assert balance["infiltration"] > 0.0
        assert abs(balance["residual"]) <= 1e-8 * max(1.0, balance["rain"] + balance["boundary_inflow"])
    np.testing.assert_array_equal(sparse.get_conservative_state(), dense.get_conservative_state())
    assert sparse.steps == dense.steps


@pytest.mark.parametrize("wet_neighbor", [False, True])
def test_trace_cfl_includes_dry_rarefaction_after_hydrostatic_cut(wet_neighbor):
    # Either the neighbour starts dry, or the sill removes the full depth
    # of its wet trace. Mirror the face and rotate it in the second case.
    bed = np.array([[0.0], [2.0]]) if wet_neighbor else np.zeros((1, 2))
    depth = np.array([[1.0], [1.0]]) if wet_neighbor else np.array([[1.0, 0.0]])
    solver = FullSWESolver(
        ny=bed.shape[0], nx=bed.shape[1], dx=1.0, dy=1.0,
        bed_elevation=bed, active_mask=np.ones_like(bed, dtype=bool),
        manning_n=0.035, bed_reconstruction="limited_linear",
    )
    solver.set_water_depth(depth=depth)
    assert solver.cfl_depth_bound == "trace_envelope"
    dt = solver.step()
    np.testing.assert_allclose(dt, 0.4 / (3.0 * np.sqrt(9.81)), rtol=2e-14)
    assert solver.get_water_depth().min() >= 0.0
    assert abs(solver.cumulative_accounting()["residual"]) < 1e-12


def test_trace_cfl_dry_uphill_sill_does_not_restrict_a_lake():
    bed = np.array([[0.0, 2.0]])
    solver = FullSWESolver(
        ny=1, nx=2, dx=1.0, dy=1.0, bed_elevation=bed,
        active_mask=np.ones_like(bed, dtype=bool), manning_n=0.035,
        bed_reconstruction="limited_linear",
    )
    solver.set_water_depth(depth=np.array([[1.0, 0.0]]))
    dt = solver.step()
    np.testing.assert_allclose(dt, 0.4 / (2.0 * np.sqrt(9.81)), rtol=2e-14)
    np.testing.assert_array_equal(solver.get_water_depth(), [[1.0, 0.0]])
    np.testing.assert_array_equal(solver.get_momentum(), np.zeros((2, 1, 2)))


def test_trace_cfl_bounds_rain_driven_dry_fan_and_replays_endpoint_checkpoint(tmp_path):
    options = dict(
        ny=1, nx=2, dx=2.0, dy=1.0,
        bed_elevation=np.zeros((1, 2)), active_mask=np.ones((1, 2), dtype=bool),
        manning_n=0.035, bed_reconstruction="limited_linear",
        maximum_dt=0.5, cfl_depth_bound="trace_envelope",
    )
    old = FullSWESolver(**options, cfl_trace_revision=1)
    revised = FullSWESolver(**options)
    for solver in (old, revised):
        solver.set_source_rates(rain=np.array([[1.0, 0.0]]))
    assert "cfl_trace_revision" not in old.capture_state()["configuration"]
    checkpoint = tmp_path / "endpoint_trace.npz"
    old.save_checkpoint(path=checkpoint)
    with pytest.raises(ValueError, match="configuration"):
        revised.load_checkpoint(path=checkpoint)
    replay = FullSWESolver(**options, cfl_trace_revision=1)
    replay.load_checkpoint(path=checkpoint)
    wave = np.sqrt(9.81 * 0.5)
    np.testing.assert_allclose(old.step(), 0.4 / (1.5 * wave), rtol=2e-14)
    assert old.time == replay.step()
    np.testing.assert_array_equal(old.get_conservative_state(), replay.get_conservative_state())
    np.testing.assert_allclose(revised.step(), 0.4 / (2.0 * wave), rtol=2e-14)
    assert revised.get_water_depth()[0, 1] > 0.0
