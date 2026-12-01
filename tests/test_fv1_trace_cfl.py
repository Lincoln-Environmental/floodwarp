"""Tighter FV1 CFL controls for reconstructed depths and source updates."""

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver


def test_trace_cfl_uses_undoubled_uniform_depth(tmp_path):
    shape = (6, 7)
    options = dict(
        nx=shape[1], ny=shape[0], dx=1.0, dy=2.0, maximum_dt=1.0,
        bed_elevation=np.full(shape, 1.0e6), manning_n=0.035,
        active_mask=np.ones(shape, dtype=bool), bed_reconstruction="limited_linear",
    )
    original = FullSWESolver(**options)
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
