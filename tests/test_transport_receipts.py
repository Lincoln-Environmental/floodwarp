"""Accepted source/face receipts use the ordinary native hydraulic update."""

import numpy as np
import pytest

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, MUSCLEulerSolver


def _solver(*, method, execution_mode="dense", nx=3, ny=2):
    factory = FV2Solver if method == "fv2" else FullSWESolver
    solver = factory(
        nx=nx,
        ny=ny,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.025,
        active_mask=np.ones((ny, nx), dtype=bool),
        device="cpu",
        maximum_dt=0.02,
        execution_mode=execution_mode,
    )
    solver.set_water_depth(depth=np.linspace(0.1, 0.2, nx * ny).reshape(ny, nx))
    solver.set_source_rates(rain=0.002, infil=0.001)
    return solver


@pytest.mark.parametrize(
    "method,execution", [("fv1", "dense"), ("fv1", "sparse"), ("fv2", "dense")]
)
def test_recording_preserves_native_state_and_exact_water_receipts(method, execution):
    ordinary = _solver(method=method, execution_mode=execution)
    recorded = _solver(method=method, execution_mode=execution)
    for _ in range(3):
        ordinary.step(fixed_dt=0.02)
        receipt = recorded.step_with_receipt(fixed_dt=0.02)
        first, second = ordinary.capture_state(), recorded.capture_state()
        assert first["time"] == second["time"]
        assert first["steps"] == second["steps"]
        for name in first["arrays"]:
            np.testing.assert_array_equal(first["arrays"][name], second["arrays"][name])
        area = recorded.dx * recorded.dy
        balance = area * (receipt.water_depth_end - receipt.water_depth_start)
        balance += np.diff(receipt.qx_volume, axis=1) + np.diff(
            receipt.qy_volume, axis=0
        )
        balance -= area * (receipt.injection_depth - receipt.extraction_depth)
        np.testing.assert_allclose(balance, 0.0, rtol=0.0, atol=5.0e-16)
        np.testing.assert_allclose(
            receipt.injection_depth, 0.002 * receipt.duration, atol=1.0e-18
        )
        np.testing.assert_allclose(
            receipt.extraction_depth, 0.001 * receipt.duration, atol=1.0e-18
        )
        assert not receipt.water_depth_end.flags.writeable
        assert not receipt.stages[0].qx_volume.flags.writeable


@pytest.mark.parametrize("method", ["fv1", "fv2"])
def test_recorded_infiltration_is_the_actual_availability_limited_amount(method):
    solver = _solver(method=method, nx=1, ny=1)
    solver.set_water_depth(depth=0.0001)
    solver.set_source_rates(rain=0.0, infil=1.0)
    receipt = solver.step_with_receipt(fixed_dt=0.01)
    np.testing.assert_array_equal(receipt.extraction_depth, 0.0001)
    np.testing.assert_array_equal(receipt.water_depth_end, 0.0)
    assert float(receipt.extraction_depth[0, 0]) < 1.0 * receipt.duration


def test_fv2_stage_reversal_is_preserved_in_public_receipt():
    solver = _solver(method="fv2", nx=1, ny=1)
    solver.maximum_dt = 0.04
    solver.set_water_depth(depth=1.0)
    solver.set_source_rates(rain=0.0, infil=0.0)
    solver.set_boundary_type_qx(boundary_type=np.array([[3, 0]], dtype=np.int32))
    solver.set_stage_series(
        axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99]))
    )
    receipt = solver.step_with_receipt(fixed_dt=0.04)
    assert len(receipt.stages) == 2
    assert receipt.stages[0].qx_volume[0, 0] > 0.0
    assert receipt.stages[1].qx_volume[0, 0] < 0.0
    assert receipt.has_stage_reversal()
    assert receipt.absolute_face_volumes[0][0, 0] > abs(receipt.qx_volume[0, 0])
    np.testing.assert_allclose(
        receipt.qx_volume, solver.get_cumulative_face_volumes()["qx"], atol=1.0e-18
    )


def test_receipt_failure_restores_native_fields_and_histories(monkeypatch):
    solver = _solver(method="fv1", execution_mode="sparse")
    before = solver.capture_state()
    original = solver.step

    def failing_step(*, remaining_time=None, fixed_dt=None):
        original(remaining_time=remaining_time, fixed_dt=fixed_dt)
        raise ArithmeticError("receipt rollback probe")

    monkeypatch.setattr(solver, "step", failing_step)
    with pytest.raises(ArithmeticError, match="rollback probe"):
        solver.step_with_receipt(fixed_dt=0.02)
    after = solver.capture_state()
    assert before["time"] == after["time"] == 0.0
    assert before["steps"] == after["steps"] == 0
    for name in before["arrays"]:
        np.testing.assert_array_equal(before["arrays"][name], after["arrays"][name])


def test_receipt_scope_rejects_muscl_euler_before_mutation():
    solver = MUSCLEulerSolver(
        nx=1,
        ny=1,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((1, 1), dtype=bool),
        device="cpu",
    )
    solver.set_water_depth(depth=0.1)
    with pytest.raises(ValueError, match="FV1, FV2 and Hancock only"):
        solver.step_with_receipt(fixed_dt=0.01)
    assert solver.time == 0.0
    assert solver.steps == 0
