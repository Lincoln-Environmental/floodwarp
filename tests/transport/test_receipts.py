"""Accepted water transfers and on-device receipts."""

import numpy as np
import pytest
import warp as wp
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver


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


def test_recording_preserves_native_state_and_exact_water_receipts():
    method, execution = ('fv1', 'sparse')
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
        balance += np.diff(receipt.qx_volume, axis=1) + np.diff(receipt.qy_volume, axis=0)
        balance -= area * (receipt.injection_depth - receipt.extraction_depth)
        np.testing.assert_allclose(balance, 0.0, rtol=0.0, atol=5.0e-16)
        np.testing.assert_allclose(receipt.injection_depth, 0.002 * receipt.duration, atol=1.0e-18)
        np.testing.assert_allclose(receipt.extraction_depth, 0.001 * receipt.duration, atol=1.0e-18)
        assert not receipt.water_depth_end.flags.writeable
        assert not receipt.stages[0].qx_volume.flags.writeable


def test_recorded_infiltration_is_the_actual_availability_limited_amount():
    method = 'fv1'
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
    solver.set_stage_series(axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99])))
    receipt = solver.step_with_receipt(fixed_dt=0.04)
    assert len(receipt.stages) == 2
    assert receipt.stages[0].qx_volume[0, 0] > 0.0
    assert receipt.stages[1].qx_volume[0, 0] < 0.0
    assert receipt.has_stage_reversal()
    assert receipt.absolute_face_volumes[0][0, 0] > abs(receipt.qx_volume[0, 0])
    np.testing.assert_allclose(receipt.qx_volume, solver.get_cumulative_face_volumes()["qx"], atol=1.0e-18)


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


def _device_solver(kind):
    mask = np.ones((3, 32), dtype=bool)
    mask[-1, -1] = False
    solver = kind(
        nx=32,
        ny=3,
        dx=2.0,
        dy=3.0,
        bed_elevation=0.0,
        manning_n=0.02,
        active_mask=mask,
        device="cpu",
        maximum_dt=0.02,
    )
    solver.set_water_depth(depth=0.2)
    solver.set_momentum(hu=0.01, hv=-0.005)
    solver.set_source_rates(rain=0.002, infil=0.001)
    return solver


def _same_receipt(actual, expected):
    for name in ("method", "start_time", "end_time", "step_index", "native_rejected_trials"):
        assert getattr(actual, name) == getattr(expected, name)
    for name in (
        "water_depth_start",
        "water_depth_end",
        "qx_volume",
        "qy_volume",
        "injection_depth",
        "extraction_depth",
    ):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    for actual_stage, expected_stage in zip(actual.stages, expected.stages, strict=True):
        assert actual_stage.evaluation_time == expected_stage.evaluation_time
        assert actual_stage.quadrature_weight == expected_stage.quadrature_weight
        for name in ("water_depth_start", "water_depth_end", "qx_volume", "qy_volume"):
            np.testing.assert_array_equal(getattr(actual_stage, name), getattr(expected_stage, name))


def test_device_receipt_matches_host_and_has_no_field_readback(monkeypatch):
    kind = FV2Solver
    native, reference = _device_solver(kind), _device_solver(kind)
    expected = reference.step_with_receipt(fixed_dt=0.02)
    original = wp.array.numpy
    reads = []

    def guarded_read(array, *args, **kwargs):
        reads.append(array.size)
        if array is not native.ctrl and array.size > 1:
            raise AssertionError("Native device receipt downloaded a hydraulic field")
        return original(array, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(wp.array, "numpy", guarded_read)
        receipt = native.step_with_device_receipt(fixed_dt=0.02)
        assert not receipt.has_stage_reversal()
    _same_receipt(receipt.to_host(), expected)
    assert max(reads) == native.ctrl.size
    first = receipt.to_host()
    native.step_with_device_receipt(fixed_dt=0.02)
    _same_receipt(receipt.to_host(), first)
