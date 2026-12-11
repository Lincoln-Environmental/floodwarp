"""Native accepted water stays on Warp; host exports preserve receipt semantics."""

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, HancockSolver


def _solver(kind):
    mask = np.ones((3, 32), dtype=bool)
    mask[-1, -1] = False
    solver = kind(nx=32, ny=3, dx=2.0, dy=3.0, bed_elevation=0.0, manning_n=0.02,
        active_mask=mask, device="cpu", maximum_dt=0.02)
    solver.set_water_depth(depth=0.2)
    solver.set_momentum(hu=0.01, hv=-0.005)
    solver.set_source_rates(rain=0.002, infil=0.001)
    return solver


def _same_receipt(actual, expected):
    for name in ("method", "start_time", "end_time", "step_index", "native_rejected_trials"):
        assert getattr(actual, name) == getattr(expected, name)
    for name in ("water_depth_start", "water_depth_end", "qx_volume", "qy_volume",
            "injection_depth", "extraction_depth"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    for actual_stage, expected_stage in zip(actual.stages, expected.stages, strict=True):
        assert actual_stage.evaluation_time == expected_stage.evaluation_time
        assert actual_stage.quadrature_weight == expected_stage.quadrature_weight
        for name in ("water_depth_start", "water_depth_end", "qx_volume", "qy_volume"):
            np.testing.assert_array_equal(getattr(actual_stage, name), getattr(expected_stage, name))


@pytest.mark.parametrize("kind", [FullSWESolver, FV2Solver, HancockSolver])
def test_device_receipt_matches_host_and_has_no_field_readback(kind, monkeypatch):
    native, reference = _solver(kind), _solver(kind)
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


def test_device_checkpoint_reuses_internal_slots_and_restores_failure(monkeypatch):
    from floodwarp import transport_device

    native = _solver(HancockSolver)
    entry = native.capture_state()
    first = native.capture_device_state(slot="transaction")
    pointers = {name: value.ptr for name, value in first["arrays"].items()}
    second = native.capture_device_state(slot="transaction")
    assert pointers == {name: value.ptr for name, value in second["arrays"].items()}
    original = transport_device.accepted_device_step

    def failed_receipt(*args, **kwargs):
        original(*args, **kwargs)
        native.set_source_rates(rain=0.03, infil=0.04)
        raise RuntimeError("injected receipt failure")

    monkeypatch.setattr(transport_device, "accepted_device_step", failed_receipt)
    with pytest.raises(RuntimeError, match="injected receipt failure"):
        native.step_with_device_receipt(fixed_dt=0.02, checkpoint=second)
    after = native.capture_state()
    assert native.time == 0.0 and native.steps == 0
    for name, value in entry["arrays"].items():
        np.testing.assert_array_equal(after["arrays"][name], value)
    np.testing.assert_array_equal(after["control"], entry["control"])
    monkeypatch.setattr(transport_device, "accepted_device_step", original)
    accepted = native.step_with_device_receipt(fixed_dt=0.02).to_host()
    native.restore_device_state(state=second)
    replay = native.step_with_device_receipt(fixed_dt=0.02).to_host()
    _same_receipt(accepted, replay)
