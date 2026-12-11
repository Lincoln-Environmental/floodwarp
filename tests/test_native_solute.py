"""Actual native FloodWarp CPU steps feeding the conservative transport API.

These are required native tests: no external solver checkout is used.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from floodwarp.transport import (
    StructuredGrid3D,
    TransientTransportSolver,
    advance_floodwarp_step,
    floodwarp_receipt_interval,
)


@pytest.fixture
def native_classes():
    from floodwarp import FullSWESolver
    from floodwarp.fv2_solver import FV2Solver

    return {"fv1": FullSWESolver, "fv2": FV2Solver}


def _hydraulics(factory, *, nx=1, ny=1, maximum_dt=0.1):
    solver = factory(
        nx=nx,
        ny=ny,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((ny, nx), dtype=bool),
        device="cpu",
        maximum_dt=maximum_dt,
    )
    solver.set_water_depth(depth=0.2)
    return solver


def _transport(hydraulics, concentration=2.0):
    grid = StructuredGrid3D(
        hydraulics.nx,
        hydraulics.ny,
        1,
        x_faces=np.arange(hydraulics.nx + 1, dtype=float),
        y_faces=np.arange(hydraulics.ny + 1, dtype=float),
    )
    solver = TransientTransportSolver(grid, backend="warp", device="cpu")
    solver.reset(concentration, water_volume=hydraulics.get_water_depth()[None, ...])
    return solver


@pytest.mark.parametrize("method", ["fv1", "fv2"])
def test_actual_native_sources_and_availability_limited_drain(native_classes, method):
    hydraulic = _hydraulics(native_classes[method])
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    transport = _transport(hydraulic)
    advance = advance_floodwarp_step(
        hydraulic, transport, fixed_dt=0.1, injection_concentration=2.0
    )
    assert advance.receipt.device_resident
    receipt = advance.receipt.to_host()
    assert receipt.method == method
    assert len(receipt.stages) == (1 if method == "fv1" else 2)
    assert len(receipt.sources) == (1 if method == "fv1" else 2)
    assert not receipt.water_depth_end.flags.writeable
    np.testing.assert_allclose(receipt.injection_depth, 0.0002, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(receipt.extraction_depth, 0.0001, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(transport.snapshot()["concentration"], 2.0, atol=1.0e-12)
    assert abs(advance.transport.budget.mass_error) < 1.0e-14
    external = floodwarp_receipt_interval(
        transport.grid,
        advance.receipt,
        injection_concentration=2.0,
        linked_injection_volume=receipt.injection_depth,
        linked_extraction_volume=receipt.extraction_depth,
    ).to_host()
    np.testing.assert_array_equal(external.extraction_volume, 0.0)
    np.testing.assert_array_equal(external.injection_volume, 0.0)
    np.testing.assert_allclose(
        external.water_volume_end, receipt.water_depth_end[None, ...]
    )

    # The requested sink exceeds available water. The receipt must carry the
    # native accepted amount, and the solute event must drain completely.
    before = hydraulic.get_water_depth()
    hydraulic.set_source_rates(rain=0.0, infil=100.0)
    drained = advance_floodwarp_step(hydraulic, transport, fixed_dt=0.01)
    drained_receipt = drained.receipt.to_host()
    np.testing.assert_array_equal(drained_receipt.extraction_depth, before)
    np.testing.assert_array_equal(drained_receipt.water_depth_end, 0.0)
    np.testing.assert_array_equal(transport.snapshot()["solute_mass"], 0.0)
    assert drained.transport.dry_event_steps == 1
    assert hydraulic.time == transport.current_time


def test_native_fv2_opposing_stages_restore_and_retry(native_classes):
    hydraulic = _hydraulics(native_classes["fv2"], maximum_dt=0.04)
    hydraulic.set_water_depth(depth=1.0)
    types = np.zeros((1, 2), dtype=np.int32)
    types[0, 0] = 3
    hydraulic.set_boundary_type_qx(boundary_type=types)
    hydraulic.set_stage_series(
        axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99]))
    )
    checkpoint = hydraulic.capture_state()
    original = hydraulic.step_with_receipt(fixed_dt=0.04)
    assert original.has_stage_reversal()
    assert np.any(original.absolute_face_volumes[0] > np.abs(original.qx_volume))
    hydraulic.restore_state(state=checkpoint)
    transport = _transport(hydraulic)
    accepted = advance_floodwarp_step(
        hydraulic, transport, fixed_dt=0.04, inflow_concentrations={"xmin": 2.0}
    )
    assert accepted.reversal_retries > 0
    assert hydraulic.steps == 1
    assert accepted.receipt.duration < original.duration
    assert not accepted.receipt.has_stage_reversal()
    np.testing.assert_allclose(transport.snapshot()["concentration"], 2.0, atol=1.0e-10)
    assert abs(accepted.transport.budget.mass_error) < 1.0e-12


def test_actual_native_boundary_reversal_keeps_chronological_receipts(native_classes):
    hydraulic = _hydraulics(native_classes["fv1"], nx=3, maximum_dt=0.02)
    types = np.zeros((1, 4), dtype=np.int32)
    types[:, (0, -1)] = 3
    hydraulic.set_boundary_type_qx(boundary_type=types)
    transport = _transport(hydraulic, concentration=0.0)
    receipts = []
    for west, east in ((0.3, 0.1), (0.1, 0.3)):
        stages = np.zeros((1, 4))
        stages[0, 0], stages[0, -1] = west, east
        hydraulic.set_boundary_stage_qx(stage=stages)
        for _ in range(2):
            advance = advance_floodwarp_step(
                hydraulic,
                transport,
                fixed_dt=0.02,
                inflow_concentrations={"xmin": 1.0, "xmax": 0.5},
            )
            receipts.append(advance.receipt.to_host())
            assert abs(advance.transport.budget.mass_error) < 1.0e-12
    assert receipts[0].qx_volume[0, 0] > 0.0
    assert receipts[-1].qx_volume[0, -1] < 0.0
    for earlier, later in pairwise(receipts):
        assert earlier.end_time == later.start_time
        np.testing.assert_array_equal(earlier.water_depth_end, later.water_depth_start)
    assert np.any(transport.snapshot()["solute_mass"] > 0.0)


def test_native_and_solute_state_restore_after_transport_failure(
    native_classes, monkeypatch
):
    hydraulic = _hydraulics(native_classes["fv1"])
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    transport = _transport(hydraulic)
    native_before = hydraulic.capture_state()
    solute_before = transport.snapshot()
    original = transport.backend.trial_step

    def fail_after_trial(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected native coupling rollback probe")

    monkeypatch.setattr(transport.backend, "trial_step", fail_after_trial)
    with pytest.raises(RuntimeError, match="rollback probe"):
        advance_floodwarp_step(
            hydraulic, transport, fixed_dt=0.1, injection_concentration=2.0
        )
    native_after = hydraulic.capture_state()
    assert hydraulic.time == transport.current_time == 0.0
    assert hydraulic.steps == transport.accepted_steps == 0
    for name in native_before["arrays"]:
        np.testing.assert_array_equal(
            native_after["arrays"][name], native_before["arrays"][name]
        )
    for name, values in solute_before.items():
        np.testing.assert_array_equal(transport.snapshot()[name], values)
