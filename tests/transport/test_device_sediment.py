"""Resident sediment forcing, finite stocks and complete device rollback."""

import numpy as np
import pytest
import warp as wp
from floodwarp.sediment import SedimentTransportSolver, advance_floodwarp_sediment_step
from floodwarp.transport import FlowInterval, StructuredGrid3D


def _sediment():
    grid = StructuredGrid3D(96, 2, 1, x_faces=np.arange(97) * 2.0, y_faces=np.arange(3) * 3.0)
    solver = SedimentTransportSolver(
        grid,
        settling_velocity=0.003,
        erosion_coefficient=0.02,
        critical_shear_stress=0.1,
        backend="warp",
        device="cpu",
    )
    solver.reset(2.0, water_volume=1.2, bed_inventory=0.1)
    return solver


def _forbid_field_reads(monkeypatch):
    original = wp.array.numpy
    reads = []

    def compact_only(array):
        if array.size > 32:
            raise AssertionError("Sediment hot path downloaded a full field.")
        reads.append(array.size)
        return original(array)

    monkeypatch.setattr(wp.array, "numpy", compact_only)
    return reads


def test_device_shear_checkpoint_and_late_exchange_failure_replay(monkeypatch):
    solver = _sediment()
    shear = wp.full(solver.grid.size, 0.3, dtype=wp.float64, device="cpu")
    interval = FlowInterval(0.0, 0.125, 1.2, 1.2, 0.0, 0.0, 0.0)
    entry = solver.checkpoint()
    before = solver.snapshot()
    original = solver.backend.trial_step

    def fail_after_exchange(*arguments, **options):
        original(*arguments, **options)
        raise RuntimeError("injected late resident sediment exchange failure")

    with monkeypatch.context() as guarded:
        reads = _forbid_field_reads(guarded)
        guarded.setattr(solver.backend, "trial_step", fail_after_exchange)
        with pytest.raises(RuntimeError, match="injected late"):
            solver.advance(interval, bed_shear_stress=shear)
        assert reads and max(reads) <= 32
    assert solver.current_time == 0.0
    for name, expected in before.items():
        np.testing.assert_array_equal(solver.snapshot()[name], expected)
    np.testing.assert_array_equal(solver.backend.bed_shear.numpy(), 0.0)
    np.testing.assert_array_equal(solver.backend.potential_erosion_rate.numpy(), 0.0)
    with monkeypatch.context() as guarded:
        _forbid_field_reads(guarded)
        report = solver.advance(interval, bed_shear_stress=shear)
    first = solver.snapshot()
    solver.restore(entry)
    solver.advance(interval, bed_shear_stress=shear)
    for name, expected in first.items():
        np.testing.assert_array_equal(solver.snapshot()[name], expected)
    assert report.cumulative_erosion > 0.0
    assert report.cumulative_deposition > 0.0
    assert abs(report.budget.mass_error) < 1.0e-10


def _native_sediment_pair():
    from floodwarp import FullSWESolver

    hydraulic = FullSWESolver(
        nx=64,
        ny=2,
        dx=2.0,
        dy=3.0,
        bed_elevation=0.0,
        manning_n=0.025,
        active_mask=np.ones((2, 64), dtype=bool),
        device="cpu",
        maximum_dt=0.02,
    )
    hydraulic.set_water_depth(depth=0.2)
    hydraulic.set_momentum(hu=0.02, hv=0.01)
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    grid = StructuredGrid3D(64, 2, 1, x_faces=np.arange(65) * 2.0, y_faces=np.arange(3) * 3.0)
    solver = SedimentTransportSolver(
        grid,
        settling_velocity=0.003,
        erosion_coefficient=0.002,
        critical_shear_stress=0.01,
        backend="warp",
        device="cpu",
    )
    solver.reset(2.0, water_volume=hydraulic.get_water_depth()[None, ...] * 6.0, bed_inventory=0.0001)
    return hydraulic, solver


def test_native_resident_sediment_matches_host_without_field_readbacks(monkeypatch):
    reference_flow, reference = _native_sediment_pair()
    resident_flow, resident = _native_sediment_pair()
    for _ in range(2):
        expected = advance_floodwarp_sediment_step(
            reference_flow,
            reference,
            fixed_dt=0.01,
            infiltration_transmission=0.25,
            manning_n=0.025,
            device_resident=False,
        )
        with monkeypatch.context() as guarded:
            reads = _forbid_field_reads(guarded)
            observed = advance_floodwarp_sediment_step(
                resident_flow, resident, fixed_dt=0.01, infiltration_transmission=0.25, manning_n=0.025
            )
        assert reads and max(reads) <= 32
        assert observed.receipt.device_resident
        np.testing.assert_allclose(
            observed.bed_shear_stress.numpy(), expected.bed_shear_stress, rtol=3.0e-14, atol=3.0e-15
        )
        expected_state, observed_state = reference.snapshot(), resident.snapshot()
        for name in expected_state:
            np.testing.assert_allclose(observed_state[name], expected_state[name], rtol=3.0e-12, atol=2.0e-12)
        assert np.min(observed_state["bed_mass"]) >= 0.0
        assert abs(observed.transport.budget.mass_error) < 1.0e-9
