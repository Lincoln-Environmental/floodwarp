"""Resident sediment forcing, finite stocks and complete device rollback."""

import numpy as np
import pytest
import warp as wp

from floodwarp.sediment import (
    SedimentTransportSolver, advance_floodwarp_sediment_step, manning_bed_shear,
)
from floodwarp.transport import FlowInterval, StructuredGrid3D
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval


def _sediment():
    grid = StructuredGrid3D(96, 2, 1, x_faces=np.arange(97) * 2.0,
        y_faces=np.arange(3) * 3.0)
    solver = SedimentTransportSolver(
        grid, settling_velocity=0.003, erosion_coefficient=0.02,
        critical_shear_stress=0.1, backend="warp", device="cpu",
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


def test_manning_and_erosion_are_device_fields_with_compact_validation(monkeypatch):
    solver = _sediment()
    cells = solver.grid.size
    first = np.column_stack((np.linspace(0.01, 0.5, cells),
        np.linspace(-0.2, 0.4, cells), np.linspace(0.15, -0.2, cells)))
    last = first.copy()
    last[:, 0] *= 1.1
    last[:, 1:] *= 0.85
    first[::17, 0] = 0.0
    last[::19, 0] = 0.0
    roughness = np.linspace(0.01, 0.05, cells)
    expected = 0.5 * (
        manning_bed_shear(first[:, 0], first[:, 1], first[:, 2], roughness)
        + manning_bed_shear(last[:, 0], last[:, 1], last[:, 2], roughness)
    )
    q_first = wp.array(first, dtype=wp.vec3d, device="cpu")
    q_last = wp.array(last, dtype=wp.vec3d, device="cpu")
    device_roughness = wp.array(roughness, dtype=wp.float64, device="cpu")
    with monkeypatch.context() as guarded:
        reads = _forbid_field_reads(guarded)
        shear = solver.backend.endpoint_manning_shear(
            q_first, q_last, device_roughness,
            water_density=1000.0, gravity=9.81, dry_depth=0.0,
        )
        solver._set_shear(shear)
        assert reads == [1, 1]
    np.testing.assert_allclose(solver.backend.bed_shear.numpy(), expected, rtol=3.0e-14)
    rate = 0.02 * np.maximum(expected / 0.1 - 1.0, 0.0) * 6.0
    np.testing.assert_allclose(solver.backend.potential_erosion_rate.numpy(), rate, rtol=3.0e-14)

    before_shear = solver.backend.bed_shear.numpy().copy()
    before_rate = solver.backend.potential_erosion_rate.numpy().copy()
    bad = expected.copy()
    bad[53] = np.nan
    bad_shear = wp.array(bad, dtype=wp.float64, device="cpu")
    with monkeypatch.context() as guarded:
        _forbid_field_reads(guarded)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            solver._set_shear(bad_shear)
    np.testing.assert_array_equal(solver.backend.bed_shear.numpy(), before_shear)
    np.testing.assert_array_equal(solver.backend.potential_erosion_rate.numpy(), before_rate)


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

    hydraulic = FullSWESolver(nx=64, ny=2, dx=2.0, dy=3.0, bed_elevation=0.0,
        manning_n=0.025, active_mask=np.ones((2, 64), dtype=bool), device="cpu",
        maximum_dt=0.02)
    hydraulic.set_water_depth(depth=0.2)
    hydraulic.set_momentum(hu=0.02, hv=0.01)
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    grid = StructuredGrid3D(64, 2, 1, x_faces=np.arange(65) * 2.0,
        y_faces=np.arange(3) * 3.0)
    solver = SedimentTransportSolver(grid, settling_velocity=0.003,
        erosion_coefficient=0.002, critical_shear_stress=0.01,
        backend="warp", device="cpu")
    solver.reset(2.0, water_volume=hydraulic.get_water_depth()[None, ...] * 6.0,
        bed_inventory=0.0001)
    return hydraulic, solver


def test_native_resident_sediment_matches_host_without_field_readbacks(monkeypatch):
    reference_flow, reference = _native_sediment_pair()
    resident_flow, resident = _native_sediment_pair()
    for _ in range(2):
        expected = advance_floodwarp_sediment_step(reference_flow, reference,
            fixed_dt=0.01, infiltration_transmission=0.25, manning_n=0.025, device_resident=False)
        with monkeypatch.context() as guarded:
            reads = _forbid_field_reads(guarded)
            observed = advance_floodwarp_sediment_step(resident_flow, resident,
                fixed_dt=0.01, infiltration_transmission=0.25, manning_n=0.025)
        assert reads and max(reads) <= 32
        assert observed.receipt.device_resident
        np.testing.assert_allclose(observed.bed_shear_stress.numpy(),
            expected.bed_shear_stress, rtol=3.0e-14, atol=3.0e-15)
        expected_state, observed_state = reference.snapshot(), resident.snapshot()
        for name in expected_state:
            np.testing.assert_allclose(observed_state[name], expected_state[name],
                rtol=3.0e-12, atol=2.0e-12)
        assert np.min(observed_state["bed_mass"]) >= 0.0
        assert abs(observed.transport.budget.mass_error) < 1.0e-9


def test_resident_scalar_mixing_remains_horizontal_and_explicit_vertical_tensor_rejects(monkeypatch):
    reference, resident = _sediment(), _sediment()
    initial = np.linspace(1.0, 2.0, resident.grid.size).reshape(resident.grid.shape)
    for solver in (reference, resident):
        solver.reset(initial, water_volume=1.2, bed_inventory=0.1)
    packet = FlowInterval(0.0, 0.125, 1.2, 1.2, 0.0, 0.0, 0.0, dispersion=0.02)
    device_packet = DeviceFlowInterval.from_host(packet, resident.grid, "cpu")
    reference.advance(packet)
    with monkeypatch.context() as guarded:
        _forbid_field_reads(guarded)
        resident.advance(device_packet)
    for name, values in reference.snapshot().items():
        np.testing.assert_allclose(resident.snapshot()[name], values, rtol=3.0e-12, atol=2.0e-12)
    vertical = FlowInterval(0.125, 0.25, 1.2, 1.2, 0.0, 0.0, 0.0, dispersion=np.eye(3) * 0.02)
    invalid = DeviceFlowInterval.from_host(vertical, resident.grid, "cpu")
    with monkeypatch.context() as guarded:
        _forbid_field_reads(guarded)
        with pytest.raises(ValueError, match="horizontal"):
            resident.advance(invalid)
    assert resident.current_time == 0.125
