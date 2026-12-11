"""The default multi-consumer transaction never exports numerical fields."""

import numpy as np
import pytest
import warp as wp

from floodwarp.solver_factory import create_overland_solver
from floodwarp.transport import floodwarp_receipt_interval


def _make(method="fv2", *, resident=None):
    nx, ny = 20, 2
    water = create_overland_solver(
        nx=nx, ny=ny, dx=1.25, dy=0.75, bed_elevation=0.0, manning_n=0.02,
        active_mask=np.ones((ny, nx), dtype=bool), solver_method=method,
        explicit_maximum_dt=0.02, device="cpu",
    )
    water.set_water_depth(depth=np.tile(np.linspace(0.3, 0.2, nx), (ny, 1)))
    water.set_momentum(hu=0.01, hv=0.0)
    water.set_source_rates(rain=0.002, infil=0.001)
    initial = np.tile(np.linspace(0.2, 1.0, nx), (ny, 1))[None, ...]
    solute = water.create_solute_transport(initial, backend="warp", device="cpu")
    y, x = np.meshgrid(solute.grid.y_centres, solute.grid.x_centres, indexing="ij")
    positions = np.column_stack((x.ravel(), y.ravel()))
    particles = water.create_particle_tracker(positions, sink_policy="pass", backend="warp", device="cpu")
    walk = water.create_random_walk(positions, 0.01, seed=713, particles_per_source=2,
        maximum_time_step=0.01, backend="warp", device="cpu")
    sediment = water.create_sediment_transport(initial * 0.1, bed_inventory=0.3,
        settling_velocity=0.01, erosion_coefficient=0.002, critical_shear_stress=0.01,
        backend="warp", device="cpu")
    return water.create_transport_transaction(solute=solute, particles=particles,
        random_walk=walk, sediment=sediment, device_resident=resident)


def _advance(transaction, *, resident_fields=False):
    tensor = np.zeros((transaction.solute.grid.size, 3, 3))
    tensor[:, 0, 0] = 0.002
    tensor[:, 1, 1] = 0.001
    tensor[:, 0, 1] = tensor[:, 1, 0] = 0.0002
    tensor = tensor.reshape(transaction.solute.grid.shape + (3, 3))
    roughness = 0.02
    if resident_fields:
        roughness = transaction.hydraulics.transport_state_device()["manning"]
    return transaction.advance(fixed_dt=0.02,
        solute_options={"dispersion": tensor, "injection_concentration": 0.8},
        random_walk_options={"dispersion": tensor, "injection_concentration": 0.7},
        sediment_options={"dispersion": tensor, "injection_concentration": 0.3,
            "infiltration_transmission": 0.25, "manning_n": roughness})


@pytest.mark.parametrize("method", ["fv1", "fv2", "fv1_hancock"])
def test_all_consumers_advance_and_restore_with_only_compact_readbacks(method, monkeypatch):
    transaction = _make(method)
    reference = _make(method, resident=False)
    assert transaction.device_resident and not reference.device_resident
    original_numpy = wp.array.numpy
    reads = []

    def compact_only(array, *args, **kwargs):
        reads.append(array.size)
        assert array.size <= 20, f"Full numerical field readback: {array.shape} {array.dtype}"
        return original_numpy(array, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(wp.array, "numpy", compact_only)
        saved = transaction.checkpoint()
        report = _advance(transaction, resident_fields=True)
        transaction.restore(saved)
        replay = _advance(transaction, resident_fields=True)
    expected = _advance(reference)
    assert reads and max(reads) <= 20
    assert report.receipt.device_resident and replay.receipt.device_resident
    assert not getattr(expected.receipt, "device_resident", False)
    np.testing.assert_array_equal(report.receipt.q_start.numpy(), replay.receipt.q_start.numpy())
    np.testing.assert_array_equal(report.receipt.q_end.numpy(), replay.receipt.q_end.numpy())
    np.testing.assert_array_equal(replay.receipt.to_host().qx_volume, expected.receipt.qx_volume)
    for name in ("solute", "sediment"):
        actual_state = getattr(transaction, name).snapshot()
        expected_state = getattr(reference, name).snapshot()
        for field in actual_state:
            np.testing.assert_allclose(actual_state[field], expected_state[field], rtol=1e-12, atol=1e-12)
    actual = transaction.particles.snapshot()
    desired = reference.particles.snapshot()
    np.testing.assert_allclose(actual.positions, desired.positions, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(actual.status, desired.status)
    actual = transaction.random_walk.snapshot()
    desired = reference.random_walk.snapshot()
    np.testing.assert_array_equal(actual.particle_ids, desired.particle_ids)
    np.testing.assert_allclose(actual.positions, desired.positions, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.masses, desired.masses, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(replay.bed_shear_stress.numpy(), expected.bed_shear_stress, rtol=1e-12, atol=1e-12)


def test_device_adapter_matches_host_and_rejects_resident_vertical_tensor():
    transaction = _make()
    receipt = transaction.hydraulics.step_with_device_receipt(fixed_dt=0.02)
    grid = transaction.solute.grid
    device_packet = floodwarp_receipt_interval(grid, receipt, dispersion=0.002,
        injection_concentration=0.7, mass_loading_rate=0.0001)
    reference = floodwarp_receipt_interval(grid, receipt.to_host(), dispersion=0.002,
        injection_concentration=0.7, mass_loading_rate=0.0001)
    prepared = device_packet.to_host().prepare(grid)
    expected = reference.prepare(grid)
    for name in ("water_start", "water_end", "injection_volume", "extraction_volume",
            "injection_concentration", "mass_loading", "dispersion", "qx_volume", "qy_volume", "qz_volume"):
        np.testing.assert_array_equal(getattr(prepared, name), getattr(expected, name))
    tensor = wp.array(np.eye(3), dtype=wp.float64, device="cpu")
    with pytest.raises(ValueError, match="horizontal"):
        floodwarp_receipt_interval(grid, receipt, dispersion=tensor)
