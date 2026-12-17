"""Atomic transport and replay across all registered consumers."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest
import warp as wp
from floodwarp.solver_factory import create_overland_solver


def _hydraulics(method):
    options = {} if method == "default" else {"solver_method": method}
    solver = create_overland_solver(
        nx=3,
        ny=1,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.02,
        active_mask=np.ones((1, 3), dtype=bool),
        explicit_maximum_dt=0.1,
        device="cpu",
        **options,
    )
    solver.set_water_depth(depth=[[0.3, 0.2, 0.1]])
    solver.set_momentum(hu=0.015, hv=0.0)
    solver.set_source_rates(rain=0.002, infil=0.001)
    return solver


def _transaction(hydraulics):
    solute = hydraulics.create_solute_transport(2.0, backend="warp", device="cpu")
    particles = hydraulics.create_particle_tracker(
        [[0.5, 0.5], [1.5, 0.5]], sink_policy="pass", backend="warp", device="cpu"
    )
    walk = hydraulics.create_random_walk(
        [[0.5, 0.5], [1.5, 0.5]],
        [0.3, 0.2],
        seed=918,
        particles_per_source=2,
        maximum_time_step=0.01,
        backend="warp",
        device="cpu",
    )
    sediment = hydraulics.create_sediment_transport(
        0.4,
        bed_inventory=0.3,
        settling_velocity=0.01,
        erosion_coefficient=0.002,
        critical_shear_stress=1.0,
        backend="warp",
        device="cpu",
    )
    return hydraulics.create_transport_transaction(
        solute=solute, particles=particles, random_walk=walk, sediment=sediment
    )


def _advance(transaction):
    return transaction.advance(
        fixed_dt=0.02,
        solute_options={"injection_concentration": 2.0, "dispersion": 0.002},
        random_walk_options={"injection_concentration": 0.7, "dispersion": 0.002},
        sediment_options={
            "bed_shear_stress": 2.0,
            "injection_concentration": 0.3,
            "dispersion": 0.001,
            "infiltration_transmission": 0.25,
        },
    )


def _assert_exact(first, second):
    """Check full public checkpoints, including device arrays and dataclass reports."""
    if first is second:
        return
    if isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif hasattr(first, "numpy"):
        np.testing.assert_array_equal(first.numpy(), second.numpy())
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for name in first:
            _assert_exact(first[name], second[name])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second):
            _assert_exact(left, right)
    elif is_dataclass(first):
        assert type(first) is type(second)
        for item in fields(first):
            _assert_exact(getattr(first, item.name), getattr(second, item.name))
    else:
        assert first == second


def test_all_four_consumers_advance_one_native_step():
    method = 'default'
    hydraulics = _hydraulics(method)
    reference = _hydraulics(method)
    transaction = _transaction(hydraulics)
    reference.step(fixed_dt=0.02)
    report = _advance(transaction)
    _assert_exact(hydraulics.capture_state(), reference.capture_state())
    assert hydraulics.steps == 1
    assert report.receipt.method == ('fv1_hancock')
    assert transaction.receipts == (report.receipt,)
    assert report.reversal_retries == 0
    assert transaction.last_report is report
    assert transaction.current_time == hydraulics.time == report.receipt.end_time
    for consumer in (transaction.solute, transaction.random_walk, transaction.sediment):
        assert consumer.backend_name == "warp"
        assert consumer.device == "cpu"
        assert consumer.current_time == hydraulics.time
        assert abs(consumer.last_budget.mass_error) < 1.0e-12
    assert transaction.particles.backend == "warp"
    assert transaction.particles.time == hydraulics.time
    assert report.solute.step_times[-1] == report.particles.end_time == report.random_walk.end_time
    assert report.sediment.step_times[-1] == report.receipt.end_time
    np.testing.assert_allclose(transaction.solute.snapshot()["concentration"], 2.0, atol=1e-12)
    assert transaction.random_walk.snapshot().particle_ids.size > 2
    assert report.sediment.cumulative_deposition > 0.0
    assert report.sediment.cumulative_erosion > 0.0


def test_last_consumer_failure_restores_water_forcing_all_inventories_and_replays(monkeypatch):
    method = 'fv1'
    hydraulics = _hydraulics(method)
    transaction = _transaction(hydraulics)
    _advance(transaction)
    saved = transaction.checkpoint()
    original = transaction.sediment.advance
    seen = []

    def fail_after_sediment(interval, **options):
        report = original(interval, **options)
        seen.append(report)
        assert transaction.random_walk._next_id > saved["consumers"][2]["next_id"]
        hydraulics.set_source_rates(rain=0.4, infil=0.3)
        raise RuntimeError("last shared sediment consumer failed")

    monkeypatch.setattr(transaction.sediment, "advance", fail_after_sediment)
    with pytest.raises(RuntimeError, match="last shared sediment"):
        _advance(transaction)
    assert len(seen) == 1
    _assert_exact(saved, transaction.checkpoint())
    monkeypatch.setattr(transaction.sediment, "advance", original)
    accepted = _advance(transaction)
    expected = transaction.checkpoint()
    transaction.restore(saved)
    replayed = _advance(transaction)
    _assert_exact(expected, transaction.checkpoint())
    _assert_exact(accepted, replayed)


def _make(method="fv2", *, resident=None):
    nx, ny = 20, 2
    water = create_overland_solver(
        nx=nx,
        ny=ny,
        dx=1.25,
        dy=0.75,
        bed_elevation=0.0,
        manning_n=0.02,
        active_mask=np.ones((ny, nx), dtype=bool),
        solver_method=method,
        explicit_maximum_dt=0.02,
        device="cpu",
    )
    water.set_water_depth(depth=np.tile(np.linspace(0.3, 0.2, nx), (ny, 1)))
    water.set_momentum(hu=0.01, hv=0.0)
    water.set_source_rates(rain=0.002, infil=0.001)
    initial = np.tile(np.linspace(0.2, 1.0, nx), (ny, 1))[None, ...]
    solute = water.create_solute_transport(initial, backend="warp", device="cpu")
    y, x = np.meshgrid(solute.grid.y_centres, solute.grid.x_centres, indexing="ij")
    positions = np.column_stack((x.ravel(), y.ravel()))
    particles = water.create_particle_tracker(positions, sink_policy="pass", backend="warp", device="cpu")
    walk = water.create_random_walk(
        positions,
        0.01,
        seed=713,
        particles_per_source=2,
        maximum_time_step=0.01,
        backend="warp",
        device="cpu",
    )
    sediment = water.create_sediment_transport(
        initial * 0.1,
        bed_inventory=0.3,
        settling_velocity=0.01,
        erosion_coefficient=0.002,
        critical_shear_stress=0.01,
        backend="warp",
        device="cpu",
    )
    return water.create_transport_transaction(
        solute=solute, particles=particles, random_walk=walk, sediment=sediment, device_resident=resident
    )


def _advance_resident(transaction, *, resident_fields=False):
    tensor = np.zeros((transaction.solute.grid.size, 3, 3))
    tensor[:, 0, 0] = 0.002
    tensor[:, 1, 1] = 0.001
    tensor[:, 0, 1] = tensor[:, 1, 0] = 0.0002
    tensor = tensor.reshape(transaction.solute.grid.shape + (3, 3))
    roughness = 0.02
    if resident_fields:
        roughness = transaction.hydraulics.transport_state_device()["manning"]
    return transaction.advance(
        fixed_dt=0.02,
        solute_options={"dispersion": tensor, "injection_concentration": 0.8},
        random_walk_options={"dispersion": tensor, "injection_concentration": 0.7},
        sediment_options={
            "dispersion": tensor,
            "injection_concentration": 0.3,
            "infiltration_transmission": 0.25,
            "manning_n": roughness,
        },
    )


def test_all_consumers_advance_and_restore_with_only_compact_readbacks(monkeypatch):
    method = 'fv1_hancock'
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
        report = _advance_resident(transaction, resident_fields=True)
        transaction.restore(saved)
        replay = _advance_resident(transaction, resident_fields=True)
    expected = _advance_resident(reference)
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
    np.testing.assert_allclose(
        replay.bed_shear_stress.numpy(), expected.bed_shear_stress, rtol=1e-12, atol=1e-12
    )
