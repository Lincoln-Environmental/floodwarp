"""Warp CPU resident marker/RWPT replay, tensor and transaction regression tests."""

from dataclasses import fields, replace

import numpy as np
import pytest
import warp as wp

from floodwarp._transport_core.mesh.structured3d import StructuredGrid3D
from floodwarp._transport_core.mesh.terrain import TerrainGrid3D
from floodwarp._transport_core.particles.tracking import ParticleTracker
from floodwarp._transport_core.random_walk.solver import RandomWalkTransportSolver
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval
from floodwarp._transport_core.transport.flow import FlowInterval


def _grid(terrain=False, nx=3):
    options = dict(x_faces=np.arange(nx + 1.0), y_faces=[0.0, 1.0], z_faces=[0.0, 1.0])
    if terrain:
        return TerrainGrid3D(nx, 1, 1, **options,
            surface_elevation=(0.2 * (np.arange(nx) + 0.5))[None, :],
            side_height=np.broadcast_to([-0.1, 0.1, 0.0, 0.0], (1, nx, 4)))
    return StructuredGrid3D(nx, 1, 1, **options)


def _packet(grid, start=0.0, sources=True, dispersion=None):
    duration = 0.1
    injection = 0.001 if sources else 0.0
    first = 1.0 + start * 0.01 if sources else 1.0
    return FlowInterval(start, start + duration, first, first + injection,
        np.full((1, 1, grid.nx + 1), 0.01), 0.0, 0.0,
        injection_volume=injection, injection_concentration=2.0,
        dispersion=np.diag([0.01, 0.01, 0.0]) if dispersion is None else dispersion,
        inflow_concentrations={"xmin": 1.0 if sources else 0.0},
        mass_loading=0.003 if sources else 0.0)


def _walk(grid, **options):
    solver = RandomWalkTransportSolver(grid, backend="warp", device="cpu",
        maximum_time_step=0.026, particles_per_source=5, seed=72, **options)
    point = np.array([[0.5, 0.5, 0.5]])
    if isinstance(grid, TerrainGrid3D):
        point = grid.logical_to_physical(point)
    solver.reset(point, [0.8], water_volume=1.0)
    return solver


def _assert_snapshots(first, second):
    for field in fields(first):
        a, b = getattr(first, field.name), getattr(second, field.name)
        if np.asarray(a).dtype.kind in "biu":
            np.testing.assert_array_equal(a, b, err_msg=field.name)
        else:
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-14, err_msg=field.name)


@pytest.mark.parametrize("terrain", [False, True])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_resident_markers_match_host_windows_and_backward_paths(terrain, direction):
    grid = _grid(terrain)
    packet = _packet(grid, sources=False)
    solvers = []
    for resident in (False, True):
        solver = ParticleTracker(grid, backend="warp", device="cpu", direction=direction)
        position = np.array([[0.5, 0.5, 0.5]])
        if terrain:
            position = grid.logical_to_physical(position)
        solver.reset(position, 0.0 if direction == "forward" else 0.1)
        interval = DeviceFlowInterval.from_host(packet, solver.grid, "cpu") if resident else packet
        solver.advance(interval, stop_time=0.05)
        solver.advance(interval)
        solvers.append(solver)
    _assert_snapshots(solvers[0].snapshot(), solvers[1].snapshot())


@pytest.mark.parametrize("terrain", [False, True])
def test_resident_walk_preserves_source_order_rng_and_cached_storage(terrain):
    grid = _grid(terrain)
    solvers = [_walk(grid), _walk(grid)]
    solvers[1]._backend._ensure_capacity(128)
    accepted_pointer = solvers[1]._backend._accepted["masses"].ptr
    workspace_pointer = None
    for start in (0.0, 0.1):
        packet = _packet(grid, start)
        solvers[0].advance(packet)
        device_packet = DeviceFlowInterval.from_host(packet, solvers[1].grid, "cpu")
        solvers[1].advance(device_packet)
        _assert_snapshots(solvers[0].snapshot(), solvers[1].snapshot())
        assert solvers[0].last_report.accepted_steps == solvers[1].last_report.accepted_steps
        assert abs(solvers[1].last_budget.mass_error) < 1.0e-14
        assert solvers[1]._backend._accepted["masses"].ptr == accepted_pointer
        pointer = solvers[1]._resident_flow_workspace.face_flow.ptr
        if workspace_pointer is not None:
            assert pointer == workspace_pointer
        workspace_pointer = pointer
    first = solvers[1].checkpoint(slot="test_reuse")
    second = solvers[1].checkpoint(slot="test_reuse")
    assert first["backend"]["state"]["masses"].ptr == second["backend"]["state"]["masses"].ptr
    assert first["water"].ptr == second["water"].ptr
    independent = solvers[1].checkpoint()
    assert independent["backend"]["state"]["masses"].ptr != first["backend"]["state"]["masses"].ptr
    assert independent["water"].ptr != first["water"].ptr


def test_dynamic_resident_tensor_factors_and_replay_on_terrain():
    grid = _grid(True)
    solver = _walk(grid)
    physical = np.array([[0.04, 0.008, -0.003], [0.008, 0.03, 0.002], [-0.003, 0.002, 0.02]])
    tensors = np.broadcast_to(physical, (grid.size, 3, 3)).copy()
    packet = DeviceFlowInterval.from_host(_packet(grid, sources=False), solver.grid, "cpu")
    packet = replace(packet, dispersion=wp.array(tensors, dtype=wp.float64, device="cpu"),
        dispersion_configuration=None, dispersion_token=None)
    saved = solver.checkpoint()
    solver.advance(packet)
    first = solver.snapshot()
    factor = solver._resident_context.factor.numpy()
    inverse = solver._resident_context.inverse.numpy()
    shear = np.eye(3)
    shear[2, 0] = -0.2
    logical = shear @ physical @ shear.T
    np.testing.assert_allclose(factor @ np.swapaxes(factor, 1, 2),
        np.broadcast_to(logical, tensors.shape), rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(inverse,
        np.broadcast_to(np.linalg.inv(logical), tensors.shape), rtol=0.0, atol=2.0e-12)
    solver.restore(saved)
    solver.advance(packet)
    _assert_snapshots(first, solver.snapshot())


def test_dynamic_resident_tensor_rejects_changing_nullspace_without_mutation():
    grid = _grid()
    solver = _walk(grid)
    tensors = np.broadcast_to(np.diag([0.02, 0.0, 0.0]), (grid.size, 3, 3)).copy()
    tensors[1] = np.diag([0.0, 0.02, 0.0])
    packet = DeviceFlowInterval.from_host(_packet(grid, sources=False), solver.grid, "cpu")
    packet = replace(packet, dispersion=wp.array(tensors, dtype=wp.float64, device="cpu"),
        dispersion_configuration=None, dispersion_token=None)
    initial = solver.snapshot()
    with pytest.raises(ValueError, match="subspace"):
        solver.advance(packet)
    _assert_snapshots(initial, solver.snapshot())


def test_resident_marker_replays_equivalent_grid_windows_without_solute_data():
    grid = _grid()
    packet = _packet(grid, sources=False)
    packet = replace(packet, inflow_concentrations=None)
    resident = DeviceFlowInterval.from_host(packet, grid, "cpu")
    solver = ParticleTracker(grid, backend="warp", device="cpu")
    solver.reset([[0.5, 0.5, 0.5]], 0.0)
    solver.advance(resident)
    np.testing.assert_allclose(solver.snapshot().positions, [[0.51, 0.5, 0.5]],
        rtol=0.0, atol=1.0e-14)
    window_packet = replace(packet, inflow_concentrations={"xmin": 0.0})
    prepared = DeviceFlowInterval.from_host(window_packet, grid, "cpu").prepare(grid)
    solver.reset([[0.5, 0.5, 0.5]], 0.0)
    solver.advance(prepared.slice(0.0, 0.05))
    solver.advance(prepared.slice(0.05, 0.1))
    np.testing.assert_allclose(solver.snapshot().positions, [[0.51, 0.5, 0.5]],
        rtol=0.0, atol=1.0e-14)


def test_resident_walk_retains_dry_loading_rewets_and_owns_water_copy():
    grid = _grid()
    reference, solver = _walk(grid), _walk(grid)
    for walk in (reference, solver):
        walk.reset([[0.5, 0.5, 0.5]], [0.8], water_volume=0.0)
    first = FlowInterval(0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, mass_loading=0.003)
    second = FlowInterval(0.1, 0.2, 0.0, 0.001, 0.0, 0.0, 0.0,
        injection_volume=0.001, injection_concentration=2.0)
    for packet in (first, second):
        reference.advance(packet)
        resident = DeviceFlowInterval.from_host(packet, solver.grid, "cpu")
        if packet is second:
            resident = replace(resident, water_volume_end=wp.clone(resident.water_volume_end))
        solver.advance(resident)
        _assert_snapshots(reference.snapshot(), solver.snapshot())
    # The borrowed packet arrays may be reused after its transaction. Accepted
    # continuity storage belongs to the consumer and must remain unchanged.
    resident.water_volume_end.fill_(0.5)
    np.testing.assert_array_equal(solver.water_volume, 0.001)
    third = FlowInterval(0.2, 0.3, 0.001, 0.001, 0.0, 0.0, 0.0)
    reference.advance(third)
    solver.advance(DeviceFlowInterval.from_host(third, solver.grid, "cpu"))
    _assert_snapshots(reference.snapshot(), solver.snapshot())


def test_resident_birth_failure_restores_nested_checkpoint_and_replays(monkeypatch):
    grid = _grid()
    solver, reference = _walk(grid), _walk(grid)
    packet = DeviceFlowInterval.from_host(_packet(grid), solver.grid, "cpu")
    initial = solver.snapshot()
    outside = solver.checkpoint(slot=("outer", 1))
    advance = solver._backend.advance

    def fail_after_motion(*args, **kwargs):
        advance(*args, **kwargs)
        raise RuntimeError("deliberate failure after device births")

    monkeypatch.setattr(solver._backend, "advance", fail_after_motion)
    with pytest.raises(RuntimeError, match="device births"):
        solver.advance(packet)
    _assert_snapshots(initial, solver.snapshot())
    assert solver._next_id == 1
    monkeypatch.setattr(solver._backend, "advance", advance)
    solver.advance(packet)
    reference.advance(DeviceFlowInterval.from_host(_packet(grid), reference.grid, "cpu"))
    _assert_snapshots(reference.snapshot(), solver.snapshot())
    solver.restore(outside)
    _assert_snapshots(initial, solver.snapshot())


@pytest.mark.parametrize("kind", ["marker", "walk"])
def test_resident_advance_reads_only_compact_diagnostics(monkeypatch, kind):
    grid = _grid(nx=32)
    positions = np.column_stack((np.linspace(0.1, 1.9, 20), np.full(20, 0.5), np.full(20, 0.5)))
    if kind == "marker":
        solver = ParticleTracker(grid, backend="warp", device="cpu")
        solver.reset(positions, 0.0)
    else:
        solver = _walk(grid)
        solver.reset(positions, np.full(20, 0.04), water_volume=1.0)
    packet = DeviceFlowInterval.from_host(_packet(grid), solver.grid, "cpu")
    original = wp.array.numpy
    sizes = []

    def compact_only(array, *args, **kwargs):
        sizes.append(array.size)
        assert array.size <= 10, "Normal advance exported a cell or particle field"
        return original(array, *args, **kwargs)

    with monkeypatch.context() as guarded:
        guarded.setattr(wp.array, "numpy", compact_only)
        solver.advance(packet)
    assert sizes
    assert solver.snapshot().time == 0.1

