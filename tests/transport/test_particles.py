"""Particle trajectories, random walks and resident state."""

from dataclasses import fields

import numpy as np
import pytest
import warp as wp
from floodwarp import FullSWESolver
from floodwarp._transport_core.mesh.structured3d import StructuredGrid3D
from floodwarp._transport_core.mesh.terrain import TerrainGrid3D
from floodwarp._transport_core.particles.tracking import ParticleTracker
from floodwarp._transport_core.random_walk.solver import RandomWalkTransportSolver
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval
from floodwarp._transport_core.transport.flow import FlowInterval
from floodwarp.fv2_solver import FV2Solver
from floodwarp.particles import ParticleStatus


def _hydraulics(method="fv1", nx=3, ny=1):
    factory = FullSWESolver if method == "fv1" else FV2Solver
    solver = factory(
        nx=nx,
        ny=ny,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((ny, nx), dtype=bool),
        maximum_dt=0.04,
        device="cpu",
    )
    solver.set_water_depth(depth=0.2)
    return solver


def _particles(hydraulics, kind, backend="warp"):
    positions = [[0.5, 0.5]]
    if kind == "ordinary":
        return hydraulics.create_particle_tracker(positions, backend=backend)
    return hydraulics.create_random_walk(positions, [0.4], backend=backend, seed=82)


def _advance(hydraulics, consumer, kind, **options):
    if kind == "ordinary":
        return hydraulics.advance_particles(consumer, **options)
    return hydraulics.advance_random_walk(consumer, **options)


def test_live_uniform_translation_uses_native_discharge():
    method = 'fv1'
    kind, backend = ('ordinary', 'warp')
    hydraulics = _hydraulics(method)
    hydraulics.set_momentum(hu=0.02, hv=0.0)
    hydraulics.set_boundary_type_qx(boundary_type=np.array([[3, 0, 0, 3]], dtype=np.int32))
    hydraulics.set_boundary_stage_qx(stage=np.full((1, 4), 0.2))
    consumer = _particles(hydraulics, kind, backend)
    options = {} if kind == "ordinary" else {"inflow_concentrations": {"xmin": 0.0, "xmax": 0.0}}
    result = _advance(hydraulics, consumer, kind, fixed_dt=0.02, **options)
    np.testing.assert_allclose(result.receipt.qx_volume, 0.02 * 0.02, atol=1.0e-17)
    np.testing.assert_allclose(consumer.snapshot().positions, [[0.502, 0.5, 0.5]], atol=1.0e-14)
    assert consumer.snapshot().time == hydraulics.time == result.receipt.end_time


def test_live_random_walk_actual_infiltration_exports_mass_and_marker_sink_stops():
    hydraulics = _hydraulics(nx=1)
    walk = hydraulics.create_random_walk([[0.5, 0.5]], [0.4], seed=6)
    hydraulics.set_source_rates(rain=0.0, infil=100.0)
    result = hydraulics.advance_random_walk(walk, fixed_dt=0.01)
    np.testing.assert_allclose(result.transport.budget.extraction, 0.4, atol=1.0e-14)
    np.testing.assert_array_equal(walk.snapshot().mobile_mass, 0.0)
    assert abs(result.transport.budget.mass_error) < 1.0e-14

    marker_flow = _hydraulics(nx=1)
    markers = marker_flow.create_particle_tracker([[0.5, 0.5]])
    marker_flow.set_source_rates(rain=0.0, infil=0.001)
    marker_flow.advance_particles(markers, fixed_dt=0.01)
    assert markers.snapshot().status.item() == ParticleStatus.SINK


def test_live_backward_paths_and_static_blocks_reject_before_mutation(monkeypatch):
    hydraulics = _hydraulics(nx=1)
    tracker = hydraulics.create_particle_tracker([[0.5, 0.5]], direction="backward")
    with pytest.raises(ValueError, match="forward markers"):
        hydraulics.advance_particles(tracker, fixed_dt=0.01)
    original_configuration = hydraulics.numerical_configuration()

    def static_configuration():
        return dict(original_configuration, spatial_discretisation="experimental_static_block_fv1")

    monkeypatch.setattr(hydraulics, "numerical_configuration", static_configuration)
    with pytest.raises(ValueError, match="Static-block"):
        hydraulics.step_with_receipt(fixed_dt=0.01)
    assert hydraulics.time == 0.0
    assert hydraulics.steps == 0


def _grid(terrain=False, nx=3):
    options = dict(x_faces=np.arange(nx + 1.0), y_faces=[0.0, 1.0], z_faces=[0.0, 1.0])
    if terrain:
        return TerrainGrid3D(
            nx,
            1,
            1,
            **options,
            surface_elevation=(0.2 * (np.arange(nx) + 0.5))[None, :],
            side_height=np.broadcast_to([-0.1, 0.1, 0.0, 0.0], (1, nx, 4)),
        )
    return StructuredGrid3D(nx, 1, 1, **options)


def _packet(grid, start=0.0, sources=True, dispersion=None):
    duration = 0.1
    injection = 0.001 if sources else 0.0
    first = 1.0 + start * 0.01 if sources else 1.0
    return FlowInterval(
        start,
        start + duration,
        first,
        first + injection,
        np.full((1, 1, grid.nx + 1), 0.01),
        0.0,
        0.0,
        injection_volume=injection,
        injection_concentration=2.0,
        dispersion=np.diag([0.01, 0.01, 0.0]) if dispersion is None else dispersion,
        inflow_concentrations={"xmin": 1.0 if sources else 0.0},
        mass_loading=0.003 if sources else 0.0,
    )


def _walk(grid, **options):
    solver = RandomWalkTransportSolver(
        grid,
        backend="warp",
        device="cpu",
        maximum_time_step=0.026,
        particles_per_source=5,
        seed=72,
        **options,
    )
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


def test_resident_markers_match_host_windows_and_backward_paths():
    terrain = True
    direction = 'backward'
    grid = _grid(terrain)
    packet = _packet(grid, sources=False)
    solvers = []
    for resident in (False, True):
        solver = ParticleTracker(grid, backend="warp", device="cpu", direction=direction)
        position = np.array([[0.5, 0.5, 0.5]])
        if terrain:
            position = grid.logical_to_physical(position)
        solver.reset(position, (0.1))
        interval = DeviceFlowInterval.from_host(packet, solver.grid, "cpu") if resident else packet
        solver.advance(interval, stop_time=0.05)
        solver.advance(interval)
        solvers.append(solver)
    _assert_snapshots(solvers[0].snapshot(), solvers[1].snapshot())


def test_resident_walk_preserves_source_order_rng_and_cached_storage():
    terrain = False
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


def test_resident_advance_reads_only_compact_diagnostics(monkeypatch):
    grid = _grid(nx=32)
    positions = np.column_stack((np.linspace(0.1, 1.9, 20), np.full(20, 0.5), np.full(20, 0.5)))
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
