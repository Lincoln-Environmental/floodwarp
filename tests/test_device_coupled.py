"""Joint resident transport keeps shared donor flux and rollback semantics."""

import numpy as np
import pytest
import warp as wp

from floodwarp.transport import CoupledTransportSolver, ExchangeLinks, FlowInterval, StructuredGrid3D
from floodwarp._transport_core.transport.device_coupled import DeviceExchangeLinks
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval
from floodwarp._transport_core.mesh.terrain import TerrainGrid3D


def _setup():
    grids = {name: StructuredGrid3D(64, 1, 1, x_faces=np.arange(65.0))
        for name in ("surface", "soil")}
    initial = {"surface": np.linspace(0.1, 2.0, 64).reshape(1, 1, 64),
        "soil": np.linspace(1.0, 0.1, 64).reshape(1, 1, 64)}
    solver = CoupledTransportSolver(grids, backend="warp", device="cpu",
        maximum_time_step=0.125, linear_relative_tolerance=1.0e-12,
        linear_absolute_tolerance=1.0e-13)
    solver.reset(initial, water_volumes=dict.fromkeys(grids, 1.0))
    return solver


def _packets(solver, start, water, volumes):
    result = {}
    for name, grid in solver.grids.items():
        signed = -volumes if name == "surface" else volumes
        first = np.broadcast_to(water[name], grid.shape).copy()
        end = first + signed.reshape(grid.shape) + 0.01
        result[name] = FlowInterval(start, start + 0.5, first, end,
            np.full((1, 1, 65), 0.02), 0.0, 0.0, dispersion=0.03,
            inflow_concentrations={"xmin": 0.2}, injection_volume=0.02,
            injection_concentration=0.3, extraction_volume=0.01, mass_loading=0.002)
    return result


def _device_packets(solver, packets):
    return {name: DeviceFlowInterval.from_host(packet, solver.grids[name], "cpu")
        for name, packet in packets.items()}


def _links(volumes):
    return ExchangeLinks("surface", np.arange(64), "soil", np.arange(64), volumes)


def _device_links(volumes):
    return DeviceExchangeLinks("surface", np.arange(64), "soil", np.arange(64),
        wp.array(volumes, dtype=wp.float64, device="cpu"))


def _guard_reads(monkeypatch):
    original = wp.array.numpy
    sizes = []

    def compact_only(array):
        if array.size > 32:
            raise AssertionError("Coupled hot path downloaded a full field.")
        sizes.append(array.size)
        return original(array)

    monkeypatch.setattr(wp.array, "numpy", compact_only)
    return sizes


def _guard_field_uploads(monkeypatch):
    original_init, original_assign = wp.array.__init__, wp.array.assign

    def resident_init(array, *arguments, **options):
        data = options.get("data", arguments[0] if arguments else None)
        if data is not None and not isinstance(data, wp.array) and np.asarray(data).size > 32:
            raise AssertionError("Warm coupled interval uploaded a full host field.")
        original_init(array, *arguments, **options)
        if getattr(array, "deleter", None) is not None and getattr(array, "size", 0) > 32:
            raise AssertionError("Warm coupled interval allocated a new field workspace.")

    def resident_assign(array, values):
        if not isinstance(values, wp.array) and np.asarray(values).size > 32:
            raise AssertionError("Warm coupled interval assigned a full host field.")
        return original_assign(array, values)

    monkeypatch.setattr(wp.array, "__init__", resident_init)
    monkeypatch.setattr(wp.array, "assign", resident_assign)


def _assert_states(first, second):
    for name in first:
        for field in first[name]:
            np.testing.assert_allclose(first[name][field], second[name][field],
                rtol=5.0e-11, atol=5.0e-12)


def test_device_joint_assembly_matches_host_and_reuses_signed_link_topology(monkeypatch):
    reference, resident = _setup(), _setup()
    volumes = np.linspace(-0.08, 0.08, 64)
    link = _device_links(volumes)
    water = dict.fromkeys(reference.grids, 1.0)
    host_packets = _packets(reference, 0.0, water, volumes)
    device_packets = _device_packets(resident, host_packets)
    reference.advance(host_packets, [_links(volumes)])
    with monkeypatch.context() as guarded:
        reads = _guard_reads(guarded)
        report = resident.advance(device_packets, [link])
    assert reads and max(reads) <= 32
    assert report.exchange_forward > 0.0 and report.exchange_reverse > 0.0
    _assert_states(resident.snapshot(), reference.snapshot())

    assert abs(report.budget.mass_error) < 1.0e-10
    workspace = next(iter(resident._device_link_workspaces.values()))
    assembly = next(iter(workspace.assemblies.values()))
    pointers = {name: getattr(assembly.step, name).ptr
        for name in ("matrix_indptr", "matrix_indices", "matrix_data", "face_indptr", "face_data")}
    prepared_pointers = {name: (packet.face_flow.ptr, packet.source.ptr,
            packet._end_problem.dispersion_data.ptr)
        for name, packet in workspace.prepared.items()}

    volumes = -0.6 * volumes
    host_packets = _packets(reference, 0.5, reference.water_volumes, volumes)
    device_packets = _device_packets(resident, host_packets)
    link = link.with_volumes(wp.array(volumes, dtype=wp.float64, device="cpu"))
    reference.advance(host_packets, [_links(volumes)])
    with monkeypatch.context() as guarded:
        _guard_reads(guarded)
        _guard_field_uploads(guarded)
        resident.advance(device_packets, [link])
    assert len(resident._device_link_workspaces) == len(workspace.assemblies) == 1
    for name, pointer in pointers.items():
        assert getattr(assembly.step, name).ptr == pointer
    for name, packet in workspace.prepared.items():
        assert (packet.face_flow.ptr, packet.source.ptr,
            packet._end_problem.dispersion_data.ptr) == prepared_pointers[name]
    _assert_states(resident.snapshot(), reference.snapshot())

    # An explicit host interval must not overwrite cached resident topology.
    for index, use_device in ((2, False), (3, True)):
        host_packets = _packets(reference, 0.5 * index, reference.water_volumes, volumes)
        reference.advance(host_packets, [_links(volumes)])
        if use_device:
            device_packets = _device_packets(resident, host_packets)
            with monkeypatch.context() as guarded:
                _guard_reads(guarded)
                resident.advance(device_packets, [link])
        else:
            resident.advance(host_packets, [_links(volumes)])
        _assert_states(resident.snapshot(), reference.snapshot())


def test_device_joint_late_failure_restores_every_domain_and_replays(monkeypatch):
    solver = _setup()
    volumes = np.full(64, 0.04)
    packets = _device_packets(solver, _packets(solver, 0.0, dict.fromkeys(solver.grids, 1.0), volumes))
    link = _device_links(volumes)
    before = solver.snapshot()
    entry = solver.checkpoint()
    original = solver.backend.trial
    calls = []

    def fail_second(*arguments, **options):
        result = original(*arguments, **options)
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("injected late coupled failure")
        return result

    with monkeypatch.context() as guarded:
        _guard_reads(guarded)
        guarded.setattr(solver.backend, "trial", fail_second)
        with pytest.raises(RuntimeError, match="injected late"):
            solver.advance(packets, [link])
    assert solver.current_time == 0.0 and solver.accepted_steps == 0
    for domain, fields in before.items():
        for name, values in fields.items():
            np.testing.assert_array_equal(solver.snapshot()[domain][name], values)
    with monkeypatch.context() as guarded:
        _guard_reads(guarded)
        solver.advance(packets, [link])
    expected = solver.snapshot()
    solver.restore(entry)
    solver.advance(packets, [link])
    for domain, fields in expected.items():
        for name, values in fields.items():
            np.testing.assert_array_equal(solver.snapshot()[domain][name], values)
    first_slot = solver.checkpoint(slot="reusable")
    second_slot = solver.checkpoint(slot="reusable")
    assert first_slot["backend"]["solute_mass"].ptr == second_slot["backend"]["solute_mass"].ptr
    independent = solver.checkpoint()
    assert independent["backend"]["solute_mass"].ptr != first_slot["backend"]["solute_mass"].ptr


def test_device_links_keep_gross_reversal_and_duplicate_direction_gates(monkeypatch):
    solver = _setup()
    volumes = np.full(64, 0.04)
    packets = _device_packets(solver, _packets(solver, 0.0, dict.fromkeys(solver.grids, 1.0), volumes))
    link = _device_links(volumes)
    gross = wp.array(np.full(64, 0.08), dtype=wp.float64, device="cpu")
    opposite = link.with_volumes(wp.array(-volumes, dtype=wp.float64, device="cpu"))
    with monkeypatch.context() as guarded:
        _guard_reads(guarded)
        with pytest.raises(ValueError, match="reversal"):
            solver.advance(packets, [link.with_volumes(link.volumes, absolute_volumes=gross)])
        with pytest.raises(ValueError, match="reversal"):
            solver.advance(packets, [link, opposite])
    assert solver.current_time == 0.0


def test_device_joint_explicit_exchange_receipts_have_signed_orientation():
    grid = StructuredGrid3D(1, 1, 1)
    solver = CoupledTransportSolver({"surface": grid, "soil": grid}, backend="warp")
    solver.reset({"surface": 0.0, "soil": 1.0}, water_volumes={"surface": 1.0, "soil": 1.0})
    host = {
        "surface": FlowInterval(0.0, 1.0, 1.0, 1.5, 0.0, 0.0, 0.0),
        "soil": FlowInterval(0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0),
    }
    link = DeviceExchangeLinks("surface", [0], "soil", [0], wp.array([-0.5], dtype=wp.float64, device="cpu"))
    report = solver.advance(_device_packets(solver, host), [link], record_exchange=True)
    np.testing.assert_allclose(report.exchange_masses[0], [-0.5], rtol=1.0e-12)
    assert report.exchange_forward == 0.0
    np.testing.assert_allclose(report.exchange_reverse, 0.5, rtol=1.0e-12)


class _ForeignObject:
    """Exercise independently installed class identity and grid rebinding."""

    def __init__(self, value):
        self.value = value

    def __getattr__(self, name):
        return getattr(self.value, name)


def test_foreign_resident_terrain_packet_rebinds_once_without_field_copy(monkeypatch):
    x, y = np.meshgrid(np.arange(16.0) + 0.5, np.arange(2.0) + 0.5)
    terrain = TerrainGrid3D(16, 2, 2, x_faces=np.arange(17.0),
        y_faces=np.arange(3.0), z_faces=[-1.0, -0.5, 0.0],
        surface_elevation=0.1 * x + 0.08 * y,
        side_height=np.broadcast_to([-0.05, 0.05, -0.04, 0.04], (2, 16, 4)))
    surface = StructuredGrid3D(16, 2, 1, x_faces=np.arange(17.0), y_faces=np.arange(3.0))
    original_grids = {"surface": surface, "soil": terrain}
    reference = CoupledTransportSolver(original_grids, backend="warp", maximum_time_step=0.05)
    resident = CoupledTransportSolver({"surface": surface, "soil": _ForeignObject(terrain)},
        backend="warp", maximum_time_step=0.05)
    water = {"surface": np.full(surface.shape, 0.2), "soil": np.full(terrain.shape, 0.15)}
    concentration = {"surface": 1.2, "soil": 0.2}
    reference.reset(concentration, water_volumes=water)
    resident.reset(concentration, water_volumes=water)
    volume = np.full(32, 0.005)
    host_link = ExchangeLinks("surface", np.arange(32), "soil", np.arange(32, 64), volume)
    device_link = DeviceExchangeLinks("surface", np.arange(32), "soil", np.arange(32, 64),
        wp.array(volume, dtype=wp.float64, device="cpu"))
    for index in range(2):
        surface_end = water["surface"] - 0.005
        soil_end = water["soil"].copy()
        soil_end[-1] += 0.005
        packets = {
            "surface": FlowInterval(index * 0.1, (index + 1) * 0.1,
                water["surface"], surface_end, 0.0, 0.0, 0.0, dispersion=0.0003),
            "soil": FlowInterval(index * 0.1, (index + 1) * 0.1,
                water["soil"], soil_end, 0.0, 0.0, 0.0, dispersion=0.0003),
        }
        resident_packets = {name: _ForeignObject(DeviceFlowInterval.from_host(packet,
                original_grids[name], "cpu")) for name, packet in packets.items()}
        reference.advance(packets, [host_link])
        with monkeypatch.context() as guarded:
            _guard_reads(guarded)
            resident.advance(resident_packets, [device_link])
        _assert_states(resident.snapshot(), reference.snapshot())
        assert len(resident._device_grid_sources) == 1
        water = {"surface": surface_end, "soil": soil_end}
