"""Physical/reference parity and transfer guards for resident ADE preparation."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from floodwarp.transport import FlowInterval, StructuredGrid3D, TerrainGrid3D, TransientTransportSolver, TransportProblem
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval


def _surface(x, y):
    return 0.12 * x * x + 0.03 * x * y - 0.08 * y * y


def _grid(terrain):
    x = np.array([0.0, 0.4, 1.1, 1.9, 3.0, 4.3, 5.0, 6.2, 7.0])
    y = np.array([0.0, 0.6, 1.4, 2.5, 4.0])
    z = np.array([-1.9, -0.8, -0.3, 0.0])
    active = np.ones((3, 4, 8), dtype=bool)
    active[:, 1, 3] = False
    options = dict(x_faces=x, y_faces=y, z_faces=z, active=active)
    if not terrain:
        return StructuredGrid3D(8, 4, 3, **options)
    xc, yc = (x[:-1] + x[1:]) * 0.5, (y[:-1] + y[1:]) * 0.5
    surface = _surface(xc[None, :], yc[:, None])
    sides = np.stack((
        _surface(x[:-1][None, :], yc[:, None]) - surface,
        _surface(x[1:][None, :], yc[:, None]) - surface,
        _surface(xc[None, :], y[:-1][:, None]) - surface,
        _surface(xc[None, :], y[1:][:, None]) - surface,
    ), axis=-1)
    return TerrainGrid3D(8, 4, 3, surface_elevation=surface, side_height=sides, **options)


def _dense(problem):
    arrays = [problem.dispersion_indptr, problem.dispersion_indices, problem.dispersion_data]
    pointers, indices, values = [value.numpy() if isinstance(value, wp.array) else value for value in arrays]
    result = np.zeros((problem.n_faces, problem.size))
    for face in range(problem.n_faces):
        for slot in range(pointers[face], pointers[face + 1]):
            result[face, indices[slot]] += values[slot]
    return result


def _block_field_reads(monkeypatch):
    original = wp.array.numpy

    def guarded(array):
        assert array.size <= 32, f"unexpected full-field readback: {array.shape}"
        return original(array)

    monkeypatch.setattr(wp.array, "numpy", guarded)


@pytest.mark.parametrize("terrain", [False, True])
def test_resident_tensor_operator_matches_reference_on_nonuniform_masked_grid(terrain, monkeypatch):
    grid = _grid(terrain)
    water = 0.3 * grid.cell_volumes * grid.active
    water[0, 0, 2] = 0.0
    change = 0.01 * grid.cell_volumes * grid.active
    tensor = np.array([[0.03, 0.004, 0.002], [0.004, 0.02, -0.001], [0.002, -0.001, 0.01]])
    topology = TransportProblem(grid, grid.cell_volumes * grid.active, 0.0, 0.0, 0.0, allow_dry=True)
    boundary = {}
    for side, faces in topology._side_face_indices.items():
        boundary[side] = 0.7 + 0.002 * np.arange(faces.size).reshape(faces.shape)
    packet = FlowInterval(0.0, 0.2, water, water + change, 0.0, 0.0, 0.0,
        dispersion=tensor, dispersion_boundaries=boundary, injection_volume=change)
    reference = packet.prepare(grid)
    resident = DeviceFlowInterval.from_host(packet, grid, "cpu")
    with monkeypatch.context() as context:
        _block_field_reads(context)
        prepared = resident.prepare(grid)
        for time in (0.0, 0.07, 0.2):
            prepared.problem_at(time)
    for time in (0.0, 0.07, 0.2):
        actual, expected = prepared.problem_at(time), reference.problem_at(time)
        np.testing.assert_allclose(_dense(actual), _dense(expected), rtol=3.0e-12, atol=3.0e-14)
        np.testing.assert_allclose(actual.dispersion_offset.numpy(), expected.dispersion_offset, rtol=3.0e-12, atol=3.0e-14)
        np.testing.assert_allclose(actual.linear_diagonal.numpy(), expected.linear_diagonal, rtol=3.0e-12, atol=3.0e-14)
        np.testing.assert_allclose(actual.explicit_rate.numpy(), expected.explicit_rate, rtol=3.0e-12, atol=3.0e-14)
    pointer = prepared.geometry.dispersion_indices.ptr
    another = replace(resident, start_time=0.2, end_time=0.4).prepare(grid)
    assert another.geometry.dispersion_indices.ptr == pointer


@pytest.mark.parametrize("method", ["ssprk2", "backward_euler"])
def test_resident_advective_dispersion_step_matches_host_without_field_readbacks(method, monkeypatch):
    grid = StructuredGrid3D(8, 4, 3)
    water = 0.3 * grid.cell_volumes
    tensor = np.array([[0.03, 0.004, 0.002], [0.004, 0.02, -0.001], [0.002, -0.001, 0.01]])
    packet = FlowInterval(0.0, 0.15, water, water + 0.00015, 0.003, 0.0, 0.0,
        dispersion=tensor, inflow_concentrations={"xmin": 0.4},
        injection_volume=0.00045, extraction_volume=0.0003, injection_concentration=1.5)
    initial = np.broadcast_to(0.4 + np.exp(-0.5 * (grid.x_centres - 2.0) ** 2), grid.shape).copy()
    options = dict(backend="warp", device="cpu", method=method,
        advection="muscl" if method == "ssprk2" else "upwind", maximum_time_step=0.05)
    reference, resident = TransientTransportSolver(grid, **options), TransientTransportSolver(grid, **options)
    for solver in (reference, resident):
        solver.reset(initial, water_volume=water)
    expected = reference.advance(packet)
    forcing = DeviceFlowInterval.from_host(packet, grid, "cpu")
    with monkeypatch.context() as context:
        _block_field_reads(context)
        actual = resident.advance(forcing)
    for name, values in reference.snapshot().items():
        np.testing.assert_allclose(resident.snapshot()[name], values, rtol=2.0e-12, atol=2.0e-13)
    assert actual.budget.mass_error == pytest.approx(expected.budget.mass_error, abs=3.0e-12)
    assert actual.accepted_steps == expected.accepted_steps
    assert actual.budget.boundary_in > 0.0
    workspace = resident._resident_prepared
    pointers = (workspace.face_flow.ptr, workspace.inflow.ptr, workspace.injection_mass.ptr,
        workspace._start_problem.dispersion_data.ptr, workspace._end_problem.gradient.ptr)
    following = FlowInterval(0.15, 0.3, water + 0.00015, water + 0.0003, 0.003, 0.0, 0.0,
        dispersion=1.2 * tensor, inflow_concentrations={"xmin": 0.9},
        injection_volume=0.00045, extraction_volume=0.0003, injection_concentration=0.7)
    reference.advance(following)
    with monkeypatch.context() as context:
        _block_field_reads(context)
        resident.advance(DeviceFlowInterval.from_host(following, grid, "cpu"))
    assert resident._resident_prepared is workspace
    assert pointers == (workspace.face_flow.ptr, workspace.inflow.ptr, workspace.injection_mass.ptr,
        workspace._start_problem.dispersion_data.ptr, workspace._end_problem.gradient.ptr)
    for name, values in reference.snapshot().items():
        np.testing.assert_allclose(resident.snapshot()[name], values, rtol=2.0e-12, atol=2.0e-13)
    first = resident.checkpoint(slot="test")
    second = resident.checkpoint(slot="test")
    assert first["backend"]["solute_mass"].ptr == second["backend"]["solute_mass"].ptr


def test_resident_drying_failure_rollback_and_rewetting_replay(monkeypatch):
    grid = StructuredGrid3D(64, 1, 1)
    solver = TransientTransportSolver(grid, backend="warp", device="cpu", maximum_time_step=0.5, minimum_time_step=0.1)
    solver.reset(2.0, water_volume=1.0)
    packet = FlowInterval(0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, evaporation_volume=1.0)
    resident = DeviceFlowInterval.from_host(packet, grid, "cpu")
    initial = solver.snapshot()
    original = solver.backend.trial_step

    def fail_late(*args, **kwargs):
        if solver.current_time > 0.0:
            raise RuntimeError("injected failure after accepted substep")
        return original(*args, **kwargs)

    with monkeypatch.context() as context:
        _block_field_reads(context)
        context.setattr(solver.backend, "trial_step", fail_late)
        with pytest.raises(RuntimeError, match="injected failure"):
            solver.advance(resident)
    assert solver.current_time == 0.0
    for name, values in initial.items():
        np.testing.assert_array_equal(solver.snapshot()[name], values)
    solver.advance(resident)
    np.testing.assert_allclose(solver.snapshot()["retained_mass"], 2.0, atol=2.0e-12)
    wet = DeviceFlowInterval.from_host(FlowInterval(1.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, injection_volume=2.0), grid, "cpu")
    saved = solver.checkpoint()
    with monkeypatch.context() as context:
        _block_field_reads(context)
        solver.advance(wet)
    expected = solver.snapshot()
    solver.restore(saved)
    solver.advance(wet)
    for name, values in expected.items():
        np.testing.assert_array_equal(solver.snapshot()[name], values)
    np.testing.assert_allclose(expected["concentration"], 1.0, atol=2.0e-12)
    assert abs(solver.last_budget.mass_error) < 3.0e-12


def test_device_validation_rejects_invalid_tensor_boundaries_and_unresolved_reversal():
    grid = StructuredGrid3D(40, 1, 1)
    packet = DeviceFlowInterval(grid, 0.0, 1.0, "cpu", 1.0, 1.0, 0.0, 0.0, 0.0)
    tensor = np.broadcast_to(np.diag([0.1, 0.1, -0.01]), (grid.size, 3, 3)).copy()
    with pytest.raises(ValueError, match="positive semidefinite"):
        replace(packet, dispersion=wp.array(tensor, dtype=wp.float64, device="cpu")).prepare(grid)
    with pytest.raises(ValueError, match="finite nonnegative"):
        replace(packet, dispersion_boundaries={"ymin": wp.full(40, float("nan"), dtype=wp.float64, device="cpu")}).prepare(grid)
    with pytest.raises(ValueError, match="face-flow reversal"):
        replace(packet, absolute_face_volumes=(0.1, 0.0, 0.0)).prepare(grid)


def test_device_output_windows_preserve_rates_on_large_water_inventory():
    grid = StructuredGrid3D(40, 1, 1)
    packet = FlowInterval(0.0, 1.0, 1.0e12, 1.0e12 + 1.0, 0.0, 0.0, 0.0, injection_volume=1.0, injection_concentration=2.0)
    resident = DeviceFlowInterval.from_host(packet, grid, "cpu")
    prepared = resident.prepare(grid)
    window = prepared.slice(0.12345, 0.67891)
    assert window.water_rate.ptr == prepared.water_rate.ptr
    np.testing.assert_array_equal(window.problem_at(0.4).injection_rate.numpy(), 1.0)
    result = TransientTransportSolver(grid, backend="warp", device="cpu").run(1.0, [resident], output_times=[0.12345, 0.67891])
    assert result.times.tolist() == [0.0, 0.12345, 0.67891, 1.0]
    assert result.budget.injection == pytest.approx(80.0, abs=3.0e-12)
