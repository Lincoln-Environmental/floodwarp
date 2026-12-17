"""Physical transport verification for the implementation installed here.

The analytical and transactional cases originated with the transport prototype.
Imports and execution use only this native package and its declared dependencies."""

import numpy as np
import pytest
from floodwarp.transport import (
    FlowInterval,
    StructuredGrid3D,
    TransientTransportSolver,
    TransportProblem,
    TransportSolver,
)


def _zero_flow(grid):
    return (
        np.zeros((grid.nz, grid.ny, grid.nx + 1)),
        np.zeros((grid.nz, grid.ny + 1, grid.nx)),
        np.zeros((grid.nz + 1, grid.ny, grid.nx)),
    )


def _constant_flow(grid, velocity, porosity=0.3):
    dx = np.diff(grid.x_faces)
    dy = np.diff(grid.y_faces)
    dz = np.diff(grid.z_faces)
    qx = np.broadcast_to(
        porosity * velocity[0] * dz[:, None, None] * dy[None, :, None], (grid.nz, grid.ny, grid.nx + 1)
    ).copy()
    qy = np.broadcast_to(
        porosity * velocity[1] * dz[:, None, None] * dx[None, None, :], (grid.nz, grid.ny + 1, grid.nx)
    ).copy()
    qz = np.broadcast_to(
        porosity * velocity[2] * dy[None, :, None] * dx[None, None, :], (grid.nz + 1, grid.ny, grid.nx)
    ).copy()
    return qx, qy, qz


def _inflow(velocity, concentration=0.0):
    result = {}
    for axis, value in zip("xyz", velocity):
        if value > 0.0:
            result[axis + "min"] = concentration
        elif value < 0.0:
            result[axis + "max"] = concentration
    return result


def _coordinates(grid):
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    return np.stack((x, y, z), axis=-1)


def _moments(concentration, water_volume, coordinates):
    weights = (np.asarray(concentration) * water_volume).ravel()
    locations = coordinates.reshape(-1, 3)
    total = float(np.sum(weights))
    mean = np.sum(weights[:, None] * locations, axis=0) / total
    offsets = locations - mean
    covariance = np.einsum("n,ni,nj->ij", weights, offsets, offsets) / total
    return total, mean, covariance


def _assert_budget(result, *, absolute=2.0e-11):
    budget = result.budget
    expected = (
        budget.initial_mass
        + budget.boundary_in
        - budget.boundary_out
        + budget.injection
        - budget.extraction
        + budget.loading
    )
    assert abs(budget.final_mass - expected) < absolute
    assert abs(budget.mass_error) < absolute


def test_single_cell_sources_extraction_and_loading_match_implicit_solution():
    grid = StructuredGrid3D(1, 1, 1)
    problem = TransportProblem(
        grid,
        2.0,
        *_zero_flow(grid),
        injection_rate=0.2,
        injection_concentration=3.0,
        extraction_rate=0.2,
        mass_loading_rate=0.04,
    )
    result = TransportSolver(problem, method="backward_euler", advection="upwind", maximum_time_step=0.1).run(
        np.ones(grid.shape), stop_time=2.0
    )
    exact_discrete = 3.2 + (1.0 - 3.2) / 1.01**20
    np.testing.assert_allclose(result.final_concentration, exact_discrete, atol=2.0e-11, rtol=0.0)
    assert result.budget.injection == pytest.approx(1.2, abs=2.0e-12)
    assert result.budget.loading == pytest.approx(0.08, abs=2.0e-12)
    assert result.budget.extraction > 0.0
    _assert_budget(result)


def test_one_dimensional_advection_dispersion_matches_gaussian_solution():
    grid = StructuredGrid3D(96, 1, 1, x_faces=np.linspace(0.0, 4.0, 97))
    velocity = (0.35, 0.0, 0.0)
    diffusivity = 0.03
    duration = 0.4
    sigma = 0.16
    initial = np.exp(-0.5 * ((grid.x_centres - 1.0) / sigma) ** 2)[None, None, :]
    problem = TransportProblem(
        grid,
        0.3 * grid.cell_volumes,
        *_constant_flow(grid, velocity),
        dispersion=diffusivity,
        inflow_concentrations=_inflow(velocity),
    )
    result = TransportSolver(problem).run(initial, stop_time=duration)
    variance = sigma**2 + 2.0 * diffusivity * duration
    exact = (
        sigma
        / np.sqrt(variance)
        * np.exp(-0.5 * (grid.x_centres - 1.0 - velocity[0] * duration) ** 2 / variance)
    )
    relative_l1 = np.sum(np.abs(result.final_concentration.ravel() - exact)) / np.sum(exact)
    assert relative_l1 < 0.035
    assert float(result.final_concentration.min()) >= -1.0e-13
    _assert_budget(result)


def test_three_dimensional_full_tensor_preserves_gaussian_covariance_orientation():
    faces = np.linspace(-2.1, 2.1, 22)
    grid = StructuredGrid3D(21, 21, 21, x_faces=faces, y_faces=faces, z_faces=faces)
    coordinates = _coordinates(grid)
    sigma = 0.28
    initial = np.exp(-0.5 * np.sum(coordinates**2, axis=-1) / sigma**2)
    water = 0.3 * grid.cell_volumes
    tensor = np.array([[0.040, 0.012, 0.006], [0.012, 0.025, 0.008], [0.006, 0.008, 0.018]])
    problem = TransportProblem(
        grid, water, *_zero_flow(grid), dispersion=np.broadcast_to(tensor, grid.shape + (3, 3)).copy()
    )
    duration = 0.5
    result = TransportSolver(problem, maximum_time_step=0.05).run(initial, stop_time=duration)
    initial_mass, initial_mean, initial_covariance = _moments(initial, water, coordinates)
    final_mass, final_mean, covariance = _moments(result.final_concentration, water, coordinates)
    expected = initial_covariance + 2.0 * tensor * duration
    assert final_mass == pytest.approx(initial_mass, abs=2.0e-11)
    np.testing.assert_allclose(final_mean, initial_mean, atol=2.0e-6, rtol=0.0)
    np.testing.assert_allclose(np.diag(covariance), np.diag(expected), atol=0.003, rtol=0.0)
    for row, column in ((0, 1), (0, 2), (1, 2)):
        assert covariance[row, column] == pytest.approx(expected[row, column], rel=0.10, abs=1.0e-4)
    exact_variance = sigma**2 * np.eye(3) + 2.0 * tensor * duration
    inverse = np.linalg.inv(exact_variance)
    exact = (
        sigma**3
        / np.sqrt(np.linalg.det(exact_variance))
        * np.exp(-0.5 * np.einsum("...i,ij,...j->...", coordinates, inverse, coordinates))
    )
    assert np.sum(np.abs(result.final_concentration - exact)) / np.sum(exact) < 0.08
    _assert_budget(result)


def _zero_volumes(grid):
    return (
        np.zeros((grid.nz, grid.ny, grid.nx + 1)),
        np.zeros((grid.nz, grid.ny + 1, grid.nx)),
        np.zeros((grid.nz + 1, grid.ny, grid.nx)),
    )


def _packet(grid, start, end, water_start, water_end, *, face_volumes=None, **options):
    volumes = _zero_volumes(grid) if face_volumes is None else face_volumes
    return FlowInterval(start, end, water_start, water_end, *volumes, **options)


def _budget_closes(budget, absolute=3.0e-12):
    expected = (
        budget.initial_mass
        + budget.boundary_in
        - budget.boundary_out
        + budget.injection
        - budget.extraction
        + budget.loading
    )
    assert abs(budget.final_mass - expected) < absolute
    assert abs(budget.mass_error) < absolute


def test_evaporation_to_dry_preserves_residue_loading_and_redissolution():
    backend = 'warp'
    pytest.importorskip("warp")
    grid = StructuredGrid3D(1, 1, 1)
    packets = [
        _packet(grid, 0.0, 1.0, 1.0, 0.0, evaporation_volume=1.0),
        _packet(grid, 1.0, 2.0, 0.0, 0.0, mass_loading=0.4),
        _packet(grid, 2.0, 3.0, 0.0, 2.0, injection_volume=2.0),
    ]
    result = TransientTransportSolver(grid, backend=backend, device="cpu").run(
        1.0, packets, output_times=[0.0, 1.0, 2.0, 3.0]
    )
    np.testing.assert_array_equal(result.states[1], 0.0)
    np.testing.assert_array_equal(result.states[2], 0.0)
    np.testing.assert_allclose(result.retained_masses[1], 1.0, atol=2.0e-12)
    np.testing.assert_allclose(result.retained_masses[2], 1.4, atol=2.0e-12)
    np.testing.assert_allclose(result.final_concentration, 0.7, atol=2.0e-12)
    np.testing.assert_allclose(result.solute_masses[-1], 1.4, atol=2.0e-12)
    np.testing.assert_array_equal(result.retained_masses[-1], 0.0)
    assert result.dry_event_steps == 2
    assert result.budget.loading == pytest.approx(0.4, abs=2.0e-12)
    _budget_closes(result.budget)


def test_three_dimensional_transient_cpu_warp_parity(device):
    method = 'backward_euler'
    grid = StructuredGrid3D(3, 2, 2)
    start = 0.3 * grid.cell_volumes
    qx, qy, qz = _zero_volumes(grid)
    qx[..., 1] = 0.0002
    qx[..., 2] = 0.0003
    first_end = start - np.diff(qx, axis=2)
    second_end = first_end + 0.5 * np.diff(qx, axis=2)
    tensor = np.array([[0.008, 0.001, 0.0008], [0.001, 0.006, 0.0005], [0.0008, 0.0005, 0.004]])
    packets = [
        _packet(grid, 0.0, 0.05, start, first_end, face_volumes=(qx, qy, qz), dispersion=tensor),
        _packet(grid, 0.05, 0.10, first_end, second_end, face_volumes=(-0.5 * qx, qy, qz), dispersion=tensor),
    ]
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    initial = 0.3 + np.exp(-((x - 0.3) ** 2 + (y - 0.4) ** 2 + (z - 0.6) ** 2) / 0.1)
    options = dict(method=method, advection="upwind", maximum_time_step=0.025)
    reference = TransientTransportSolver(grid, **options).run(initial, packets)
    result = TransientTransportSolver(grid, backend="warp", device=device, **options).run(initial, packets)
    np.testing.assert_allclose(
        result.final_concentration, reference.final_concentration, atol=2.0e-9, rtol=2.0e-9
    )
    np.testing.assert_allclose(result.solute_masses[-1], reference.solute_masses[-1], atol=2.0e-10)
    np.testing.assert_array_equal(result.water_volumes[-1], reference.water_volumes[-1])
    np.testing.assert_array_equal(result.retained_masses[-1], reference.retained_masses[-1])
    _budget_closes(reference.budget, absolute=2.0e-10)
    _budget_closes(result.budget, absolute=2.0e-10)
