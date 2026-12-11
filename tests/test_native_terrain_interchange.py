"""An installed FloodWarp can consume explicit native terrain without RW imports."""

import numpy as np
import pytest
from floodwarp.transport import TerrainGrid3D, TransportProblem, import_transport_grid


def test_foreign_terrain_payload_retains_physical_geometry_and_tensor_flux():
    surface = np.array([[0.0, 0.2], [-0.1, 0.1]])
    sides = np.empty((2, 2, 4))
    sides[:] = [-0.1, 0.1, 0.05, -0.05]
    source = TerrainGrid3D(
        2,
        2,
        2,
        x_faces=[0.0, 1.0, 2.0],
        y_faces=[0.0, 1.0, 2.0],
        z_faces=[-1.0, -0.4, 0.0],
        surface_elevation=surface,
        side_height=sides,
        elevation_datum=1234.5,
    )
    payload = source.transport_payload()
    grid = import_transport_grid(payload)
    assert type(grid) is TerrainGrid3D
    assert grid.elevation_datum == 1234.5
    payload["fields"]["surface_elevation"][:] = 42.0
    np.testing.assert_array_equal(grid.surface_elevation, surface)
    centres, area_vectors = grid.physical_face_geometry()
    gradient = np.array([0.2, -0.1, 0.3])
    concentration = 2.0 + grid.physical_cell_centres() @ gradient
    topology = TransportProblem(grid, grid.cell_volumes, 0.0, 0.0, 0.0)
    boundary = {}
    for name, indices in topology._side_face_indices.items():
        boundary[name] = 2.0 + centres[indices] @ gradient
    dispersion = np.array(
        [[0.03, 0.004, 0.002], [0.004, 0.02, -0.001], [0.002, -0.001, 0.01]]
    )
    problem = TransportProblem(
        grid,
        grid.cell_volumes,
        0.0,
        0.0,
        0.0,
        dispersion=dispersion,
        dispersion_boundaries=boundary,
    )
    flux = problem.dispersion_offset.copy()
    for face in range(problem.n_faces):
        start, end = problem.dispersion_indptr[face : face + 2]
        flux[face] += np.dot(
            problem.dispersion_data[start:end],
            concentration[problem.dispersion_indices[start:end]],
        )
    np.testing.assert_allclose(
        flux, -area_vectors @ dispersion @ gradient, rtol=0.0, atol=3.0e-16
    )
    malformed = source.transport_payload()
    malformed["kind"] = "structured_grid3d"
    with pytest.raises(ValueError, match="fields do not match"):
        import_transport_grid(malformed)
