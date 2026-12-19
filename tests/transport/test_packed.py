"""Stationary transport verification, independent of preconditioner convergence."""

import numpy as np
import pytest
from scipy.fft import dctn, idctn

from floodwarp.transport import PrecisionPolicy, StructuredGrid3D, TransportProblem, TransportSolver


def _solve(problem, initial, *, backend="warp", preconditioner="packed"):
    solver = TransportSolver(
        problem, backend=backend, device="cpu", method="backward_euler", advection="upwind",
        linear_preconditioner=preconditioner, maximum_time_step=0.5, linear_relative_tolerance=1e-11,
    )
    result = solver.run(initial, stop_time=1.125)
    assert (result.accepted_steps, result.rejected_steps) == (3, 0)
    np.testing.assert_array_equal(result.step_times, [0, 0.5, 1.0, 1.125])
    assert result.final_concentration.min() >= 0.0
    assert abs(result.budget.mass_error) < 1e-9 * result.budget.initial_mass
    return result


@pytest.mark.parametrize("nx,ny", [(1, 7), (9, 1), (31, 19), (16, 16)])
def test_closed_diffusion_exact_discrete_solution_and_dt_change(nx, ny):
    grid = StructuredGrid3D(nx, ny, 1, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1))
    initial = np.random.default_rng(815).uniform(0.25, 1.25, grid.shape)
    diffusivity = 8.0
    problem = TransportProblem(grid, 0.3, 0.0, 0.0, 0.0, dispersion=diffusivity)
    result = _solve(problem, initial)
    # Neumann eigenvalues of the *discrete* unit cell operator. Include the
    # short final step to catch reuse of a stale coarse matrix on a retry.
    y, x = np.indices((ny, nx))
    rate = diffusivity * (4.0 - 2 * np.cos(np.pi * x / nx) - 2 * np.cos(np.pi * y / ny))
    expected = idctn(dctn(initial, norm="ortho") / (1 + 0.5 * rate)**2 / (1 + 0.125 * rate), norm="ortho")
    np.testing.assert_allclose(result.final_concentration, expected, atol=1e-10, rtol=0)


def test_nonuniform_flow_sources_and_dispersion_against_numpy():
    grid = StructuredGrid3D(13, 7, 1, x_faces=np.arange(14)**1.2, y_faces=np.arange(8)**1.1)
    _, y, x = np.indices(grid.shape)
    problem = TransportProblem(
        grid, (0.3 + 0.01 * y) * grid.cell_volumes, 0.1, 0.0, 0.0,
        inflow_concentrations={"xmin": 0.25}, dispersion_boundaries={"ymax": 1.0},
        dispersion=np.where(x < 9, 0.1, 8.0), injection_rate=0.02, extraction_rate=0.02,
        injection_concentration=1.5,
    )
    initial = np.where(x < 4, 0.25, 0.75)
    expected = _solve(problem, initial, backend="numpy", preconditioner="diagonal")
    actual = _solve(problem, initial)
    np.testing.assert_allclose(actual.final_concentration, expected.final_concentration, atol=1e-10, rtol=0)


def test_packed_scope_and_default():
    grid = StructuredGrid3D(3, 2, 1)
    problem = TransportProblem(grid, 1., 0., 0., 0.)
    assert not TransportSolver(problem, backend="warp").backend.packed_enabled
    with pytest.raises(ValueError, match="linear_preconditioner"):
        TransportSolver(problem, linear_preconditioner="typo")
    with pytest.raises(ValueError, match="backward_euler"):
        TransportSolver(problem, backend="warp", linear_preconditioner="packed")
    options = dict(backend="warp", method="backward_euler", advection="upwind")
    solver = TransportSolver(problem, **options)
    solver.run(0.2, stop_time=0.1)
    assert solver.backend._packed is None  # storage only
    for domain, kwargs in [
        (StructuredGrid3D(2, 2, 2), {}),
        (StructuredGrid3D(3, 1, 1, active=np.array([[[True, True, False]]])), {}),
        (grid, dict(precision_policy=PrecisionPolicy(storage_dtype=np.float32))),
        (grid, dict(dispersion=np.broadcast_to(
            [[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]], grid.shape + (3, 3),
        ))),
    ]:
        kwargs.setdefault("dispersion", 1.0)
        solver = TransportSolver(TransportProblem(domain, 1., 0., 0., 0., **kwargs), **options)
        solver.run(0.25, stop_time=0.125)
        assert solver.backend._packed is not None


def test_advection_without_interior_dispersion_uses_donor_links():
    grid = StructuredGrid3D(13, 7, 1)
    problem = TransportProblem(grid, 1., 0.1, 0., 0., inflow_concentrations={"xmin": 0.25})
    options = dict(backend="warp", method="backward_euler", advection="upwind", linear_relative_tolerance=1.e-11)
    solver = TransportSolver(problem, **options)
    baseline = TransportSolver(problem, linear_preconditioner="diagonal", **options).run(0.5, stop_time=1.)
    candidate = solver.run(0.5, stop_time=1.)
    assert solver.backend._packed is not None
    np.testing.assert_allclose(candidate.final_concentration, baseline.final_concentration, atol=1.e-10, rtol=0)


def test_packed_odd_grid_operators_equal_galerkin_projection():
    """Check each level directly. FGMRES can mask a wrong preconditioner."""
    nx, ny = 7, 5
    grid = StructuredGrid3D(nx, ny, 1, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1))
    _, y, x = np.indices(grid.shape)
    problem = TransportProblem(
        grid, 0.2 + 0.03 * y, 0., 0., 0., dispersion=0.4 + x,
        dispersion_boundaries={"xmax": 0.5}, injection_rate=0.02, extraction_rate=0.02,
    )
    solver = TransportSolver(
        problem, backend="warp", method="backward_euler", advection="upwind", linear_preconditioner="packed",
    )
    cycle = solver.backend._packed
    dt = 0.125
    cycle.prepare(dt)
    # Assemble the integrated fine operator independently from face fluxes.
    exact = np.diag(problem.water_volume + dt * problem.extraction_rate)
    for face, (left, right) in enumerate(zip(problem.left, problem.right, strict=True)):
        row = slice(*problem.dispersion_indptr[face:face + 2])
        cells = problem.dispersion_indices[row]
        if left >= 0:
            exact[left, cells] += dt * problem.dispersion_data[row]
        if right >= 0:
            exact[right, cells] -= dt * problem.dispersion_data[row]
    for level, width in enumerate(cycle.widths):
        start, stop = cycle.offsets[level:level + 2]
        packed = np.diag(cycle.diagonal[start:stop])
        for step, weights in ((1, cycle.east), (width, cycle.north)):
            for i in range(stop - start - step):
                packed[i, i + step] -= dt * weights[start + i]
                packed[i + step, i] -= dt * weights[start + i]
        np.testing.assert_allclose(packed, exact, rtol=1e-13, atol=1e-14)
        rows, cols = np.divmod(np.arange(len(exact)), width)
        parent = (rows // 2) * ((width + 1) // 2) + cols // 2
        prolongation = np.eye(parent.max() + 1)[parent]
        exact = prolongation.T @ exact @ prolongation
