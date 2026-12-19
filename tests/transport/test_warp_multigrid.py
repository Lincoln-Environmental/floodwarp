"""Device diffusion solves, fixed reduction order and restart safeguards."""

import numpy as np
import pytest
import warp as wp
from scipy.fft import dctn, idctn

from floodwarp._transport_core.backend.warp_vector import WarpVectorOps
from floodwarp._transport_core.transport.warp_krylov import WarpFGMRESWorkspace
from floodwarp.transport import StructuredGrid3D, TransportProblem, TransportSolver


@pytest.mark.parametrize("size", [1, 31, 32, 33, 255, 256, 257, 65537])
def test_weighted_reduction_partial_warps_and_recursive_tail(device, size):
    # Integer products and sums here are exactly representable in FP64.
    # Every valid lane participates and the last cell contributes even at
    # the first element of a new warp, chunk or recursive reduction level.
    i = np.arange(size)
    left = i % 17 + 1
    right = i % 13 - 4
    weight = i % 5 + 1
    active = i % 7 != 2
    active[-1] = True
    reference = (left * right * weight)[active].sum()
    ops = WarpVectorOps(device=device, dtype=np.float64, size=size, reduction_dtype=np.float64)
    values = [wp.array(v, dtype=wp.float64, device=device) for v in (left, right, weight)]
    mask = wp.array(active, dtype=wp.int32, device=device)
    assert ops.dot(*values, mask) == reference


@pytest.mark.parametrize("size", [1, 257, 65537])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_column_matches_two_scalar_passes(device, size, dtype):
    rng = np.random.default_rng(912)
    mask = (np.arange(size) % 9 != 4).astype(np.int32)
    active = wp.array(mask, device=device)
    solver = WarpFGMRESWorkspace(size=size, dtype=dtype, active=active, device=device, restart=3)
    weights = wp.ones(size, dtype=wp.float64, device=device)
    work = rng.standard_normal(size).astype(dtype)
    solver.work.assign(work)
    reference = wp.array(work, device=device)
    solver.basis = []
    for _ in range(3):
        vector = rng.standard_normal(size)
        vector /= np.linalg.norm(vector)
        solver.basis.append(wp.array(vector.astype(dtype), device=device))

    def dot(other):
        return solver.vectors.dot(reference, other, weights, active)

    original = np.sqrt(dot(reference))
    column = np.zeros(3)
    for _ in range(2):
        for i, basis in enumerate(solver.basis):
            coefficient = dot(basis)
            column[i] += coefficient
            solver.vectors.axpy(basis, -coefficient, reference)
    final = np.sqrt(dot(reference))
    hessenberg = np.zeros((4, 3))
    observed = solver._orthogonalize(2, hessenberg)
    np.testing.assert_array_equal(observed, [original, final])
    np.testing.assert_array_equal(hessenberg[:3, 2], column)
    np.testing.assert_array_equal(solver.work.numpy(), reference.numpy())


@pytest.mark.parametrize("nx,ny", [(1, 9), (7, 1), (29, 23), (32, 16)])
def test_multigrid_restarts_and_changes_timestep(device, nx, ny):
    grid = StructuredGrid3D(nx, ny, 1, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1))
    initial = np.random.default_rng(164).uniform(0.1, 0.9, grid.shape)
    problem = TransportProblem(grid, 0.3, 0.0, 0.0, 0.0, dispersion=20.0)
    solver = TransportSolver(
        problem,
        backend="warp",
        device=device,
        method="backward_euler",
        advection="upwind",
        linear_preconditioner="warp_multigrid",
        linear_restart=4,
        maximum_time_step=0.5,
        linear_relative_tolerance=1.0e-11,
    )
    result = solver.run(initial, stop_time=1.125)
    assert (result.accepted_steps, result.rejected_steps) == (3, 0)
    assert result.linear_iterations > 4
    assert abs(result.budget.mass_error) < 1.0e-9 * result.budget.initial_mass
    assert result.final_concentration.min() >= 0.0
    y, x = np.indices((ny, nx))
    rate = 20.0 * (4.0 - 2 * np.cos(np.pi * x / nx) - 2 * np.cos(np.pi * y / ny))
    decay = (1.0 + 0.5 * rate) ** 2 * (1.0 + 0.125 * rate)
    expected = idctn(dctn(initial, norm="ortho") / decay, norm="ortho")
    np.testing.assert_allclose(result.final_concentration, expected, atol=1.0e-10, rtol=0.0)


def test_multigrid_scope_and_failed_trial(device):
    grid = StructuredGrid3D(17, 11, 1)
    problem = TransportProblem(grid, 1.0, 0.0, 0.0, 0.0, dispersion=8.0)
    options = {"method": "backward_euler", "advection": "upwind", "linear_preconditioner": "warp_multigrid"}
    with pytest.raises(ValueError, match="Warp backward_euler"):
        TransportSolver(problem, backend="numpy", **options)
    with pytest.raises(ValueError, match="Warp backward_euler"):
        TransportSolver(problem, backend="warp", device=device, linear_preconditioner="warp_multigrid")
    with pytest.raises(ValueError, match="zero face flow"):
        flow = TransportProblem(grid, 1.0, 0.2, 0.0, 0.0, dispersion=1.0, inflow_concentrations={"xmin": 1.0})
        TransportSolver(flow, backend="warp", device=device, **options)
    solver = TransportSolver(problem, backend="warp", device=device, **options)
    backend = solver.backend
    initial = np.random.default_rng(27).uniform(0.2, 1.0, grid.shape)
    backend.reset(initial)
    trial = backend.trial_step(1.0, method="backward_euler", advection="upwind", maximum_iterations=1)
    assert not trial["linear_converged"]
    np.testing.assert_array_equal(backend.accepted.numpy(), initial.ravel())


def test_multigrid_captured_cycle_sees_changed_rhs_and_dt(device):
    from floodwarp._transport_core.transport.warp_multigrid import WarpDiffusionCycle

    grid = StructuredGrid3D(33, 25, 1)
    problem = TransportProblem(grid, 1.0, 0.0, 0.0, 0.0, dispersion=6.0)
    dt = wp.ones(1, dtype=wp.float64, device=device)
    cycles = [WarpDiffusionCycle.from_problem(problem, dt, use_graph=flag) for flag in (False, True)]
    assert cycles[1].graph is not None
    rng = np.random.default_rng(88)
    for step in (1.0, 0.125):
        dt.assign(np.array([step]))
        source = wp.array(rng.standard_normal(grid.size), device=device)
        outputs = []
        for cycle in cycles:
            cycle.prepare(step)
            result = wp.empty_like(source)
            cycle.apply(source, result)
            outputs.append(result.numpy().copy())
        np.testing.assert_array_equal(*outputs)
