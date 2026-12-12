"""Coarse wet channel with dry banks, a stage inlet, rainfall and Green-Ampt."""

import json
from time import perf_counter
import resource

import numpy as np
import warp as wp

from floodwarp.local_inertial_adjoint import LocalInertialLinearization, Observation
from floodwarp.local_inertial_solver import LocalInertialSolver


def channel(ny, nx, delta=0.):
    y, x = np.indices((ny, nx))
    wet = np.abs(y - ny//2) <= ny//8
    bed = .0007 * (nx - x) + np.where(wet, 0., .6)
    depth = np.where(wet, .32 + .004*np.sin(.3*x + .2*y), 0.)
    direction = .004*np.cos(.3*x + .21*y)
    roughness = .032 + .001*np.sin(.17*x + .12*y) + delta*direction
    solver = LocalInertialSolver(ny, nx, 1., 1., bed, roughness, np.ones_like(wet),
                                 maximum_dt=.04, device="cpu", infiltration_method="green_ampt",
                                 infiltration_ks_m_per_s=1.e-5, infiltration_psi_f_m=.16,
                                 infiltration_delta_theta=.32)
    solver.set_water_depth(depth)
    solver.set_source_rates(rain=np.full_like(depth, 2.e-5))
    bx = solver.boundary_type_qx.numpy().copy()
    bx[wet[:, 0], 0] = 3
    bx[wet[:, -1], -1] = 2
    solver.set_boundary_type_qx(bx)
    solver.set_boundary_stage_qx(np.full_like(bx, .0007*nx + .355, dtype=float))
    return solver, direction


def measure(ny, nx, duration=2., checkpoints=6):
    node = ny//2 * nx + 1
    rows = [Observation(duration, [node])]
    start = perf_counter()
    solver, direction = channel(ny, nx)
    build = perf_counter() - start
    start = perf_counter()
    while solver.simulation_time < duration:
        solver.step(remaining_time=duration-solver.simulation_time)
    forward = perf_counter() - start
    solver, _ = channel(ny, nx)
    start = perf_counter()
    path = LocalInertialLinearization(solver, rows, checkpoint_budget=checkpoints)
    setup = perf_counter() - start
    start = perf_counter()
    grad = path.vjp([1.], fields=["manning_n"])["manning_n"]
    reverse = perf_counter() - start
    start = perf_counter()
    tangent = path.jvp({"manning_n": direction})[0]
    jvp = perf_counter() - start
    np.testing.assert_allclose(tangent, np.sum(grad*direction), rtol=1.e-10, atol=1.e-14)
    np.testing.assert_array_equal(path.replay(), path.predictions)
    values = []
    eps = 1.e-4
    for delta in (-eps, eps):
        s, _ = channel(ny, nx, delta)
        while s.simulation_time < duration:
            s.step(remaining_time=duration-s.simulation_time)
        values.append(s.water_depth.numpy().ravel()[node])
    fd = (values[1] - values[0]) / (2*eps)
    return dict(cells=nx*ny, parameters=nx*ny, build_s=build, forward_s=forward, setup_s=setup,
                jvp_s=jvp, vjp_s=reverse, forward_and_gradient_s=setup+reverse, ratio=reverse/forward,
                tangent=float(tangent), fd=float(fd), relative_error=float(abs(tangent-fd)/abs(fd)),
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **path.diagnostics)


if __name__ == "__main__":
    measure(8, 24, .15, 2)
    for size in ((32, 128), (64, 256)):
        print(json.dumps(measure(*size)), flush=True)
