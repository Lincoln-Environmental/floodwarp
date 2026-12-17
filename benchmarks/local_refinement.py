"""Time local mesh stepping after compilation, including solute and water receipts."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp import GridBuilder, create_local_solver


def model(grid, x, n, device, solver_method="fv1", advection="upwind"):
    solver = create_local_solver(grid, solver_method=solver_method, device=device)
    solver.set_water_depth(.25+.02*np.sin(2.*np.pi*x/n))
    solver.set_source_rates(rain=.0001, infil=.00005)
    tracer = solver.create_solute_transport(.25+x/n, advection=advection)
    return solver, tracer, lambda: solver.step_with_receipt(fixed_dt=1./128.)


def measure(method, n, steps, device, solver_method="fv1", advection="upwind"):
    b = GridBuilder(extent=(0., 0., n, n), base_size=1.)
    b.refine_points([(.39*n, .54*n)], cell_size=.25, radius=.075*n)
    grid = b.build(method=method, block_size=4)
    x = grid.centres[:, 0]
    solver, tracer, step = model(grid, x, n, device, solver_method, advection)
    for _ in range(3):
        tracer.advance(step(), inflow=1.)
    wp.synchronize_device(device)
    start = perf_counter()
    error = 0.
    for _ in range(steps):
        budget = tracer.advance(step(), inflow=1.)
        error = max(error, abs(budget["mass_error"]))
    wp.synchronize_device(device)
    elapsed = perf_counter()-start
    print(f"{method:8} {advection:6} {solver.graph.n:7} cells, {solver.graph.m:7} internal faces, "
          f"{1.e3*elapsed/steps:.4g} ms/step, {solver.graph.n*steps/elapsed:.5g} cells/s, "
          f"max mass error {error:.4g}")
    if not np.isfinite(error) or error > 1.e-10*max(1., budget["inventory"]):
        raise ArithmeticError("Check transport budget")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--solver", choices=["hancock", "fv2", "fv1_muscl_euler", "fv1"],
                        default="fv1")
    parser.add_argument("--advection", choices=["upwind", "muscl"], default="upwind")
    args = parser.parse_args()
    if min(args.size, args.steps) < 1:
        parser.error("size and steps must be positive")
    for method in ("blocks", "quadtree"):
        measure(method, args.size, args.steps, args.device, args.solver, args.advection)
