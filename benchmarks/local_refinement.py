"""Time local mesh stepping after compilation, including solute and water receipts."""
from argparse import ArgumentParser
from dataclasses import replace
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp import DEFAULT_LOCAL_ADVECTION, GridBuilder, create_local_solver


def model(grid, x, n, device, solver_method="fv1", advection=DEFAULT_LOCAL_ADVECTION):
    solver = create_local_solver(grid, solver_method=solver_method, device=device)
    solver.set_water_depth(.25+.02*np.sin(2.*np.pi*x/n))
    solver.set_source_rates(rain=.0001, infil=.00005)
    tracer = solver.create_solute_transport(.25+x/n, advection=advection)
    return solver, tracer, lambda: solver.step_with_receipt(fixed_dt=1./128.)


def steady_model(grid, x, n, device, solver_method, advection):
    # Constant depth with a 1 m/s eastward velocity.
    solver = create_local_solver(grid, solver_method=solver_method, manning_n=0.,
                                 boundaries={"west": .01, "east": "free"}, device=device)
    solver.set_water_depth(.01)
    solver.set_momentum(hu=.01, hv=0.)
    water = solver.step_with_receipt(fixed_dt=.025)
    np.testing.assert_allclose(water.water_start.numpy(), water.water_end.numpy(), rtol=1.e-12, atol=0.)
    tracer = solver.create_solute_transport(.25+x/n, advection=advection)
    return solver, tracer, lambda: replace(water, start_time_s=tracer.time_s)


def measure(method, n, steps, device, solver_method="fv1",
            advection=DEFAULT_LOCAL_ADVECTION, tracer_only=False):
    b = GridBuilder(extent=(0., 0., n, n), base_size=1.)
    b.refine_points([(.39*n, .54*n)], cell_size=.25, radius=.075*n)
    grid = b.build(method=method, block_size=4)
    x = grid.centres[:, 0]
    build = steady_model if tracer_only else model
    solver, tracer, step = build(grid, x, n, device, solver_method, advection)
    for _ in range(3):
        tracer.advance(step(), inflow=1.)
    wp.synchronize_device(device)
    start = perf_counter()
    error = 0.
    iterations = 0
    for _ in range(steps):
        budget = tracer.advance(step(), inflow=1.)
        iterations += budget["iterations"]
        error = max(error, abs(budget["mass_error"]))
    wp.synchronize_device(device)
    elapsed = perf_counter()-start
    mode = "tracer" if tracer_only else "coupled"
    print(f"{method:8} {mode:7} {advection:6} {solver.graph.n:7} cells, {solver.graph.m:7} internal faces, "
          f"{1.e3*elapsed/steps:.4g} ms/step, {solver.graph.n*steps/elapsed:.5g} cells/s, "
          f"{iterations/steps:g} iterations/step, max mass error {error:.4g}")
    if not np.isfinite(error) or error > 1.e-10*max(1., budget["inventory"]):
        raise ArithmeticError("Check transport budget")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--solver", choices=["hancock", "fv2", "fv1_muscl_euler", "fv1"],
                        default="fv1")
    parser.add_argument("--advection", choices=["muscl", "upwind"], default=DEFAULT_LOCAL_ADVECTION,
                        help="Tracer advection (default: %(default)s)")
    parser.add_argument("--tracer-only", action="store_true",
                        help="Replay steady transfers, excluding the water solve from timing")
    args = parser.parse_args()
    if args.size is None:
        args.size = 20 if args.device == "cpu" else 64
    if min(args.size, args.steps) < 1:
        parser.error("size and steps must be positive")
    for method in ("blocks", "quadtree"):
        measure(method, args.size, args.steps, args.device, args.solver, args.advection, args.tracer_only)
