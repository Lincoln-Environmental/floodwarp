"""Check the dry-bed Ritter fan and tracer conservation across split faces."""
import argparse

import numpy as np

from floodwarp import DEFAULT_LOCAL_ADVECTION, GridBuilder, create_local_solver


def run(method, n, device="cpu", solver_method="fv1", advection=DEFAULT_LOCAL_ADVECTION):
    builder = GridBuilder(extent=(-10., 0., 10., 2.), base_size=20/n)
    builder.refine_lines([[(0., 0.), (0., 2.)]], cell_size=10/n, buffer=.7)
    grid = builder.build(method=method, block_size=2)
    x = grid.centres[:, 0]
    water = create_local_solver(grid, solver_method=solver_method, manning_n=0., device=device)
    water.set_water_depth(x < 0.)
    report = water.run_device_loop(duration=1.)
    exact = np.clip((2.-x/np.sqrt(9.81))/3., 0., 1.)**2
    error = abs(water.get_water_depth()-exact) @ grid.areas/grid.areas.sum()
    assert abs(water.cumulative_accounting()["residual"]) < 1.e-10

    # Release a tracer into the moving water at t = 1 s.
    initial = (abs(x) < 1.).astype(float)
    tracer = water.create_solute_transport(initial, advection=advection)
    mass = (initial*water.get_water_depth()) @ grid.areas
    for _ in range(8):
        receipt = water.step_with_receipt(remaining_time=.05)
        budget = tracer.advance(receipt)
    mass_error = abs(budget["inventory"]-mass)
    assert mass_error < 1.e-9
    print(f"{method:8} {grid.n:5d} leaves, {report['steps']:3d} steps, "
          f"mean depth error {error:.6g} m, tracer budget error {mass_error:.3g}")
    return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--solver", choices=["hancock", "fv2", "fv1_muscl_euler", "fv1"],
                        default="fv1")
    parser.add_argument("--advection", choices=["muscl", "upwind"], default=DEFAULT_LOCAL_ADVECTION,
                        help="Tracer advection (default: %(default)s)")
    args = parser.parse_args()
    for method in ("blocks", "quadtree"):
        errors = [run(method, n, args.device, args.solver, args.advection) for n in (40, 80, 160)]
        assert errors[0] > errors[1] > errors[2] and errors[2] < .006
