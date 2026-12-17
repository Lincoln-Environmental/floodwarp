"""Compare matched uniform and graded Hancock runs after Warp compilation."""
from argparse import ArgumentParser
from statistics import median

import numpy as np
import warp as wp
from floodwarp import create_overland_solver


def measure(n, steps, repeats, device, graded):
    x = np.linspace(-1., 1., n)
    width = 1. + .35 * x if graded else 1.
    dt = 1. / 128.
    solver = create_overland_solver(
        nx=n, ny=n, dx=width, dy=width, device=device, solver_method="hancock",
        explicit_minimum_dt=0., explicit_maximum_dt=dt, manning_n=.025,
        bed_elevation=0., active_mask=np.ones((n, n), bool))
    solver.set_water_depth(depth=.25 + .03*np.exp(-10.*(x[:, None]**2+x**2)))
    solver.run_device_loop(duration=4*dt)
    wp.synchronize_device(device)
    samples = []
    for _ in range(repeats):
        stats = solver.run_device_loop(duration=steps*dt)
        # loop_seconds includes the final device sync and excludes graph capture.
        if stats["steps"] != steps:
            raise RuntimeError("CFL reduced the requested step")
        samples.append(stats["loop_seconds"])
    budget = solver.cumulative_accounting()
    if abs(budget["residual"]) > 1.e-10*solver.initial_volume:
        raise ArithmeticError(budget)
    return dict(device=device, graded=graded, cells=n*n, steps=steps,
                cuda_graph=stats["cuda_graph"], host_syncs=stats["host_state_syncs"],
                median_seconds=median(samples), cell_steps_s=n*n*steps/median(samples),
                volume_error_m3=budget["residual"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    for graded in (False, True):
        print(measure(args.size, args.steps, args.repeats, args.device, graded))
