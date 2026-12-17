"""Compare matched uniform and graded surface runs after Warp compilation."""
from argparse import ArgumentParser
from statistics import median

import numpy as np
import warp as wp
from floodwarp import create_overland_solver


def measure(n, steps, repeats, device, graded, method="hancock"):
    x = np.linspace(-1., 1., n)
    width = 1. + .35 * x if graded else 1.
    dt = 1. / 128.
    options = {"execution_mode": "sparse"} if method == "fv1" else {}
    solver = create_overland_solver(
        nx=n, ny=n, dx=width, dy=width, device=device, solver_method=method,
        explicit_minimum_dt=1.e-8, explicit_maximum_dt=dt, manning_n=np.full((n, n), .025),
        bed_elevation=np.zeros((n, n)), active_mask=np.ones((n, n), bool), **options)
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
    if method == "li":
        from floodwarp.diagnostics import compute_diagnostics
        defect = compute_diagnostics(solver)["mass_balance_residual"]
        graph = stats["execution"] == "conditional_cuda"
        syncs = stats["sync_count"]
    else:
        defect = solver.cumulative_accounting()["residual"]
        graph, syncs = stats["cuda_graph"], stats["host_state_syncs"]
    if abs(defect) > 1.e-10*solver.initial_volume:
        raise ArithmeticError(defect)
    return dict(device=device, method=method, graded=graded, cells=n*n, steps=steps,
                cuda_graph=graph, host_syncs=syncs,
                median_seconds=median(samples), cell_steps_s=n*n*steps/median(samples),
                volume_error_m3=defect)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("fv1", "hancock", "li"), default="hancock")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.size is None:
        args.size = 20 if args.device == "cpu" else 512
    for graded in (False, True):
        print(measure(args.size, args.steps, args.repeats, args.device, graded, args.method))
