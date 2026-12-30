# SPDX-License-Identifier: AGPL-3.0-only
"""Compact physical controls for the signed-face switching policy."""

from time import perf_counter

import numpy as np
import warp as wp

from floodwarp import RectilinearGrid, as_local_grid, create_local_solver


def initial(case, grid):
    x = grid.centres[:, 0]
    if case == "smooth":
        return 1. + .01 * np.sin(.1 * x)
    if case == "pool":
        return 1. + .30 * (x < 40.)
    raise ValueError(case)


def run(grid, case, mode, device, *, cap=1., before_run=None):
    """Time a 10 s interval after warming then restoring the full state."""
    depth = initial(case, grid)
    if mode not in ("explicit", "pressure", "hydraulic", "measured"):
        raise ValueError(mode)
    options = dict(
        implicit_gravity=mode != "explicit",
        auto_switch=mode in ("measured", "hydraulic"),
        maximum_dt=cap,
        manning_n=.02,
    )
    if mode == "measured":
        if device == "rust:cpu":
            options["cpu_policy"] = mode
        elif device == "vulkan:0":
            options["switch_policy"] = mode
        else:
            raise ValueError("Time-based selection requires a native worker")
    native = device in ("vulkan:0", "rust:cpu")
    begin = perf_counter()
    solver = create_local_solver(grid, device=device, **options)
    try:
        solver.set_water_depth(depth)
        built = perf_counter()
        settings = solver.prepare() if native else {"device": wp.get_device(device).name}
        prepared = perf_counter()
        solver.run_device_loop(duration=.5)
        solver._restore_previous_state(0., 0)
        np.testing.assert_array_equal(solver.get_conservative_state()[:, 0], depth)
        assert not solver.cells.totals.numpy().any()
        warmed = perf_counter()
        if before_run is not None:
            before_run(case, mode)
        start = perf_counter()
        stats = solver.run_device_loop(duration=10.)
        if not native:
            wp.synchronize_device(solver.device)
        stop = perf_counter()
        q = solver.get_conservative_state().copy()
        budget = solver.cumulative_accounting()
        read = perf_counter()
        if (not np.isfinite(q).all() or q[:, 0].min() < 0. or solver.time != 10.
                or abs(budget["residual"]) >= 1.e-9
                or stats.get("pressure_max_residual_ratio", 0.)**2 > 1.01):
            raise ArithmeticError("Invalid hydraulic result on local grid")
        return q, dict(
            prepare=settings, stats=stats, wall=stop-start, budget=budget,
            construction_s=built-begin, prepare_s=prepared-built, warmup_s=warmed-prepared,
            read_s=read-stop, total_s=read-begin-(start-warmed),
        )
    finally:
        if native:
            solver.close()


def errors(q, ref):
    delta = q - ref
    return dict(max_error=abs(delta).max(axis=0).tolist(),
                rms=np.sqrt((delta**2).mean(axis=0)).tolist())


def compare(device, *, before_run=None, refine=False):
    grid = as_local_grid(RectilinearGrid.uniform(nx=128, ny=32, dx=1.))
    results, states = {}, {}
    for case in ("smooth", "pool"):
        modes = ["explicit", "pressure"]
        if device in ("vulkan:0", "rust:cpu"):
            modes.append("measured")
        else:
            modes.append("hydraulic")
        for mode in modes:
            key = case + "_" + mode
            q, info = run(grid, case, mode, device, before_run=before_run)
            states[key] = q
            results[key] = dict(info, **errors(q, states[case + "_explicit"]))
        if refine:
            for step in (.025, .0125):
                key = f"{case}_{step}"
                q, info = run(grid, case, "explicit", device, cap=step, before_run=before_run)
                states[key] = q
                results[key] = info
            for key in states:
                if key.startswith(case + "_"):
                    results[key]["vs_fine"] = errors(states[key], q)
    return results, states
