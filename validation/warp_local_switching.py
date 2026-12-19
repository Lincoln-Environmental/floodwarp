# SPDX-License-Identifier: AGPL-3.0-only
"""Time full default Hancock, whole-grid gravity switching and local subcycling."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from validation.warp_default import BASINS, basin, errors, raster, setup, weak_dam_depth

MODES = ("default", "global", "local")
CONNECTED = ("pulse", "front", "opening")
CASES = (*CONNECTED, "weak", "ritter", "stoker", "thacker", "outlet", "rain")


def build(case, mode, *, device, refine=1):
    """Identical initial/boundary data in all modes, including on refined grids."""
    if case not in CONNECTED:
        return setup(
            case,
            device=device,
            refine=refine,
            implicit=mode != "default",
            local_switching=False if mode == "global" else None,
        )
    options = {} if mode == "default" else {"implicit_gravity": True}
    if mode == "global":
        options["local_switching"] = False
    ny, nx = 128 * refine, 256 * refine
    j, i = np.indices((ny, nx))
    if case == "pulse":
        inputs = basin(256, 128, device=device, refine=refine)
        block = (abs(i // refine - 128) <= 4) & (abs(j // refine - 64) <= 4)
        inputs["depth"] += 0.08 * block
        model = raster(**inputs, **options)
        model.set_source_rates(rain=3e-5, infil=1e-5)
    else:
        depth = np.ones((ny, nx))
        if case == "front":
            depth[:, : nx // 2] += 0.08
        model = raster(
            depth=depth,
            bed=np.zeros_like(depth),
            dx=2.0 / refine,
            rough=0.0,
            device=device,
            **options,
        )
        if case == "opening":
            types = np.zeros((ny, nx + 1), dtype=int)
            types[ny // 4 : 3 * ny // 4, -1] = 2
            model.set_boundary_type_qx(boundary_type=types)
            x = (i + 0.5) / nx
            y = np.clip(2.0 * (j + 0.5) / ny - 0.5, 0.0, 1.0)
            model.set_momentum(
                hu=0.1 * np.sin(0.5 * np.pi * x) * np.sin(np.pi * y) ** 2, hv=0.0
            )
    return model, 16.0


def run(case, mode, *, device, refine=1, cpu_graph=False):
    start = perf_counter()
    model, duration = build(case, mode, device=device, refine=refine)
    loop_options = {"use_cpu_graph": True} if cpu_graph else {}
    report = model.run_device_loop(duration=duration, **loop_options)
    fields = np.stack((model.get_water_depth(), *model.get_momentum()))[None, ...]
    budget = model.cumulative_accounting()
    elapsed = perf_counter() - start
    if (
        model.method_name != "fv1_hancock"
        or not np.isfinite(fields).all()
        or fields[0, 0].min() < 0.0
        or abs(budget["residual"]) > 1e-9 * max(model.initial_volume, 1.0)
        or not np.isclose(model.time, duration)
    ):
        raise ArithmeticError(f"Invalid solve for {case} in mode {mode}")
    stats = {k: report[k] for k in ("steps", "rejected_cfl_trials", "cuda_graph")}
    stats.update(
        {k: v for k, v in report.items() if k.startswith(("pressure_", "local_"))}
    )
    stats.update(
        integration=model.integration,
        shape=[model.ny, model.nx],
        seconds=duration,
        water_residual_m3=budget["residual"],
        initial_volume_m3=model.initial_volume,
    )
    if case in ("front", "weak"):
        dx = 2.0 / refine
        x = (np.arange(model.nx) + 0.5 - model.nx / 2) * dx
        exact = weak_dam_depth(x, dx=dx, time=duration)
        stats["exact_depth_rmse_m"] = float(np.mean((fields[0, 0] - exact) ** 2) ** 0.5)
    return fields, stats, elapsed, report["loop_seconds"]


def compare(case, *, device, repeats=6, refine=1, modes=MODES, cpu_graph=False):
    """One warmup, then rotate the method run first in each timed group."""
    states, rows = {}, {}
    for trial in range(-1, repeats):
        first = max(trial, 0) % len(modes)
        for mode in modes[first:] + modes[:first]:
            state, stats, seconds, loop = run(
                case, mode, device=device, cpu_graph=cpu_graph
            )
            if trial == -1:
                states[mode] = state
                rows[mode] = dict(**stats, wall_s=[], loop_s=[])
            else:
                np.testing.assert_array_equal(states[mode], state)
                rows[mode]["wall_s"].append(seconds)
                rows[mode]["loop_s"].append(loop)
    if refine != 1:
        fine, *_ = run(
            case, "default", device=device, refine=refine, cpu_graph=cpu_graph
        )
    for mode, row in rows.items():
        row["median_s"] = median(row["wall_s"])
        row["speedup_vs_default"] = median(rows["default"]["wall_s"]) / row["median_s"]
        row["difference_vs_default"] = errors(states[mode], states["default"])
        if refine != 1:
            row["error_vs_fine"] = errors(states[mode], fine)
    return dict(
        case=case, device=device, cpu_graph=cpu_graph, refinement=refine, **rows
    )


if __name__ == "__main__":
    wp.init()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *BASINS), action="append")
    parser.add_argument(
        "--device", default="cuda:0" if wp.is_cuda_available() else "cpu"
    )
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--refine", type=int, default=1)
    parser.add_argument("--default-only", action="store_true")
    parser.add_argument("--cpu-graph", action="store_true")
    args = parser.parse_args()
    cases = args.case or CASES
    if args.cpu_graph and args.device != "cpu":
        parser.error("--cpu-graph requires --device cpu")
    if min(args.repeats, args.refine) < 1 or ("outlet" in cases and args.refine > 1):
        parser.error("Use positive counts and the native grid for the retained outlet")
    for case_name in cases:
        result = compare(
            case_name,
            device=args.device,
            repeats=args.repeats,
            refine=args.refine,
            modes=("default",) if args.default_only else MODES,
            cpu_graph=args.cpu_graph,
        )
        print(json.dumps(result), flush=True)
