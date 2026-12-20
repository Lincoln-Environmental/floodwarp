# SPDX-License-Identifier: AGPL-3.0-only
"""Time local Hancock through a river flood and a second shower without resets."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import warp as wp

from . import floodplain_six_weeks as flood
from ._cpu_timing import affinity, measure
from .floodplain_crest import CASE, _forcing, differences


def hydrograph(table):
    """Compress the supplied forcing into one hour, retaining the peak rates."""
    base = table[0, 2]
    peak, rain = table[np.argmax(table[:, 3]), 2:]
    shower = table[table[:, 1] == 102 * flood.HOUR, 3].item()
    return (
        ("base", 900, base, 0.0),
        ("crest", 120, peak, rain),
        ("high_river", 240, peak, 0.0),
        ("recession", 360, base, 0.0),
        ("after_flood", 900, base, 0.0),
        ("shower", 60, base, shower),
        ("draining", 120, base, 0.0),
        ("after_shower", 900, base, 0.0),
    )


def benchmark(case, phases, method, device, directory, identity):
    s = case.solver(device, integration=method)
    start = s.get_conservative_state()
    # Compile both schedules, then restore every conservative field and
    # accumulator. Rebuilding lists and switching stay inside the clock.
    for _, _, q, rain in phases[:2]:
        _forcing(s, case, (0, 0, q, rain))
        s.run_device_loop(duration=8.0, sparse=method == "explicit" and rain == 0)
        s._restore_previous_state(0.0, 0)
    if (
        not np.array_equal(start, s.get_conservative_state())
        or s.cells.totals.numpy().any()
    ):
        raise ArithmeticError("Warm-up changed the initial state")
    key = hashlib.sha256(
        identity.encode() + start.tobytes() + json.dumps(phases).encode()
    ).hexdigest()
    report = {
        "method": method,
        "device": device,
        "device_name": wp.get_device(s.device).name,
        "affinity": affinity(),
        "warp": wp.__version__,
        "python": platform.python_version(),
        "inputs": identity,
        "trial_sha256": key,
        "cells": case.grid.n,
        "intervals": [],
    }
    area = case.grid.areas.sum()
    inflow = rainfall = elapsed = 0.0
    for name, seconds, q, rain in phases:
        _forcing(s, case, (0, 0, q, rain))

        def advance(seconds=seconds, rain=rain):
            stats = s.run_device_loop(
                duration=seconds, sparse=method == "explicit" and rain == 0
            )
            wp.synchronize_device(s.device)
            return stats

        stats, timing = measure(advance)
        elapsed += seconds
        inflow += seconds * q
        rainfall += seconds * rain * area / 3.6e6
        state, budget = s.get_conservative_state(), s.cumulative_accounting()
        if (
            s.time != elapsed
            or state[:, 0].min() < 0
            or not np.isfinite(state).all()
            or not np.isfinite(list(budget.values())).all()
            or abs(budget["residual"]) > 1.0e-4
            or not np.allclose(
                [budget["boundary_inflow"], budget["rain"]],
                [inflow, rainfall],
                rtol=1.0e-8,
                atol=1.0e-6,
            )
        ):
            raise ArithmeticError(f"State or budget error after {name}")
        path = directory / f"explicit_{name}.npz"
        if method == "explicit":
            np.savez(path, q=state, key=key)
            ref = state
        else:
            with np.load(path, allow_pickle=False) as stored:
                if str(stored["key"]) != key:
                    raise ValueError(
                        "Different grid, state or forcing for the reference"
                    )
                ref = stored["q"]
        report["intervals"].append(
            {
                "phase": name,
                "end_s": elapsed,
                "inflow_m3_s": q,
                "rain_mm_h": rain,
                **stats,
                "timing": timing,
                "water_m3": budget,
                "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                "peak_depth_m": float(state[:, 0].max()),
                "wet_cells": int(np.count_nonzero(state[:, 0] > 0)),
                **differences(case, state, ref),
            }
        )
        print(method, name, round(timing["wall_s"], 3), stats, flush=True)
    report["wall_s"] = sum(i["timing"]["wall_s"] for i in report["intervals"])
    (directory / f"{method}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/floodplain_switching")
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("explicit", "auto", "packed"),
        default=("explicit", "auto"),
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    case, table = flood.read_case(CASE)
    results = {}
    for method in args.methods:
        results[method] = benchmark(
            case,
            hydrograph(table),
            method,
            args.device,
            args.output,
            flood.input_id(CASE),
        )
    for method, report in results.items():
        wall = report["wall_s"]
        times = [i["timing"] for i in report["intervals"]]
        fields = [f"{method} {wall:.3f} s"]
        if "explicit" in results:
            fields.append(f"{results['explicit']['wall_s'] / wall:.2f}x vs explicit")
        for key in ("thread_runqueue_s", "core_steal_s", "cgroup_throttles"):
            if all(key in t for t in times):
                fields.append(f"{key}={sum(t[key] for t in times):.3f}")
        print(", ".join(fields))


if __name__ == "__main__":
    main()
