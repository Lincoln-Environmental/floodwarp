# SPDX-License-Identifier: AGPL-3.0-only
"""Project the six-week driver from historical CUDA costs or three timed samples.

The default is a sensitivity model for the archived RTX 4070 Ti SUPER.
See validation/warp_efficiency_review/LEAF_GPU.md for assumptions and limits.
No Warp installation is needed to reproduce the historical estimate.
"""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "validation" / "warp_efficiency_review"
CASE = ROOT / "examples" / "six_week_flood"
METHODS = ("explicit", "subcycled", "packed", "diagonal")
PHASES = ("base", "minor", "crest")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical_rates():
    """Microseconds per accepted raster step from synchronised FP64 loops."""
    path = ROOT / "validation" / "hancock_long_storm_review" / "event_summary.csv"
    with path.open(newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["method"] == "hancock"]

    def rate(group, cells, mode="dense", storm=None):
        return median(
            1.0e6 * float(r["loop_s"]) / int(r["steps"])
            for r in rows
            if r["group"] == group
            and int(r["cells"]) == cells
            and r["mode"] == mode
            and (storm is None or r["storm"] == storm)
        )

    wet = {
        384: rate("primary", 384),
        38_400: rate("refinement", 38_400, "tiles"),
        250_000: rate("large", 250_000, storm="moderate"),
        500_000: rate("large", 500_000, storm="moderate"),
    }
    # The plain is almost dry at baseflow. The fast region includes the
    # wetted channel. Scale the variable work only, preserving the floor.
    floor = wet[384]
    slow = rate("moving", 250_000)
    fast = rate("large", 250_000, storm="spatial")
    return wet, tuple((x - floor) / (wet[250_000] - floor) for x in (slow, fast))


def interpolate(rates, cells):
    for a, b in pairwise(sorted(rates)):
        if a <= cells <= b:
            return rates[a] + (rates[b] - rates[a]) * (cells - a) / (b - a)
    raise ValueError("Work size outside the historical interpolation range")


def _compact_only(stats):
    # Automatic mode retains the two-rate and pressure workspaces even
    # when all accepted steps used just the compact explicit list.
    schedules = stats.get("schedules", [])
    if len(schedules) > 1:
        raise ValueError("A mixed interval needs per-schedule work counts")
    return bool(schedules) and schedules[0]["mode"] == "compact"


def extra_kernels(stats):
    """Additional launches beyond one Hancock pass on each advancing region."""
    if _compact_only(stats):
        return 0
    fast = stats.get("substeps", 0)
    extra = 8 * stats["steps"] + 4 * fast if fast else 0
    if "pressure_rows" in stats:
        # Three two-kernel reductions, direction, convergence check,
        # coarsest diagonal and four transfers/sweeps per finer level.
        if not 256 < stats["pressure_rows"] <= 256**2:
            raise ValueError("Pressure reduction depth differs from this model")
        transfers = stats["pressure_levels"] - 1
        extra += (9 + 4 * transfers) * stats["pressure_iterations"]
        extra += 2 * transfers * stats["pressure_solves"]
        extra += 10 * (fast or stats["steps"])
    return extra


def model(intervals, base, rates, total, layout, kernel_us):
    wet, (slow_factor, fast_factor) = rates
    floor = wet[384]

    def step(cells, factor=1.0):
        return floor + layout * factor * (interpolate(wet, cells) - floor)

    us = 0.0
    for stats in intervals:
        short = 0 if _compact_only(stats) else stats.get("subcycle_cells", 0)
        if short:
            us += stats["steps"] * step(total - short, slow_factor if base else 1)
            us += stats["substeps"] * step(short, fast_factor if base else 1)
        else:
            us += stats["steps"] * step(stats.get("active_cells", total))
        us += extra_kernels(stats) * kernel_us
    return us / 1.0e6


def schedule(table, minor_tail_h, flood_tail_h):
    """Price 15-minute forcing bins once each, including any recession."""
    base = float(table[0]["inflow_m3_s"])
    minor_until = flood_until = 0
    bins, saves = Counter(), Counter()
    for i, row in enumerate(table):
        end = int(row["end_s"])
        if int(row["start_s"]) != 900 * i or end != 900 * (i + 1):
            raise ValueError("Expected contiguous 900 s forcing intervals")
        if float(row["inflow_m3_s"]) > base:
            flood_until = end + flood_tail_h * 3600
        elif float(row["rain_mm_h"]) > 0:
            minor_until = end + minor_tail_h * 3600
        phase = (
            "crest" if end <= flood_until else "minor" if end <= minor_until else "base"
        )
        bins[phase] += 1
        if end % 3600 == 0:
            saved = (
                "crest"
                if phase != "base"
                else "post"
                if minor_until or flood_until
                else "dry"
            )
            saves[saved] += 1
    return bins, saves


def measured(directory, identity, forcing):
    """Replace all three model costs with synchronised local solver timings."""
    methods = METHODS + ("auto",)
    samples = {m: {} for m in methods if (directory / f"{m}.json").exists()}
    if "explicit" not in samples:
        raise ValueError("Expected explicit reference samples")
    devices = set()
    for phase, record in zip(PHASES, forcing, strict=True):
        folder = directory if phase == "crest" else directory / phase
        starts = set()
        for method, times in samples.items():
            path = folder / f"{method}.json"
            if not path.exists():
                raise ValueError(f"Missing {phase} sample for {method}")
            run = read_json(path)
            starts.add(run["initial_q_sha256"])
            devices.add((run["device"], run.get("device_name", "")))
            if (
                run["inputs"] != identity
                or run["method"] != method
                or not math.isclose(sum(i["duration_s"] for i in run["intervals"]), 900)
                or not math.isclose(run["inflow_m3_s"], float(record["inflow_m3_s"]))
                or not math.isclose(run["rain_mm_h"], float(record["rain_mm_h"]))
                or not math.isfinite(run["wall_s"])
                or run["wall_s"] <= 0
            ):
                raise ValueError(f"Inconsistent {phase} sample for {method}")
            times[phase] = run["wall_s"]
        if len(starts) != 1:
            raise ValueError(f"Different initial states for {phase}")
    if len(devices) != 1:
        raise ValueError("Measurements must be from one device")
    return samples, " ".join(devices.pop()).strip()


def compact_cost(rows, rates, total, layout, kernel_us):
    """Mean cost across the recorded 15-minute compact intervals."""
    if not rows or any(
        row["duration_s"] != 900
        or row["packs"] != 1
        or not _compact_only(row)
        or row["pressure_solves"]
        or row["substeps"]
        for row in rows
    ):
        raise ValueError("Expected single-list 15-minute compact samples")
    # Keep the original per-step floor. We have no timings on the target
    # GPU to price the fused launches or the new reconstruction separately.
    return mean(model([row], True, rates, total, layout, kernel_us) for row in rows)


def baseflow_cost(host, table, count, rates, total, layout, kernel_us, scenario):
    """Price the channel before the first rain and the larger list after it."""

    def cost(rows):
        return compact_cost(rows, rates, total, layout, kernel_us)

    if scenario != "recession":
        return cost(host[scenario])
    before = next(i for i, r in enumerate(table) if float(r["rain_mm_h"]) > 0)
    # The extension continues from the first 75 minutes of drainage.
    # Sample hour seven, after the six-hour minor-storm allowance.
    if (
        len(host["post_shower"]) != 5
        or len(host["extension"]) != 23
        or host["post_shower"][-1]["q_sha256"] != host["extension_start_sha256"]
        or not 0 < before <= count
    ):
        raise ValueError("Incomplete or inconsistent recession sample")
    return (
        before * cost(host["base"]) + (count - before) * cost(host["extension"][-4:])
    ) / count


def checkpoint_cost(host, saves, overlap):
    """Seconds on the critical path, charging the last write in full."""
    if not overlap:
        return sum(
            count
            * median(
                r["timing"]["wall_s"] for r in host["checkpoints"] if r["case"] == state
            )
            for state, count in saves.items()
        )
    cost = 0.0
    for state, count in saves.items():
        rows = [r for r in host["overlap"] if r["case"] == state]
        cost += count * median(
            r["total"]["wall_s"] - r["solve"]["wall_s"] for r in rows
        )
    # The last snapshot has no subsequent solve. Use the slowest state
    # median in case a longer recession puts the last save in a wet bin.
    return cost + max(
        median(r["worker"]["wall_s"] for r in host["overlap"] if r["case"] == state)
        for state in saves
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--measured", type=Path, help="Directory from floodplain_crest --all-phases"
    )
    source.add_argument(
        "--legacy",
        action="store_true",
        help="Use the original two-ring work list and deflated checkpoints",
    )
    source.add_argument(
        "--post-shower",
        action="store_const",
        const="post_shower",
        dest="scenario",
        help="Price all baseflow at the heavier post-shower workload",
    )
    source.add_argument(
        "--initial-only",
        action="store_const",
        const="base",
        dest="scenario",
        help="Use the initial two dry hours throughout baseflow",
    )
    parser.set_defaults(scenario="recession")
    parser.add_argument(
        "--serial-writes",
        action="store_true",
        help="Charge standalone checkpoint and CSV writes without overlap",
    )
    parser.add_argument(
        "--layout", type=float, default=1.25, help="Variable raster work multiplier"
    )
    parser.add_argument(
        "--kernel-us", type=float, default=5.0, help="Mean added kernel cost in us"
    )
    parser.add_argument(
        "--tails", type=int, nargs=2, default=(6, 24), metavar=("MINOR_H", "FLOOD_H")
    )
    args = parser.parse_args()
    if min(args.tails) < 0 or any(
        not math.isfinite(v) or v <= 0 for v in (args.layout, args.kernel_us)
    ):
        parser.error("Use nonnegative tails and positive finite cost factors")
    inputs = read_json(REVIEW / "leaf_gpu_inputs.json")
    host = inputs if args.legacy else read_json(REVIEW / "leaf_compact.json")
    runs = read_json(REVIEW / "leaf_crest.json")["runs"]
    if host["identity"] != runs[0]["inputs"]:
        raise ValueError("Inconsistent input sets for the projection")
    with (CASE / "forcing.csv").open(newline="") as fp:
        table = list(csv.DictReader(fp))
    bins, saves = schedule(table, *args.tails)
    if args.measured:
        minor = next(r for r in table if int(r["end_s"]) == 102 * 3600)
        rows = [table[0], minor, max(table, key=lambda r: float(r["rain_mm_h"]))]
        samples, device = measured(args.measured, runs[0]["inputs"], rows)
        print(f"Measured {device} intervals with projected six-week totals")
    else:
        rates = historical_rates()
        total = read_json(CASE / "case.json")["cells"]
        samples = {m: {} for m in METHODS}
        for phase in PHASES:
            data = runs if phase == "crest" else inputs[phase]
            for run in data:
                method = run["method"]
                if method in samples:
                    intervals = run["intervals"] if phase == "crest" else [run["stats"]]
                    samples[method][phase] = model(
                        intervals,
                        phase == "base",
                        rates,
                        total,
                        args.layout,
                        args.kernel_us,
                    )
        base_sample = "legacy"
        if not args.legacy:
            base_sample = args.scenario
            samples["explicit"]["base"] = baseflow_cost(
                host,
                table,
                bins["base"],
                rates,
                total,
                args.layout,
                args.kernel_us,
                base_sample,
            )
        # The automatic benchmark followed the fixed packed schedule
        # during domain-wide rain and the explicit one at baseflow.
        samples["auto"] = dict(samples["packed"], base=samples["explicit"]["base"])
        print(
            f"RTX 4070 Ti SUPER estimate, layout {args.layout:g}x, extra kernels {args.kernel_us:g} us"
        )
        description = {
            "legacy": "original two-ring sample",
            "base": "first two hours",
            "post_shower": "first 75 minutes after the shower replay",
            "recession": "initial sample before rain and hour seven of drainage thereafter",
        }
        print("Baseflow uses the", description[base_sample])
    writes = checkpoint_cost(host, saves, not (args.legacy or args.serial_writes))
    book = host["accounting"]
    accounting = sum(bins.values()) * book["timing"]["wall_s"] / book["intervals"]
    print(
        f"900 s intervals {dict(bins)}, host saves {writes / 60:.2f} min, accounting {accounting / 60:.2f} min"
    )
    print("method          base_s   minor_s   crest_s  solve_min  with_host_min")
    for method, timings in samples.items():
        seconds = sum(timings[p] * bins[p] for p in PHASES)
        costs = "".join(f"{timings[p]:10.3f}" for p in PHASES)
        print(
            f"{method:12}{costs}{seconds / 60:11.2f}{(seconds + writes + accounting) / 60:15.2f}"
        )


if __name__ == "__main__":
    main()
