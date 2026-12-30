# SPDX-License-Identifier: AGPL-3.0-only
"""Time local Hancock through a river flood and a second shower without resets."""

import argparse
from dataclasses import replace
import hashlib
import json
import platform
from time import perf_counter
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


def diagnostic(table):
    """Short base, peak and return sample of the same input."""
    peak = table[np.argmax(table[:, 3])]
    return (
        ("base", 25, table[0, 2], 0.0),
        ("rain", 15, peak[2], peak[3]),
        ("return", 20, table[0, 2], 0.0),
    )


def save_report(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)


def windows(phases, maximum):
    """Retain each forcing knot when adding a common output clock."""
    if maximum is None:
        return phases
    if maximum <= 0:
        raise ValueError("Output interval must be positive")
    result = []
    for name, seconds, discharge, rain in phases:
        for start in range(0, seconds, maximum):
            dt = min(seconds-start, maximum)
            result.append((f"{name}_{start+dt}", dt, discharge, rain))
    return result


def pressure_window(case, table, identity, source, phase):
    """Start a short comparison from the same saved one-hour hydrograph state."""
    previous = {"crest": "crest_20", "recession": "high_river_240"}[phase]
    receipt = json.loads((source / "auto.json").read_text())
    if receipt["inputs"] != identity or receipt["method"] != "auto":
        raise ValueError("Pressure window requires the corresponding auto hydrograph")
    record = next(row for row in receipt["intervals"] if row["phase"] == previous)
    with np.load(source / f"auto_{previous}.npz", allow_pickle=False) as stored:
        state = stored["q"]
        if (str(stored["key"]) != receipt["trial_sha256"]
                or hashlib.sha256(state.tobytes()).hexdigest() != record["state_sha256"]):
            raise ValueError("Pressure window state does not match its receipt")
    start = replace(case, depth=state[:, 0].copy(), hu=state[:, 1].copy(), hv=state[:, 2].copy())
    _, _, flow, rain = next(row for row in hydrograph(table) if row[0] == phase)
    return start, windows([(phase, 8, flow, rain)], 4)


def benchmark(case, phases, method, device, directory, identity, *,
              reference="explicit", reference_dir=None, before_interval=None,
              resume=False, short=False, compact=True,
              switch_policy="hydraulic", subcycle_predictor="cell", maximum_dt=None,
              maximum_substep=None):
    if maximum_dt is not None and (not np.isfinite(maximum_dt) or maximum_dt <= 0.):
        raise ValueError("Expected a positive finite maximum timestep")
    clock = perf_counter()
    s = case.solver(
        device, integration=method, switch_policy=switch_policy,
        subcycle_predictor=subcycle_predictor, maximum_substep=maximum_substep,
    )
    if maximum_dt is not None:
        s.maximum_dt = maximum_dt
    built = perf_counter()
    native = getattr(s, "backend", None) in ("direct_vulkan", "rust_cpu")
    backend = s.prepare() if native else {"device": wp.get_device(s.device).name}
    prepared = perf_counter()
    start = s.get_conservative_state()
    # Compile both schedules, then restore every conservative field and
    # accumulator. Rebuilding lists and switching stay inside the clock.
    wet = next((row for row in phases if row[3] > 0), None)
    warmup = (phases[0],) if short or wet is None else (phases[0], wet)
    for _, _, q, rain in warmup:
        _forcing(s, case, (0, 0, q, rain))
        s.run_device_loop(duration=1.0 if short else 8.0, sparse=compact and method == "explicit" and rain == 0)
        s._restore_previous_state(0.0, 0)
    if (
        not np.array_equal(start, s.get_conservative_state())
        or s.cells.totals.numpy().any()
    ):
        raise ArithmeticError("Warm-up changed the initial state")
    warmed = perf_counter()
    key = hashlib.sha256(
        identity.encode() + start.tobytes() + json.dumps(phases).encode()
    ).hexdigest()
    report = {
        "method": method,
        "maximum_dt": maximum_dt,
        "maximum_substep": maximum_substep,
        "compact_explicit": compact,
        "switch_policy": switch_policy,
        "subcycle_predictor": subcycle_predictor,
        "reference": reference,
        "device": device,
        "device_name": backend.get("device", device),
        "backend": backend,
        "model_s": built-clock,
        "prepare_s": prepared-built,
        "warmup_s": warmed-prepared,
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
    src = directory if reference_dir is None else reference_dir
    baseline = src.resolve() == directory.resolve() and reference == method
    data_path = directory / f"{method}.json"
    # Alternate two generations. Interrupting the next save leaves the
    # generation named by the published JSON available for exact restart.
    def checkpoint(index):
        return directory / f"{method}_restart_{index % 2}.npz"

    if resume:
        report = json.loads(data_path.read_text())
        if (
            report["trial_sha256"] != key
            or report["device"] != device
            or report["reference"] != reference
            or report["method"] != method
            or report.get("maximum_dt") != maximum_dt
            or report.get("maximum_substep") != maximum_substep
            or report["compact_explicit"] != compact
            or report.get("switch_policy", "hydraulic") != switch_policy
            or report.get("subcycle_predictor", "cell") != subcycle_predictor
        ):
            raise ValueError("Checkpoint configuration mismatch")
        last = report["intervals"][-1]
        with np.load(checkpoint(len(report["intervals"])), allow_pickle=False) as saved:
            if str(saved["key"]) != key or str(saved["phase"]) != last["phase"]:
                raise ValueError("Checkpoint and timing receipt disagree")
            restored = saved["q"]
            if hashlib.sha256(restored.tobytes()).hexdigest() != last["state_sha256"]:
                raise ValueError("Checkpoint state mismatch")
            s.cells.q.assign(restored)
            s.cells.totals.assign(saved["totals"])
            s.steps = int(saved["steps"])
        s.time = elapsed = last["end_s"]
        for _, duration, discharge, rate in phases[:len(report["intervals"])]:
            inflow += duration*discharge
            rainfall += duration*rate*area/3.6e6
    for name, seconds, q, rain in phases[len(report["intervals"]):]:
        if before_interval:
            before_interval(name, seconds)
        bound = perf_counter()
        _forcing(s, case, (0, 0, q, rain))

        bind_s = perf_counter()-bound

        def advance(seconds=seconds, rain=rain):
            stats = s.run_device_loop(
                duration=seconds, sparse=compact and method == "explicit" and rain == 0
            )
            if not native:
                wp.synchronize_device(s.device)
            return stats

        direct = getattr(s, "backend", None) == "direct_vulkan"
        if direct:
            s._plan.take_transfers()
        stats, timing = measure(advance)
        if direct:
            stats.update(s._plan.take_transfers())
        elapsed += seconds
        inflow += seconds * q
        rainfall += seconds * rain * area / 3.6e6
        read = perf_counter()
        state, budget = s.get_conservative_state(), s.cumulative_accounting()
        stats["read_accounting_s"] = perf_counter() - read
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
        path = src / f"{reference}_{name}.npz"
        if baseline:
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
                "forcing_s": bind_s,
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
        np.savez(
            checkpoint(len(report["intervals"])), q=state,
            totals=s.cells.totals.numpy(), steps=s.steps, key=key, phase=name,
        )
        save_report(data_path, report)
        print(method, name, round(timing["wall_s"], 3), stats, flush=True)
    report["wall_s"] = sum(i["timing"]["wall_s"] for i in report["intervals"])
    save_report(data_path, report)
    if native:
        s.close()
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
        choices=flood.INTEGRATIONS,
        default=("explicit", "auto"),
    )
    parser.add_argument("--reference", choices=flood.INTEGRATIONS, default="explicit")
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--output-seconds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--dense-explicit", action="store_true")
    parser.add_argument("--switch-policy", choices=("hydraulic", "measured"), default="hydraulic")
    parser.add_argument("--subcycle-predictor", choices=("cell", "face"), default="cell")
    parser.add_argument("--pressure-window", choices=("crest", "recession"))
    parser.add_argument("--hydrograph-dir", type=Path)
    parser.add_argument("--maximum-dt", type=float)
    parser.add_argument("--maximum-substep", type=float, help="Limit only the fast mesh clock in seconds")
    args = parser.parse_args()
    if (args.pressure_window is None) != (args.hydrograph_dir is None):
        parser.error("Supply --pressure-window and --hydrograph-dir together")
    if args.pressure_window and (args.diagnostic or args.output_seconds is not None):
        parser.error("A pressure window has two fixed four-second output intervals")
    args.output.mkdir(exist_ok=True, parents=True)
    case, table = flood.read_case(CASE)
    identity = flood.input_id(CASE)
    if args.pressure_window:
        case, phases = pressure_window(case, table, identity, args.hydrograph_dir, args.pressure_window)
    else:
        phases = windows(diagnostic(table) if args.diagnostic else hydrograph(table), args.output_seconds)
    results = {}
    for method in args.methods:
        results[method] = benchmark(
            case,
            phases,
            method,
            args.device,
            args.output,
            identity,
            reference=args.reference,
            reference_dir=args.reference_dir,
            resume=args.resume,
            short=args.diagnostic or bool(args.pressure_window),
            compact=not args.dense_explicit,
            switch_policy=args.switch_policy,
            subcycle_predictor=args.subcycle_predictor,
            maximum_dt=args.maximum_dt,
            maximum_substep=args.maximum_substep,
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
