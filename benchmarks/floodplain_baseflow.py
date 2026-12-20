# SPDX-License-Identifier: AGPL-3.0-only
"""Time consecutive dry intervals and fingerprint the complete water state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

from . import floodplain_six_weeks as flood
from ._cpu_timing import affinity, measure
from .floodplain_crest import CASE, _forcing, _set_state


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def benchmark(case, record, device, method, intervals, start=None):
    """Advance continuously from the supplied fields or a recession snapshot."""
    solver = case.solver(device, integration=method)
    if start is not None:
        _set_state(solver, start)
    _forcing(solver, case, record)

    def advance(duration=flood.PERIOD):
        stats = solver.run_device_loop(duration=duration, sparse=method == "explicit")
        wp.synchronize_device(solver.device)
        return stats

    initial = digest(solver.get_conservative_state())
    for seconds in (8.0, 120.0):
        advance(seconds)
        solver._restore_previous_state(0.0, 0)
    if (
        digest(solver.get_conservative_state()) != initial
        or solver.cells.totals.numpy().any()
    ):
        raise ArithmeticError("Warm-up changed the initial state")
    samples = []
    for i in range(1, intervals + 1):
        stats, timing = measure(advance)
        q, budget = solver.get_conservative_state(), solver.cumulative_accounting()
        if (
            solver.time != i * flood.PERIOD
            or q[:, 0].min() < 0
            or not np.isfinite(q).all()
            or not np.isfinite(list(budget.values())).all()
            or abs(budget["residual"]) > 1e-4
            or not np.isclose(
                budget["boundary_inflow"], solver.time * record[2], rtol=1e-8
            )
        ):
            raise ArithmeticError(f"Invalid baseflow state at {solver.time} s")
        samples.append(
            {
                **stats,
                "end_s": solver.time,
                "timing": timing,
                "water_m3": budget,
                "wet_cells": int(np.count_nonzero(q[:, 0] > 0)),
                "q_sha256": digest(q),
                "totals_sha256": digest(solver.cells.totals.numpy()),
            }
        )
    return {
        "method": method,
        "device": str(solver.device),
        "device_name": solver.device.name,
        "warp": wp.__version__,
        "affinity": affinity(),
        "initial_q_sha256": initial,
        "wall_s": sum(row["timing"]["wall_s"] for row in samples),
        "intervals": samples,
    }


def recession_state(folder, identity):
    report = json.loads((folder / "explicit.json").read_text())
    with np.load(folder / "explicit_after_shower.npz", allow_pickle=False) as state:
        start = state["q"]
        sample = report["intervals"][-1]
        if (
            report["inputs"] != identity
            or report["method"] != "explicit"
            or report["trial_sha256"] != str(state["key"])
            or sample["phase"] != "after_shower"
            or sample["state_sha256"] != digest(start)
        ):
            raise ValueError("Inconsistent shower snapshot or floodplain inputs")
    return start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--integration", choices=("auto", "explicit"), default="auto")
    parser.add_argument("--intervals", type=int, default=8)
    parser.add_argument(
        "--after-shower", type=Path, help="Output folder from floodplain_switching"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/baseflow.json"))
    args = parser.parse_args()
    if args.intervals < 1:
        parser.error("--intervals must be positive")
    case, table = flood.read_case(CASE)
    identity = flood.input_id(CASE)
    start = None
    if args.after_shower:
        start = recession_state(args.after_shower, identity)
    result = benchmark(
        case, table[0], args.device, args.integration, args.intervals, start
    )
    result["inputs"] = identity
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{args.intervals} intervals in {result['wall_s']:.3f} s on {result['device_name']}"
    )


if __name__ == "__main__":
    main()
