# SPDX-License-Identifier: AGPL-3.0-only
"""Time the complete local Hancock solver at crest forcing from a shared state."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import warp as wp

from . import floodplain_six_weeks as flood
from ._cpu_timing import affinity, measure

CASE = Path(__file__).resolve().parents[1] / "examples" / "six_week_flood"
SEGMENTS = (120, 180, 600)
METHODS = flood.INTEGRATIONS


def _forcing(s, case, record):
    s.set_boundary_inflow(side="west", discharge_m3_s=record[2] * case.inlet_weights)
    s.set_source_rates(rain=record[3] / 3.6e6, infil=case.infiltration)


def initial_state(case, table, peak, device, path, identity):
    """Prepare one baseflow hour then one crest interval, skipping the intervening days."""
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["identity"]) != identity:
                raise ValueError("Inputs changed since the spin-up")
            return stored["q"]
    base = case.solver(device)
    _forcing(base, case, table[0])
    for _ in range(flood.HOUR // flood.PERIOD):
        base.run_device_loop(duration=flood.PERIOD, sparse=True)
    spin = case.solver(device)
    _set_state(spin, base.get_conservative_state())
    _forcing(spin, case, table[peak])
    spin.run_device_loop(duration=flood.PERIOD)
    q = spin.get_conservative_state()
    np.savez(path, q=q, identity=identity)
    return q


def _set_state(s, q):
    s.set_water_depth(q[:, 0])
    s.set_momentum(hu=q[:, 1], hv=q[:, 2])


def differences(case, q, ref):
    """Area-weighted errors with a fixed bank definition and a common wet threshold."""
    area = case.grid.areas
    channel = case.roughness == flood.CHANNEL_N
    plain = ~channel & (ref[:, 0] > 0.05)
    error = np.abs(q - ref)
    relative = [
        float(n / d) if d else None
        for n, d in zip(area @ error, area @ abs(ref), strict=True)
    ]
    return {
        "max_depth_error_m": float(error[:, 0].max()),
        "mean_abs_depth_error_m": float(area @ error[:, 0] / area.sum()),
        "channel_mean_abs_depth_error_m": float(
            area[channel] @ error[channel, 0] / area[channel].sum()
        ),
        "flooded_plain_mean_abs_depth_error_m": float(
            area[plain] @ error[plain, 0] / area[plain].sum()
        )
        if plain.any()
        else None,
        "relative_l1_h_hu_hv": relative,
        "floodplain_over_5cm_m2": float(area[~channel & (q[:, 0] > 0.05)].sum()),
        "extent_disagreement_m2": float(
            area[~channel & ((q[:, 0] > 0.05) != plain)].sum()
        ),
    }


def benchmark(case, record, q, method, device, directory, identity, *, segments=None):
    s = case.solver(device, integration=method)
    _set_state(s, q)
    _forcing(s, case, record)
    sparse = method == "explicit" and record[3] == 0
    # Compile the actual kernels, allocate scratch and record any CUDA
    # graphs, then restore the interval transaction including accounting.
    warmup = 3.0 if segments is None else 8.0
    s.run_device_loop(duration=warmup, sparse=sparse)
    s._restore_previous_state(0.0, 0)
    if not np.array_equal(s.get_conservative_state(), q):
        raise ArithmeticError("Warm-up changed the starting state")

    report = {
        "method": method,
        "device": device,
        "device_name": wp.get_device(s.device).name,
        "warmup_s": warmup,
        "affinity": affinity(),
        "warp": wp.__version__,
        "python": platform.python_version(),
        "inputs": identity,
        "initial_q_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
        "inflow_m3_s": float(record[2]),
        "rain_mm_h": float(record[3]),
        "intervals": [],
    }
    if segments is None:
        segments = SEGMENTS
    for seconds in segments:

        def advance(seconds=seconds):
            stats = s.run_device_loop(duration=seconds, sparse=sparse)
            wp.synchronize_device(s.device)
            return stats

        stats, timing = measure(advance)
        state = s.get_conservative_state()
        accounting = s.cumulative_accounting()
        if (
            state[:, 0].min() < 0
            or not np.isfinite(state).all()
            or abs(accounting["residual"]) > 1.0e-4
        ):
            raise ArithmeticError("Invalid final state or water balance")
        baseline = directory / f"explicit_{int(s.time)}.npz"
        if method == "explicit":
            np.savez(baseline, q=state, initial=report["initial_q_sha256"])
            ref = state
        else:
            with np.load(baseline, allow_pickle=False) as stored:
                if str(stored["initial"]) != report["initial_q_sha256"]:
                    raise ValueError("Reference starts from a different state")
                ref = stored["q"]
        interval = {
            "end_s": s.time,
            **stats,
            "timing": timing,
            "water_m3": accounting,
            "peak_depth_m": float(state[:, 0].max()),
            **differences(case, state, ref),
        }
        report["intervals"].append(interval)
        print(method, s.time, stats, timing, flush=True)
    report["wall_s"] = sum(step["timing"]["wall_s"] for step in report["intervals"])
    (directory / f"{method}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/floodplain_crest"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:4])
    parser.add_argument(
        "--all-phases",
        action="store_true",
        help="Also time independent 15-minute baseflow and minor rain samples",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    case, table = flood.read_case(CASE)
    peak = int(np.argmax(table[:, 3]))
    if not np.array_equal(table[peak, 2:], table[peak + 1, 2:]):
        raise ValueError("Expected two matching peak intervals")
    identity = flood.input_id(CASE)
    if args.all_phases:
        # The first minor storm peaks at hour 102. Use the preceding
        # 15-minute mean, starting from the supplied baseflow fields.
        minor = np.flatnonzero(table[:, 1] == 102 * flood.HOUR).item()
        start = np.column_stack((case.depth, case.hu, case.hv))
        for phase, record in (("base", table[0]), ("minor", table[minor])):
            folder = args.output / phase
            folder.mkdir(exist_ok=True)
            for method in args.methods:
                benchmark(
                    case,
                    record,
                    start,
                    method,
                    args.device,
                    folder,
                    identity,
                    segments=(flood.PERIOD,),
                )
    q = initial_state(
        case, table, peak, args.device, args.output / "start.npz", identity
    )
    for method in args.methods:
        benchmark(case, table[peak + 1], q, method, args.device, args.output, identity)


if __name__ == "__main__":
    main()
