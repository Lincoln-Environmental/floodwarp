# SPDX-License-Identifier: AGPL-3.0-only
"""A six-week synthetic river flood on a fixed 100 km² quadtree.

Use run to start from the supplied inputs and resume to continue a run.
Use prepare in a fresh directory to regenerate the mesh and forcing.
See docs/six_week_flood.md for the forcing assumptions and run cost.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from floodwarp import GridBuilder, create_local_solver
from floodwarp._swe_readback import snapshot

try:
    from compression import zstd as _zstd
except ImportError:  # Python builds without the optional libzstd module.
    _zstd = None

HOUR = 3600
DAY = 24 * HOUR
END = 42 * DAY
PERIOD = HOUR // 4
LENGTH = 10_000.0
GRADE = 0.0004
BANK_HEIGHT = 1.6
CHANNEL_N = 0.035
MEAN_Q = 10.0
PEAK_Q = 120.0
# Elapsed hours from the start. Linear rise, six-hour crest, longer recession.
FLOOD = np.array([432, 444, 450, 474], dtype=float) * HOUR
# Centre in elapsed hours, duration in hours, total depth in mm.
STORMS = ((102, 3, 6), (276, 4, 9), (447, 24, 120), (630, 4, 12), (852, 3, 8))
INFILTRATION_MM_H = 2.0
INTEGRATIONS = (
    "explicit",
    "subcycled",
    "packed",
    "diagonal",
    "single-packed",
    "single-diagonal",
    "wide-packed",
    "auto",
)


def forcing():
    """Exact interval averages. All breakpoints lie on 15-minute boundaries."""
    edges = np.arange(0, END + PERIOD, PERIOD)
    pulse = np.interp(edges, FLOOD, [0, 1, 1, 0])
    peak_time = np.trapezoid(pulse, edges)
    base = (MEAN_Q * END - PEAK_Q * peak_time) / (END - peak_time)
    if base <= 0.0 or PEAK_Q < MEAN_Q:
        raise ValueError("Flood volume is incompatible with the requested mean")
    flow = base + (PEAK_Q - base) * pulse
    rain = np.zeros(edges.size)
    for centre, hours, depth in STORMS:
        fraction = np.maximum(0.0, 1.0 - abs(edges / HOUR - centre) * 2.0 / hours)
        rain += fraction * (2.0 * depth / hours)
    return edges, 0.5 * (flow[1:] + flow[:-1]), 0.5 * (rain[1:] + rain[:-1])


def centreline(x):
    """Smooth bends with east-facing inlet and outlet."""
    t = np.pi * x / LENGTH
    y = LENGTH / 2 + 160 * np.sin(4 * t) * np.sin(t) ** 2
    slope = (
        160
        * np.pi
        / LENGTH
        * (4 * np.cos(4 * t) * np.sin(t) ** 2 + np.sin(4 * t) * np.sin(2 * t))
    )
    return y, slope


def mesh():
    x = np.linspace(0.0, LENGTH, 1001)
    line = np.column_stack((x, centreline(x)[0]))
    builder = GridBuilder(extent=(0.0, 0.0, LENGTH, LENGTH), base_size=20.0)
    builder.refine_lines([line], cell_size=10.0, buffer=150.0)
    builder.refine_lines([line], cell_size=5.0, buffer=45.0)
    grid = builder.build(method="quadtree", max_cells=500_000)
    return grid.with_cell_ordered_faces()


@dataclass
class Floodplain:
    grid: object
    bed: np.ndarray
    roughness: np.ndarray
    depth: np.ndarray
    hu: np.ndarray
    hv: np.ndarray
    infiltration: np.ndarray
    inlet_weights: np.ndarray

    def solver(self, device, *, integration="explicit", switch_policy="hydraulic",
               subcycle_predictor="cell", pressure_preconditioner=None, maximum_substep=None):
        if integration not in INTEGRATIONS:
            raise ValueError("Unknown floodplain integration")
        options = {}
        if switch_policy != "hydraulic":
            if device not in ("vulkan", "vulkan:0", "rust:cpu") or integration != "auto":
                raise ValueError("Measured switching requires native auto integration")
            options["cpu_policy" if device == "rust:cpu" else "switch_policy"] = switch_policy
        if subcycle_predictor != "cell" or maximum_substep is not None:
            if integration in ("explicit", "single-packed", "single-diagonal"):
                raise ValueError("Fast clock controls require subcycling")
            options.update(subcycle_predictor=subcycle_predictor, maximum_substep=maximum_substep)
        refined = self.grid.widths[:, 0] <= 10.0
        if integration not in ("explicit", "single-packed", "single-diagonal"):
            # Substep the 5 m and 10 m leaves. The 20 m plain can take up
            # to eight seconds between synchronisations, subject to CFL.
            options.update(subcycle_mask=refined, maximum_dt=8.0)
        if integration not in ("explicit", "subcycled"):
            # Banks end at 21.4 m. Give the bankfull channel two extra
            # 5 m rows plus half a cell. The wide control includes the
            # complete 5 m to 10 m transition in the pressure graph.
            x, y = self.grid.centres.T
            channel = np.abs(y - centreline(x)[0]) < 33.0
            options.update(
                implicit_gravity=True,
                auto_switch=integration == "auto",
                pressure_mask=refined if integration == "wide-packed" else channel,
                pressure_preconditioner="diagonal"
                if integration in ("diagonal", "single-diagonal")
                else "packed",
            )
        if pressure_preconditioner is not None:
            if integration != "auto":
                raise ValueError("Use auto to override the pressure preconditioner")
            options["pressure_preconditioner"] = pressure_preconditioner
        model = create_local_solver(
            self.grid,
            solver_method="hancock",
            bed_elevation=self.bed,
            manning_n=self.roughness,
            device=device,
            **options,
        )
        model.set_boundary_normal_depth(side="east", friction_slope=GRADE)
        model.set_water_depth(self.depth)
        model.set_momentum(hu=self.hu, hv=self.hv)
        return model

    def fields(self):
        return {
            "centres_m": self.grid.centres,
            "widths_m": self.grid.widths,
            "bed_m": self.bed,
            "manning_n": self.roughness,
            "initial_depth_m": self.depth,
            "initial_hu_m2_s": self.hu,
            "initial_hv_m2_s": self.hv,
            "infiltration_m_s": self.infiltration,
            "west_cells": self.grid.boundary_cells("west"),
            "west_discharge_fraction": self.inlet_weights,
        }


def setup(grid):
    """Place a 30 m flat bed and 4H:1V banks in a gently sloping valley."""
    x, y = grid.centres.T
    centre, tangent = centreline(x)
    offset = abs(y - centre)
    margin = np.maximum(0.0, offset - 15.0)
    plain = np.maximum(0.0, margin - 4.0 * BANK_HEIGHT)
    relief = (
        0.04 * np.sin(x / 240.0) * np.cos(y / 180.0) * np.minimum(plain / 200.0, 1.0)
    )
    rise = np.minimum(margin / 4.0, BANK_HEIGHT) + 0.0009 * plain + relief
    bed = (LENGTH - x) * GRADE + rise
    roughness = np.where(plain > 0.0, 0.065, CHANNEL_N)
    infiltration = np.where(plain > 0.0, INFILTRATION_MM_H / 3.6e6, 0.0)
    # Match the base discharge on the actual inlet faces using Manning
    # conveyance per unit width. This is an initial guess for spin-up.
    west = grid.boundary_cells("west")
    span = grid.boundary_spans("west")
    base = forcing()[1][0]
    factor = np.sqrt(GRADE) / CHANNEL_N
    lo, hi = 0.0, BANK_HEIGHT
    for _ in range(60):
        level = 0.5 * (lo + hi)
        flow = factor * np.maximum(0.0, level - rise[west]) ** (5.0 / 3.0)
        if span @ flow < base:
            lo = level
        else:
            hi = level
    depth = np.maximum(0.0, hi - rise)
    hu = factor * depth ** (5.0 / 3.0)
    weights = span * hu[west]
    if not np.isclose(weights.sum(), base, rtol=1e-12):
        raise ValueError("Inlet cannot carry the base discharge")
    return Floodplain(
        grid,
        bed,
        roughness,
        depth,
        hu,
        hu * tangent,
        infiltration,
        weights / weights.sum(),
    )


def prepare(directory):
    """Write the actual per-cell fields and time series used by the runner."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(
            f"Choose an empty case directory, found files in {directory}"
        )
    case = setup(mesh())
    grid = case.grid
    edges, q, rain = forcing()
    area = grid.areas.sum()
    sizes, counts = np.unique(grid.widths[:, 0], return_counts=True)
    if area != LENGTH**2 or not np.array_equal(sizes, [5.0, 10.0, 20.0]):
        raise ArithmeticError("Unexpected grid area or refinement levels")
    if not np.isclose(q.mean(), MEAN_Q, atol=1e-12, rtol=0.0) or q.max() != PEAK_Q:
        raise ArithmeticError("Check the river time integral and crest")
    if not np.isclose(rain.sum() * PERIOD / HOUR, sum(v for _, _, v in STORMS)):
        raise ArithmeticError("Rainfall nodes must align with forcing intervals")
    np.savez_compressed(directory / "grid.npz", **case.fields())
    np.savetxt(
        directory / "forcing.csv",
        np.column_stack((edges[:-1], edges[1:], q, rain)),
        delimiter=",",
        fmt=["%d", "%d", "%.17g", "%.17g"],
        header="start_s,end_s,inflow_m3_s,rain_mm_h",
        comments="",
    )
    info = {
        "area_km2": area / 1.0e6,
        "cells": grid.n,
        "cells_by_size_m": {
            str(int(s)): int(n) for s, n in zip(sizes, counts, strict=True)
        },
        "duration_days": END / DAY,
        "interval_s": PERIOD,
        "intervals": len(q),
        "base_inflow_m3_s": q[0],
        "peak_inflow_m3_s": q.max(),
        "mean_inflow_m3_s": q.mean(),
        "river_volume_m3": q.sum() * PERIOD,
        "rain_mm": rain.sum() * PERIOD / HOUR,
        "rain_volume_m3": rain.sum() * PERIOD * area / 3.6e6,
        "initial_storage_m3": case.depth @ grid.areas,
        "initial_max_depth_m": case.depth.max(),
        "inlet_width_m": grid.boundary_spans("west")[case.inlet_weights > 0].sum(),
        "east_boundary": "normal_depth",
        "friction_slope": GRADE,
    }
    (directory / "case.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def read_case(directory):
    grid = mesh()
    with np.load(directory / "grid.npz", allow_pickle=False) as f:
        for key, values in (
            ("centres_m", grid.centres),
            ("widths_m", grid.widths),
            ("west_cells", grid.boundary_cells("west")),
        ):
            if not np.array_equal(f[key], values):
                raise ValueError("Prepared fields do not match this mesh")
        case = Floodplain(
            grid,
            f["bed_m"],
            f["manning_n"],
            f["initial_depth_m"],
            f["initial_hu_m2_s"],
            f["initial_hv_m2_s"],
            f["infiltration_m_s"],
            f["west_discharge_fraction"],
        )
    w = case.inlet_weights
    if (
        w.shape != grid.boundary_cells("west").shape
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("Invalid inlet weights")
    table = np.loadtxt(directory / "forcing.csv", delimiter=",", skiprows=1, ndmin=2)
    if (
        table.shape != (END // PERIOD, 4)
        or not np.isfinite(table).all()
        or np.any(table[:, 2:] < 0.0)
        or not np.array_equal(table[:, 0], np.arange(0, END, PERIOD))
        or not np.array_equal(table[:, 1], np.arange(PERIOD, END + PERIOD, PERIOD))
    ):
        raise ValueError(
            "Expected one nonnegative, finite forcing row per 15-minute interval"
        )
    return case, table


def input_id(directory):
    key = hashlib.sha256(f"normal_depth={GRADE!r}".encode())
    for filename in ("grid.npz", "forcing.csv"):
        key.update((directory / filename).read_bytes())
    return key.hexdigest()


BUDGET_KEYS = (
    "storage",
    "rain",
    "infiltration",
    "boundary_inflow",
    "boundary_outflow",
    "residual",
)
COLUMNS = (
    "elapsed_s",
    "steps",
    *(k + "_m3" for k in BUDGET_KEYS),
    "maximum_depth_m",
    "area_above_5cm_m2",
)


def _history_csv(history):
    # Keep previously formatted rows across saves, including on resume.
    data = io.StringIO(newline="")
    out = csv.writer(data)
    out.writerow(COLUMNS)
    for elapsed, steps, *values in history:
        out.writerow((elapsed, int(steps), *values))
    return data


def _checkpoint_fields(model, identity, history, sampled_max):
    # No device work or references to mutable solver state in the writer.
    return {
        "identity": identity,
        "q": model.get_conservative_state(),
        "totals": snapshot(model.cells.totals),
        "history": np.asarray(history, dtype=np.float64),
        "sampled_max_depth_m": sampled_max.copy(),
    }


def _write_progress(directory, fields, csv_text):
    # The state and series share one durable restart point. A failed write
    # leaves the previous checkpoint available. The CSV is a derived view.
    tmp = directory / "checkpoint.tmp"
    with tmp.open("wb") as f:
        # Standard NPZ members, losslessly compressed at a low CPU cost.
        # np.load on Python 3.14 can also read earlier deflated checkpoints.
        codec = zipfile.ZIP_ZSTANDARD if _zstd is not None else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(f, "w", compression=codec, compresslevel=1) as archive:
            for name, array in fields.items():
                with archive.open(name + ".npy", "w") as member:
                    np.save(member, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(directory / "checkpoint.npz")
    (directory / "history.tmp").write_text(csv_text, newline="")
    (directory / "history.tmp").replace(directory / "history.csv")


def save_progress(directory, model, identity, history, sampled_max):
    """Save a standalone checkpoint and its history synchronously."""
    fields = _checkpoint_fields(model, identity, history, sampled_max)
    _write_progress(directory, fields, _history_csv(history).getvalue())


def _publish(directory, fields, csv_text, report, start):
    _write_progress(directory, fields, csv_text)
    print(json.dumps(dict(report, wall_s=perf_counter() - start)), flush=True)


def restore_progress(directory, model, identity):
    with np.load(directory / "checkpoint.npz", allow_pickle=False) as f:
        if str(f["identity"]) != identity:
            raise ValueError(
                "Grid, outlet, forcing or integration changed since the checkpoint"
            )
        q, totals, history, peak = (
            f["q"],
            f["totals"],
            f["history"],
            f["sampled_max_depth_m"],
        )
    n = model.grid.n
    if (
        q.shape != (n, 3)
        or totals.shape != (n, 4)
        or peak.shape != (n,)
        or history.ndim != 2
        or history.shape[1] != len(COLUMNS)
        or not len(history)
        or not all(np.isfinite(a).all() for a in (q, totals, history, peak))
        or np.any(q[:, 0] < 0.0)
        or np.any(peak < q[:, 0])
    ):
        raise ValueError("Invalid checkpoint fields")
    model.cells.q.assign(q)
    model.cells.totals.assign(totals)
    model.time, model.steps = float(history[-1, 0]), int(history[-1, 1])
    return history.tolist(), peak


def simulate(
    directory,
    *,
    until_s=END,
    device="cpu",
    resume=False,
    dense=False,
    integration="explicit",
    maximum_substep=None,
):
    """Advance to an absolute time. Rate changes land on exact solver boundaries."""
    from benchmarks._cpu_timing import measure

    directory = Path(directory)
    if not 0 < until_s <= END:
        raise ValueError(f"Choose an end time in (0, {END}] seconds")
    if not resume and any(
        (directory / name).exists() for name in ("checkpoint.npz", "history.csv")
    ):
        raise FileExistsError("Existing run. Use resume or a fresh case directory.")
    case, table = read_case(directory)
    key = input_id(directory)
    if integration != "explicit":
        key += "/" + integration
    model = case.solver(device, integration=integration, maximum_substep=maximum_substep)
    if maximum_substep is not None:
        key += f"/fast={model.maximum_substep!r}"
    history, peak = (
        restore_progress(directory, model, key) if resume else ([], case.depth.copy())
    )
    if model.time >= until_s:
        raise ValueError("End time must be later than the checkpoint")
    start = perf_counter()
    origin = model.time
    last_q = last_rain = None
    timings = []
    injected = table[:, 2:] * np.array([1.0, case.grid.areas.sum() / 3.6e6])
    prefix = np.vstack((np.zeros(2), np.cumsum(injected * PERIOD, axis=0)))
    data = _history_csv(history)
    out = csv.writer(data)
    pending = None
    with ThreadPoolExecutor(max_workers=1) as writer:
        while model.time < until_s:
            i = int(model.time // PERIOD)
            left, right, q, rain = table[i]
            if q != last_q:
                model.set_boundary_inflow(
                    side="west", discharge_m3_s=q * case.inlet_weights
                )
                last_q = q
            if rain != last_rain:
                model.set_source_rates(rain=rain / 3.6e6, infil=case.infiltration)
                last_rain = rain
            stop = min(until_s, right)
            # Rain on every cell requires a dense solve. Reconsider compaction
            # at each subsequent forcing interval as the floodplain drains.
            def advance(stop=stop, rain=rain):
                return model.run_device_loop(
                    duration=stop - model.time,
                    sparse=integration == "explicit" and not dense and rain == 0,
                )

            stats, timing = measure(advance)
            # Bound the queue to one snapshot. Propagate any write error
            # before accepting or reporting the next interval's results.
            if pending is not None:
                pending.result()
                pending = None
            timings.append({**stats, "end_s": model.time, **timing})
            if model.time != stop:
                raise ArithmeticError("Missed the end of a forcing interval")
            budget, h = model.cumulative_accounting(return_depth=True)
            expected = prefix[i] + injected[i] * (stop - left)
            if (
                not np.allclose(
                    [budget["boundary_inflow"], budget["rain"]],
                    expected,
                    rtol=1e-8,
                    atol=1e-6,
                )
                or not np.isfinite(list(budget.values())).all()
                or abs(budget["residual"])
                > 1e-8 * max(1.0, model.initial_volume + expected.sum())
            ):
                raise ArithmeticError(f"Water ledger mismatch at {stop} s: {budget}")
            np.maximum(peak, h, out=peak)
            history.append(
                [
                    model.time,
                    model.steps,
                    *(budget[k] for k in BUDGET_KEYS),
                    h.max(),
                    case.grid.areas[h >= 0.05].sum(),
                ]
            )
            out.writerow(history[-1])
            if stop % HOUR == 0 or stop == until_s:
                report = {
                    "time_s": model.time,
                    "steps": model.steps,
                    "last_active_cells": stats.get("active_cells", case.grid.n),
                    **budget,
                    "advanced_s": model.time - origin,
                    "integration": integration,
                    "maximum_substep": maximum_substep,
                    "intervals": timings,
                }
                timings = []
                pending = writer.submit(
                    _publish,
                    directory,
                    _checkpoint_fields(model, key, history, peak),
                    data.getvalue(),
                    report,
                    start,
                )
        pending.result()
    return history[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "resume"))
    parser.add_argument("--output", type=Path, default=Path("outputs/six_week_flood"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--integration", choices=INTEGRATIONS, default="explicit")
    parser.add_argument("--maximum-substep", type=float, help="Limit only the fast mesh clock in seconds")
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Use default local Hancock without dry-region compaction for comparison",
    )
    parser.add_argument(
        "--until-s",
        type=int,
        default=END,
        help="Absolute simulated end time, in seconds",
    )
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.output), indent=2))
    else:
        if args.action == "run":
            args.output.mkdir(exist_ok=True, parents=True)
            if not any(args.output.iterdir()):
                supplied = (
                    Path(__file__).resolve().parents[1] / "examples" / "six_week_flood"
                )
                for name in ("case.json", "grid.npz", "forcing.csv"):
                    shutil.copyfile(supplied / name, args.output / name)
        simulate(
            args.output,
            until_s=args.until_s,
            device=args.device,
            resume=args.action == "resume",
            dense=args.dense,
            integration=args.integration,
            maximum_substep=args.maximum_substep,
        )


if __name__ == "__main__":
    main()
