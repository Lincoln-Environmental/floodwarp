# SPDX-License-Identifier: AGPL-3.0-only
"""Compare dry-start damped Hancock at the archived GTX 1050 output times."""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np

from examples.orton_bradley.run_model import build_model
from floodwarp.model import advance, diagnostics


def usage():
    """CPU seconds in the parent and completed worker processes."""
    value = 0.
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        row = resource.getrusage(who)
        value += row.ru_utime + row.ru_stime
    return value


def run(directory, seconds, threads, mode, output, *, cpu_graph=False):
    if cpu_graph and threads:
        raise ValueError("Warp CPU graphs require a Warp comparator")
    device = "rust:cpu" if threads else "cpu"
    started = perf_counter()
    cpu = usage()
    model = build_model(directory=directory, method="hancock", device=device, maximum_dt=1.,
                        rainfall_start_s=86250., timestep_predictor="damped")
    solver = model.solver
    if solver.execution_mode != mode:
        solver.configure_execution(mode=mode)
    active = int(model.terrain.active.sum())
    assert active == 559985 and model.terrain.active.shape == (1123, 843)
    assert solver.manning_precision == "fp32_power" and solver.flux_scheme == "contact_hll"
    assert solver.limiter == "adaptive" and solver.timestep_predictor == "damped"
    coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
    assert coast.size == 212
    row = dict(device=device, threads=threads, mode=mode, seconds=seconds, active=active, cpu_graph=cpu_graph,
               construction_s=perf_counter()-started, intervals=[])
    if threads:
        solver.threads = threads
        begin = perf_counter()
        row["settings"] = solver.prepare()
        row["prepare_s"] = perf_counter()-begin
    try:
        interval = 10 if seconds == 30 else 60
        for target in range(interval, seconds+1, interval):
            if cpu_graph:
                report = solver.run_device_loop(duration=target-solver.time, use_cuda_graph=False, use_cpu_graph=True)
                assert report["cpu_graph"] and solver.time == target
            else:
                report = advance(model=model, end_time=target, use_cuda_graph=False)
            begin = perf_counter()
            ledger = diagnostics(model=model)
            item = dict(target=target, steps=report["steps"], rejected=report["rejected_cfl_trials"],
                        loop_s=report["loop_seconds"], residual=ledger["residual_m3"],
                        diagnostics_s=perf_counter()-begin, balance_s=report.get("balance_check_seconds"),
                        storage_m3=ledger["storage_m3"], cumulative_in_m3=ledger["boundary_inflow"],
                        cumulative_out_m3=ledger["boundary_outflow"], capture_s=report.get("graph_capture_seconds"),
                        compile_s=report.get("compilation_seconds"))
            if threads:
                item.update(solver.execution_diagnostics())
            print("interval", json.dumps(item), flush=True)
            row["intervals"].append(item)
            assert abs(item["residual"]) < 1.e-8*max(1., ledger["rain"]+ledger["boundary_inflow"])
        read = perf_counter()
        depth = solver.get_water_depth()
        peak = solver.get_max_water_depth()
        q = solver.get_conservative_state()
        qx = solver.get_qx()
        qy = solver.get_qy()
        volume = solver.get_cumulative_face_volumes()
        row["coast_m3"] = float(volume["qy"].ravel()[coast].sum())
        row["read_s"] = perf_counter()-read
        row["wall_s"] = perf_counter()-started
        row["peak_m"] = float(peak.max())
        row["extent"] = [int((peak>=p).sum()) for p in (.001, .01, .1)]
        row["steps"] = sum(i["steps"] for i in row["intervals"])
        row["rejected"] = sum(i["rejected"] for i in row["intervals"])
        row["loop_s"] = sum(i["loop_s"] for i in row["intervals"])
        row["ms_per_step"] = row["loop_s"]*1000/row["steps"]
        row["active_steps_per_s"] = active*row["steps"]/row["loop_s"]
        row["simulated_per_s"] = seconds/row["loop_s"]
        row["matched_work"] = (row["steps"], row["rejected"]) == ({30: 110, 180: 745}.get(seconds), 1)
        assert np.isfinite(depth).all() and depth.min() >= 0.
        path = output / f"reference-{seconds}.npz"
        fields = dict(depth=depth, peak=peak, hu=q[..., 1], hv=q[..., 2],
                      qx=qx, qy=qy, vx=volume["qx"], vy=volume["qy"])
        if path.exists():
            with np.load(path) as control:
                row["max_error"] = {k: float(np.max(abs(v-control[k]))) for k, v in fields.items()}
                row["rms_depth"] = float(np.sqrt(np.mean((depth-control["depth"])**2)))
        else:
            np.savez(path, **fields)
    finally:
        if threads:
            solver.close()
    row["process_cpu_s"] = usage()-cpu
    row["parent_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row["children_peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print("receipt", json.dumps(row), flush=True)
    with (output / "timings.jsonl").open("a") as stream:
        print(json.dumps(row), file=stream)
    return row


def screen(directory, output):
    times = {}
    for graph in (False, True):
        for mode in ("dense", "sparse", "dynamic", "tiles", "hybrid"):
            row = run(directory, 30, 0, mode, output, cpu_graph=graph)
            assert row["matched_work"]
            assert row["max_error"]["depth"] < 1.e-6
            times[mode + ("-graph" if graph else "")] = row["loop_s"]
            gc.collect()
    best = min(times, key=times.get)
    print("screen", json.dumps(dict(warp_s=times, selected=best)), flush=True)
    return best


def qualify(directory, output, *, rescale=False):
    """Select the Warp CPU comparator on the short window before scaling."""
    short = run(directory, 30, 4, "dense", output)
    assert short["matched_work"]
    if rescale:
        # Use the fastest mode from the full ten-way screening recorded
        # in rust_graphs.json. Recheck this comparator on the same host.
        best = "sparse-graph"
        row = run(directory, 30, 0, "sparse", output, cpu_graph=True)
        assert row["matched_work"] and row["max_error"]["depth"] < 1.e-6
        gc.collect()
    else:
        best = screen(directory, output)
    for threads in (4, 2, 1, 0):
        row = run(directory, 180, threads, "dense" if threads else best.removesuffix("-graph"),
                  output, cpu_graph=not threads and best.endswith("-graph"))
        assert row["matched_work"]
        if threads in (1, 2):
            assert max(row["max_error"].values()) == 0.
        if threads == 0:
            assert row["max_error"]["depth"] < 1.e-6 and row["max_error"]["peak"] < 1.e-6
            assert max(row["max_error"][k] for k in ("qx", "qy", "hu", "hv")) < 1.e-5
            assert max(row["max_error"]["vx"], row["max_error"]["vy"]) < 1.e-5
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path, help="fresh directory for timings and comparison arrays")
    parser.add_argument("--seconds", type=int, choices=(30, 180, 600), nargs="+", default=[30, 180])
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 1, 2, 0],
                        help="zero selects original Warp CPU")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--rescale", action="store_true", help="reuse the screened Warp sparse graph comparator")
    method.add_argument("--qualify", action="store_true", help="screen five Warp modes with and without graph capture and scale the full window")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    print(platform.platform(), os.cpu_count(), platform.python_version(), np.__version__, flush=True)
    if args.qualify or args.rescale:
        qualify(args.directory, args.output, rescale=args.rescale)
        return
    for seconds in args.seconds:
        for threads in args.threads:
            run(args.directory, seconds, threads, "dense", args.output)
            gc.collect()


if __name__ == "__main__":
    main()
