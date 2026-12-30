# SPDX-License-Identifier: AGPL-3.0-only
"""Export a dry-start FloodWarp case and qualify the CPU-only wheel on another host."""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np


def export_case(directory, path):
    from .rust_coast import prepare

    model = prepare(directory)
    with model.solver as solver:
        state = solver.capture_state()
    assert state["time"] == state["steps"] == state["initial_volume"] == 0
    assert not np.any(state["arrays"]["q"])
    np.savez_compressed(path, configuration=json.dumps(state["configuration"]),
                        rain_times=state["rain_times"], rain_rates=state["rain_rates"],
                        **state["arrays"])


def load_case(path):
    with np.load(path, allow_pickle=False) as source:
        fields = {key: source[key] for key in source.files}
    config = json.loads(fields.pop("configuration").item())
    assert config["timestep_predictor"] == "damped" and config["limiter"] == "adaptive"
    assert config["flux_scheme"] == "contact_hll" and config["manning_precision"] == "fp32_power"
    assert config["maximum_dt"] == 1 and (config["ny"], config["nx"]) == (1123, 843)
    assert np.count_nonzero(fields["active"]) == 559985
    return dict(configuration=config, time=0., steps=0, initial_volume=0.,
                rain_times=fields.pop("rain_times"), rain_rates=fields.pop("rain_rates"),
                arrays=fields)


def cpu_seconds(process):
    t = process.cpu_times()
    return t.user+t.system


def run(state, threads, seconds):
    import psutil
    from gpu_execution.surface_cpu import CpuSurface

    coast = np.flatnonzero(state["arrays"]["types_y"] == 3)
    assert len(coast) == 212
    start = perf_counter()
    with CpuSurface.from_floodwarp(state, threads=threads, execution_mode="dense") as plan:
        ready = perf_counter()
        assert plan.settings["threads"] == threads
        process = psutil.Process(plan._child.pid)
        intervals = []
        for _ in range(3):
            cpu = cpu_seconds(process)
            report = plan.run(seconds/3, statistics=True)
            elapsed = cpu_seconds(process)-cpu
            assert abs(report["balance_error_m3"]) < 1.e-8*max(1., report["rain_m3"])
            intervals.append(dict(steps=report["steps"], rejected=report["rejected_cfl_trials"],
                                  loop_s=report["solve_s"], cpu_s=elapsed, rss=process.memory_info().rss,
                                  balance_s=report["balance_check_s"], residual_m3=report["balance_error_m3"],
                                  metrics=plan.metrics()))
        steps = sum(r["steps"] for r in intervals)
        rejected = sum(r["rejected"] for r in intervals)
        loop = sum(r["loop_s"] for r in intervals)
        assert report["time_s"] == seconds and (steps, rejected) == (110 if seconds == 30 else 745, 1)
        read = perf_counter()
        q, peak = plan.get_state_and_peak()
        flux = plan.get_face_discharge()
        volume = plan.get_cumulative_face_volumes()
        output_s = perf_counter()-read
    wall = perf_counter()-start
    out = float(volume["qy"].ravel()[coast].sum())
    np.testing.assert_allclose(out, report["boundary_outflow_m3"]-report["boundary_inflow_m3"], atol=1.e-8)
    extent = [int((peak >= v).sum()) for v in (.001, .01, .1)]
    if seconds == 180:
        np.testing.assert_allclose([out, peak.max()], [32.77109, .5809700381], rtol=1.e-5)
        assert extent == [468996, 21219, 233]
    arrays = [q, peak, flux["qx"], flux["qy"], volume["qx"], volume["qy"]]
    assert all(np.isfinite(x).all() for x in arrays)
    result = dict(threads=threads, seconds=seconds, steps=steps, rejected=rejected,
                  loop_s=loop, simulated_per_s=seconds/loop, ms_per_step=1000*loop/steps,
                  active_steps_per_s=559985*steps/loop, prepare_s=ready-start, read_s=output_s,
                  wall_s=wall, coast_m3=out, peak_m=float(peak.max()), extent=extent,
                  storage_m3=report["water_m3"], worker_cpu_s=sum(r["cpu_s"] for r in intervals),
                  intervals=intervals)
    return result, arrays


def qualify(path, pair=None):
    import psutil

    logical = os.process_cpu_count() or 1
    start = perf_counter()
    state = load_case(path)
    print("desktop host", json.dumps(dict(os=platform.platform(), architecture=platform.machine(),
                                         physical=psutil.cpu_count(logical=False), logical=logical,
                                         memory=psutil.virtual_memory().total, load_s=perf_counter()-start)))
    n = min(4, logical)
    if pair is not None:
        for seconds in (30, 180):
            binary = os.environ.get("SURFACE_CPU_BIN")
            os.environ["SURFACE_CPU_BIN"] = str(pair.resolve(strict=True))
            try:
                base, expected = run(state, n, seconds)
            finally:
                if binary is None:
                    del os.environ["SURFACE_CPU_BIN"]
                else:
                    os.environ["SURFACE_CPU_BIN"] = binary
            current, arrays = run(state, n, seconds)
            for a, b in zip(arrays, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            print("desktop pair", json.dumps(dict(control=base, candidate=current)), flush=True)
        return
    print("desktop result", json.dumps(run(state, n, 30)[0]), flush=True)
    reference = None
    for threads in dict.fromkeys([n, min(2, logical), 1, min(logical, psutil.cpu_count(logical=False) or n)]):
        result, arrays = run(state, threads, 180)
        if reference is None:
            reference = arrays
        else:
            for a, b in zip(arrays, reference, strict=True):
                np.testing.assert_array_equal(a, b)
        print("desktop result", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="RELEASE_DIRECTORY")
    parser.add_argument("--pair", type=Path, metavar="CONTROL_WORKER")
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.export is None:
        qualify(args.snapshot, args.pair)
    else:
        export_case(args.export, args.snapshot)
