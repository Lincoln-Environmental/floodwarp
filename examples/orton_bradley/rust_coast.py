# SPDX-License-Identifier: AGPL-3.0-only
"""Time a longer 5 m rainfall replay, including a durable cross-process restart."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from floodwarp.model import advance, diagnostics, load_checkpoint, save_checkpoint
from .run_model import build_model
from .rust_cpu import usage


def prepare(directory):
    model = build_model(directory=directory, method="hancock", device="rust:cpu", maximum_dt=1.,
                        rainfall_start_s=86250., timestep_predictor="damped")
    assert model.terrain.active.sum() == 559985
    model.solver.configure_execution(mode="dense")
    model.solver.threads = 4
    return model


def run(directory, path, minutes):
    if minutes < 4:
        raise ValueError("Use at least four minutes for a checkpoint after the matched 180 s")
    start = perf_counter()
    cpu = usage()
    model = prepare(directory)
    constructed = perf_counter()
    with model.solver as solver:
        settings = solver.prepare()
        ready = perf_counter()
        assert settings["threads"] == 4
        coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
        assert coast.size == 212
        rows = []
        previous = 0.
        for minute in range(1, minutes+1):
            t = 60*minute
            report = advance(model=model, end_time=t, use_cuda_graph=False)
            before = perf_counter()
            ledger = diagnostics(model=model)
            exchange = solver.get_cumulative_face_volumes()["qy"].ravel()[coast].sum()
            net = ledger["boundary_outflow"]-ledger["boundary_inflow"]
            np.testing.assert_allclose(exchange, net, atol=1.e-7, rtol=1.e-9)
            assert solver.time == t and report["backend"] == "rust_cpu"
            assert abs(ledger["residual_m3"]) < 1.e-8*max(1., ledger["rain"]+ledger["boundary_inflow"])
            item = dict(time_s=t, steps=report["steps"], rejected=report["rejected_cfl_trials"],
                        loop_s=report["loop_seconds"], balance_s=report["balance_check_seconds"],
                        storage_m3=ledger["storage_m3"], residual_m3=ledger["residual_m3"],
                        rain_m3=ledger["rain"], infiltration_m3=ledger["infiltration"],
                        inlet_m3=ledger["boundary_inflow"], outlet_m3=ledger["boundary_outflow"],
                        coast_m3=float(exchange), mean_net_m3_s=float(exchange-previous)/60,
                        output_s=perf_counter()-before)
            previous = exchange
            rows.append(item)
            print("coast interval", json.dumps(item), flush=True)
            if minute == 3:
                assert sum(r["steps"] for r in rows) == 745 and sum(r["rejected"] for r in rows) == 1
            if minute == minutes-1:
                saved = perf_counter()
                save_checkpoint(model=model, path=path)
                write_s = perf_counter()-saved
        completed = perf_counter()
        peak = solver.get_max_water_depth()
        assert np.isfinite(peak).all()
        extent = [int((peak >= v).sum()) for v in (.001, .01, .1)]
        expected = solver.capture_state()
    released = perf_counter()
    cpu_s = usage()-cpu
    resumed = prepare(directory)
    with resumed.solver as worker:
        load = perf_counter()
        load_checkpoint(model=resumed, path=path)
        loaded = perf_counter()
        worker.prepare()
        hot = perf_counter()
        final = advance(model=resumed, end_time=60*minutes, use_cuda_graph=False)
        end = perf_counter()
        actual = worker.capture_state()
        assert final["steps"] == rows[-1]["steps"]
        assert final["rejected_cfl_trials"] == rows[-1]["rejected"]
        assert actual["time"] == expected["time"] and actual["steps"] == expected["steps"]
        assert actual["arrays"].keys() == expected["arrays"].keys()
        for key, array in expected["arrays"].items():
            np.testing.assert_array_equal(actual["arrays"][key], array, err_msg=key)
    steps = sum(r["steps"] for r in rows)
    loop = sum(r["loop_s"] for r in rows)
    return dict(settings=settings, seconds=minutes*60, threads=4, cells=559985, steps=steps,
                rejected=sum(r["rejected"] for r in rows), peak_m=float(peak.max()), extent=extent,
                mean_net_peak_s=60*(1+int(np.argmax([r["mean_net_m3_s"] for r in rows]))),
                construction_s=constructed-start, prepare_s=ready-constructed,
                loop_s=loop, simulated_per_s=60*minutes/loop, ms_per_step=loop*1000/steps,
                active_steps_per_s=559985*steps/loop, cpu_s=cpu_s, wall_s=released-start,
                final_snapshot_s=released-completed, checkpoint_bytes=path.stat().st_size,
                write_s=write_s, reload_s=loaded-load, reprepare_s=hot-loaded, last_minute_s=end-hot,
                restarted_fields=sorted(actual["arrays"]), with_verification_s=perf_counter()-start,
                maximum_residual_m3=max(abs(r["residual_m3"]) for r in rows), intervals=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    with TemporaryDirectory() as root:
        result = run(args.directory, Path(root)/"coast.npz", args.minutes)
    print("coast result", json.dumps(result), flush=True)
