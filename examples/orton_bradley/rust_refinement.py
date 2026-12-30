# SPDX-License-Identifier: AGPL-3.0-only
"""Refine the exact 180 s Orton clock, keeping the three published output times."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from floodwarp.model import advance, diagnostics
from .run_model import build_model


def sample(directory, cap):
    start = perf_counter()
    predictor = "damped" if cap == 1. else "legacy"
    model = build_model(directory=directory, method="hancock", device="rust:cpu", maximum_dt=cap,
                        rainfall_start_s=86250., timestep_predictor=predictor)
    active = model.terrain.active.astype(bool)
    assert active.shape == (1123, 843) and active.sum() == 559985
    rows, frames = [], []
    with model.solver as solver:
        solver.configure_execution(mode="dense")
        solver.threads = 4
        coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
        assert len(coast) == 212
        built = perf_counter()
        assert solver.prepare()["threads"] == 4
        ready = perf_counter()
        for t in (60., 120., 180.):
            stats = advance(model=model, end_time=t, use_cuda_graph=False)
            read = perf_counter()
            ledger = diagnostics(model=model)
            q = solver.get_conservative_state()[active]
            peak = solver.get_max_water_depth()[active]
            ocean = solver.get_cumulative_face_volumes()["qy"].ravel()[coast]
            read_s = perf_counter()-read
            assert np.isfinite(q).all() and q[:, 0].min() >= 0. and np.all(peak >= q[:, 0])
            assert abs(ledger["residual_m3"]) < 1.e-6 and solver.time == t
            np.testing.assert_allclose(ocean.sum(), ledger["boundary_outflow"]-ledger["boundary_inflow"],
                                       rtol=1.e-9, atol=1.e-7)
            frames.append((q, peak, ocean))
            index = int(np.argmax(peak))
            loc = np.argwhere(active)[index]
            rows.append(dict(t=t, steps=stats["steps"], rejected=stats["rejected_cfl_trials"],
                             loop_s=stats["loop_seconds"], balance_s=stats["balance_check_seconds"],
                             read_s=read_s, rain_m3=ledger["rain"], loss_m3=ledger["infiltration"],
                             storage_m3=ledger["storage_m3"], residual_m3=ledger["residual_m3"],
                             coast_m3=float(ocean.sum()), peak_m=float(peak[index]), peak_row_col=loc.tolist(),
                             peak_extent=[int((peak >= h).sum()) for h in (.001, .01, .1)]))
            print("refined interval", cap, json.dumps(rows[-1]), flush=True)
    result = dict(cap_s=cap, predictor=predictor, build_s=built-start, prepare_s=ready-built,
                  wall_s=perf_counter()-start, steps=sum(row["steps"] for row in rows),
                  rejected=sum(row["rejected"] for row in rows), loop_s=sum(row["loop_s"] for row in rows),
                  windows=rows)
    if cap == 1.:
        assert (result["steps"], result["rejected"]) == (745, 1)
    return frames, result


def difference(frame, reference):
    q, peak, ocean = frame
    target, high, coast = reference
    delta = q-target
    return dict(rms=np.sqrt(np.mean(delta*delta, axis=0)).tolist(), maximum=np.max(abs(delta), axis=0).tolist(),
                peak_max_m=float(np.max(abs(peak-high))), peak_rms_m=float(np.sqrt(np.mean((peak-high)**2))),
                peak_area_disagreement_m2=[25*int(np.count_nonzero((peak >= h) != (high >= h)))
                                           for h in (.001, .01, .1)],
                final_area_disagreement_m2=[25*int(np.count_nonzero((q[:, 0] >= h) != (target[:, 0] >= h)))
                                            for h in (.001, .01, .1)],
                coastal_delta_m3=float(ocean.sum()-coast.sum()), coast_l1_m3=float(abs(ocean-coast).sum()))


def study(directory):
    fields, runs = [], []
    for cap in (1., .09, .045, .0225, .01125, .005625):
        frames, row = sample(directory, cap)
        fields.append(frames)
        runs.append(row)
        if len(fields) > 1:
            # Emit completed pairs even when a long qualification is interrupted.
            for j, window in enumerate(runs[-2]["windows"]):
                window["to_next"] = difference(fields[-2][j], frames[j])
            print("refined pair", json.dumps(runs[-2]), flush=True)
    for frames, row in zip(fields, runs, strict=True):
        for j, window in enumerate(row["windows"]):
            window["to_finest"] = difference(frames[j], fields[-1][j])
        print("refined result", json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    study(parser.parse_args().directory)
