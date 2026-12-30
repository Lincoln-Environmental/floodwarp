# SPDX-License-Identifier: AGPL-3.0-only
"""Compare pinned and switching CPU integrators on one hour of the same river."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing
from .floodplain_switching import hydrograph


def mode_steps(events, steps):
    modes = {}
    for index, event in enumerate(events):
        stop = events[index+1]["step"] if index+1 < len(events) else steps
        label = event["mode"]
        modes[label] = modes.get(label, 0)+stop-event["step"]
    if modes:
        assert sum(modes.values()) == steps
    return modes


def measure(case, phases, method, predictor, policy, reference, *, pc=None, sparse_pressure=False):
    begin = perf_counter()
    wet = np.flatnonzero(case.depth > .01)
    ids = wet[np.linspace(0, len(wet)-1, 512, dtype=int)]
    plain = case.infiltration > 0.
    with case.solver("rust:cpu", integration=method, switch_policy=policy,
                     subcycle_predictor=predictor, pressure_preconditioner=pc) as solver:
        _forcing(solver, case, (0., 0., *phases[0][2:]))
        outlets = np.flatnonzero(solver.faces.kind.numpy() == 5)
        assert len(outlets) > 0
        gauges = [("depth", ids), ("hu", ids), ("volume", outlets)]
        built = perf_counter()
        settings = solver.prepare()
        prepared = perf_counter()
        assert settings["threads"] == 4
        inlet = rain = outlet = 0.
        rows = []
        for name, seconds, q, rate in phases:
            times = solver.time+np.arange(20, seconds+1, 20)
            start = perf_counter()
            _forcing(solver, case, (0., 0., q, rate))
            stats = solver.run_gauges(times=times, gauges=gauges, sparse=method == "explicit" or sparse_pressure)
            elapsed = perf_counter()-start
            samples = stats["gauges"]
            state = solver.get_conservative_state().copy()
            ledger = solver.cumulative_accounting()
            assert np.isfinite(state).all() and state[:, 0].min() >= 0.
            assert np.isfinite(samples).all()
            assert stats.get("pressure_max_residual_ratio", 0.)**2 <= 1.01
            assert abs(ledger["residual"]) < 1.e-4
            inlet += seconds*q
            rain += seconds*rate*case.grid.areas.sum()/3.6e6
            outlet += samples[-1, 2*len(ids):].sum()
            np.testing.assert_allclose([ledger["rain"], ledger["boundary_inflow"], ledger["boundary_outflow"]],
                                       [rain, inlet, outlet], atol=1.e-6, rtol=1.e-9)
            np.testing.assert_array_equal(samples[-1, :len(ids)], state[ids, 0])
            reference.setdefault(name, (state, samples))
            before, values = reference[name]
            error = state-before
            levels = samples[:, :len(ids)]-values[:, :len(ids)]
            changed = plain & ((state[:, 0]>.05) != (before[:, 0]>.05))
            modes = mode_steps(stats.get("schedules", []), stats["steps"])
            row = dict(phase=name, wall_s=elapsed, duration_s=seconds, windows=len(times), budget=ledger,
                       max_abs=np.max(np.abs(error), axis=0).tolist(), gauge_depth_max_m=float(np.max(abs(levels))),
                       rms=np.sqrt(np.mean(error**2, axis=0)).tolist(), changed_area_m2=float(case.grid.areas[changed].sum()),
                       mode_steps=modes, max_pressure_ratio=stats.get("pressure_max_residual_ratio", 0.))
            for key in ("loop_seconds", "steps", "rejected_cfl_trials", "substeps", "rejected_substeps",
                        "pressure_solves", "pressure_iterations", "pressure_prepare_s", "pressure_s",
                        "correction_s", "cells", "faces", "list_s"):
                row[key] = stats.get(key, 0)
            rows.append(row)
            print("schedule phase", method, policy, name, elapsed, modes, flush=True)
        assert solver.time == 3600. and sum(row["windows"] for row in rows) == 180
        return dict(method=method, policy=policy, predictor=predictor, settings=settings,
                    pressure_preconditioner=pc, sparse_pressure=sparse_pressure,
                    build_s=built-begin, prepare_s=prepared-built, phases=rows,
                    wall_s=sum(row["wall_s"] for row in rows), loop_s=sum(row["loop_seconds"] for row in rows),
                    steps=solver.steps, rejected_substeps=sum(row["rejected_substeps"] for row in rows),
                    maximum_depth_difference_m=max(row["max_abs"][0] for row in rows),
                    max_gauge_depth_difference_m=max(row["gauge_depth_max_m"] for row in rows),
                    maximum_ledger_error_m3=max(abs(row["budget"]["residual"]) for row in rows))


def run(*, pressure=False):
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    phases = hydrograph(table)
    print("schedule input", flood.input_id(CASE), flush=True)
    reference = {}
    if pressure:
        for mode, predictor, pc in (
            ("auto", "cell", "packed"),
            ("auto", "cell", "diagonal"),
            ("auto", "face", "diagonal"),
            ("single-diagonal", "cell", None),
            ("single-packed", "cell", None),
        ):
            report = measure(case, phases, mode, predictor, "hydraulic", reference,
                             pc=pc, sparse_pressure=mode.startswith("single-"))
            assert sum(p["pressure_solves"] for p in report["phases"]) > 0
            print("pressure schedule", json.dumps(report), flush=True)
        return
    for mode, predictor, policy in (
        ("auto", "cell", "hydraulic"),
        ("auto", "face", "hydraulic"),
        ("auto", "face", "measured"),
        ("subcycled", "face", "hydraulic"),
        ("packed", "face", "hydraulic"),
        ("diagonal", "face", "hydraulic"),
        ("explicit", "cell", "hydraulic"),
        ("single-packed", "cell", "hydraulic"),
    ):
        report = measure(case, phases, mode, predictor, policy, reference)
        print("schedule result", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pressure", action="store_true", help="compare diagonal and packed V-cycle PCG")
    run(pressure=parser.parse_args().pressure)
