# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in continuous CPU qualification using the shipped models and forcing."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing, _set_state, differences
from .floodplain_switching import hydrograph
from .hancock_month import weekly_forward


def runtime():
    times = resource.getrusage(resource.RUSAGE_CHILDREN)
    return times.ru_utime + times.ru_stime


def continuous():
    control, q, volumes, peak = weekly_forward("cpu")
    report, state, integrated, maximum = weekly_forward("rust:cpu")
    for info, name in ((control, "cpu"), (report, "rust:cpu")):
        steps = sum(row["steps"] for row in info["stats"])
        rejected = sum(row["rejected_cfl_trials"] for row in info["stats"])
        assert steps == 60480 and rejected == 0
        assert max(abs(item["residual"]) for item in info["budget"]) < 1.e-5
        print("weekly", json.dumps(dict(device=name, steps=steps, rejected=rejected,
              loop_s=sum(row["loop_seconds"] for row in info["stats"]), report=info)), flush=True)
    print("weekly differences", np.max(abs(state-q)), np.max(abs(volumes-integrated)),
          np.max(abs(maximum-peak)), flush=True)
    np.testing.assert_allclose(state, q, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(maximum, peak, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(integrated, volumes, atol=1.e-5, rtol=1.e-9)


def refined(*, base_only, method="explicit", compare=False):
    started = perf_counter()
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    phases = hydrograph(table)
    ready = perf_counter()
    cpu = runtime()
    solver = case.solver("rust:cpu", integration=method)
    built = perf_counter()
    expected_inlet = expected_rain = elapsed = 0.
    area = case.grid.areas.sum()
    with solver:
        solver.prepare()
        prepared = perf_counter()
        print("refined setup", json.dumps(dict(identity=flood.input_id(CASE), method=method, cells=case.grid.n,
              loading_s=ready-started, construction_s=built-ready, prepare_s=prepared-built)), flush=True)
        for name, seconds, flow, rain in phases:
            start = perf_counter()
            _forcing(solver, case, (0, 0, flow, rain))
            result = solver.run_device_loop(duration=seconds, sparse=method == "explicit" and rain == 0.)
            if "pressure_max_residual_ratio" in result:
                assert result["pressure_max_residual_ratio"]**2 <= 1.01
            elapsed += seconds
            expected_inlet += flow*seconds
            expected_rain += area*rain*seconds/3.6e6
            read = perf_counter()
            q = solver.get_conservative_state()
            budget = solver.cumulative_accounting()
            assert solver.time == elapsed and np.isfinite(q).all() and np.min(q[:, 0]) >= 0.
            assert abs(budget["residual"]) <= 1.e-4
            np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]],
                                       [expected_inlet, expected_rain], atol=1.e-6, rtol=1.e-8)
            print("refined", json.dumps(dict(phase=name, seconds=seconds, q=flow, rain_mm_h=rain,
                  stats=result, budget=budget, extent_m2=float(case.grid.areas[q[:, 0]>=.05].sum()),
                  peak_m=float(q[:, 0].max()), read_s=perf_counter()-read, total_s=perf_counter()-start)), flush=True)
            if name == "base" and (compare or method == "explicit"):
                # Same mesh, prepared forcing and full 15-minute baseflow.
                original = case.solver("cpu", integration=method)
                _forcing(original, case, (0, 0, flow, rain))
                original.run_device_loop(duration=1., sparse=method == "explicit")
                original._restore_previous_state(0., 0)
                then = perf_counter()
                direct = original.run_device_loop(duration=seconds, sparse=method == "explicit")
                wall = perf_counter()-then
                delta = abs(q-original.get_conservative_state())
                print("base comparison", json.dumps(dict(warp=direct, wall_s=wall,
                      budget=original.cumulative_accounting(), maximum=delta.max(axis=0).tolist(),
                      mean=delta.mean(axis=0).tolist())), flush=True)
                np.testing.assert_allclose(q, original.get_conservative_state(), atol=1.e-6, rtol=1.e-6)
            if base_only:
                break
    print("refined worker CPU seconds", runtime()-cpu, flush=True)


def rank():
    """Use the same state for all schedules at the start of the high-flow pulse."""
    case, table = flood.read_case(CASE)
    base, crest = hydrograph(table)[:2]
    assert case.grid.n == 304552
    with case.solver("rust:cpu", integration="explicit") as initial:
        _forcing(initial, case, (0, 0, *base[2:]))
        initial.run_device_loop(duration=base[1], sparse=True)
        q = initial.get_conservative_state().copy()
    _, duration, discharge, rain = crest
    expected = [discharge*duration, rain*duration*case.grid.areas.sum()/3.6e6]
    print("rank setup", flood.input_id(CASE), duration, discharge, rain, flush=True)
    reference = None
    for method in ("explicit", "subcycled", "single-packed", "diagonal", "packed", "auto"):
        start = perf_counter()
        with case.solver("rust:cpu", integration=method) as solver:
            _set_state(solver, q)
            _forcing(solver, case, (0, 0, discharge, rain))
            constructed = perf_counter()
            solver.prepare()
            ready = perf_counter()
            result = solver.run_device_loop(duration=duration)
            budget = solver.cumulative_accounting()
            state = solver.get_conservative_state()
            assert solver.time == duration and np.isfinite(state).all() and np.min(state[:, 0]) >= 0.
            assert abs(budget["residual"]) <= 1.e-4
            np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]], expected,
                                       rtol=1.e-8, atol=1.e-6)
            if method == "explicit":
                reference = state.copy()
            report = dict(method=method, construction_s=constructed-start, prepare_s=ready-constructed,
                          stats=result, budget=budget, differences=differences(case, state, reference))
            if result.get("pressure_solves"):
                assert result["pressure_max_residual_ratio"]**2 <= 1.01
            print("rank", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("weekly", "base", "switching", "rank"))
    parser.add_argument("--method", choices=flood.INTEGRATIONS, default="explicit")
    parser.add_argument("--compare", action="store_true", help="time Warp baseflow for this method too")
    args = parser.parse_args()
    if args.case == "weekly":
        continuous()
    elif args.case == "rank":
        rank()
    else:
        refined(base_only=args.case == "base", method=args.method, compare=args.compare)
