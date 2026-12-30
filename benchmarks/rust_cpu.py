# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in continuous CPU qualification using the shipped models and forcing."""
import argparse
import json
import resource
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing, _set_state, differences
from .floodplain_switching import diagnostic, hydrograph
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


def policies():
    """Match the short physical GPU diagnostic, including the warm-up and host mirror."""
    case, table = flood.read_case(CASE)
    phases = diagnostic(table)
    assert case.grid.n == 304552
    print("policy inputs", flood.input_id(CASE), flush=True)
    reference = {}
    variants = (
        ("auto", "cell", "hydraulic"),
        ("auto", "face", "hydraulic"),
        ("explicit", "cell", "hydraulic"),
        ("subcycled", "face", "hydraulic"),
        ("packed", "face", "hydraulic"),
        ("single-packed", "cell", "hydraulic"),
        ("auto", "face", "measured"),
    )
    for method, predictor, policy in variants:
        start = perf_counter()
        with case.solver("rust:cpu", integration=method) as solver:
            solver.configure_cpu_schedule(cpu_policy=policy, subcycle_predictor=predictor)
            built = perf_counter()
            settings = solver.prepare()
            prepared = perf_counter()
            initial = solver.get_conservative_state().copy()
            _forcing(solver, case, (0, 0, *phases[0][2:]))
            solver.run_device_loop(duration=1., sparse=method=="explicit")
            solver._restore_previous_state(0., 0)
            np.testing.assert_array_equal(initial, solver.get_conservative_state())
            assert not solver.cells.totals.numpy().any()
            intervals = []
            expected = np.zeros(2)
            for name, seconds, q, rain in phases:
                _forcing(solver, case, (0, 0, q, rain))
                before = perf_counter()
                result = solver.run_device_loop(duration=seconds, sparse=method=="explicit" and rain==0.)
                wall = perf_counter()-before
                state = solver.get_conservative_state().copy()
                budget = solver.cumulative_accounting()
                assert np.isfinite(state).all() and state[:, 0].min() >= 0.
                assert abs(budget["residual"]) < 1.e-4
                assert result.get("pressure_max_residual_ratio", 0.)**2 <= 1.01
                expected += seconds*np.array([q, rain*case.grid.areas.sum()/3.6e6])
                np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]],
                                           expected, atol=1.e-6, rtol=1.e-8)
                reference.setdefault(name, state)
                delta = state-reference[name]
                wet = state[:, 0]>=.001
                other = reference[name][:, 0]>=.001
                intervals.append(dict(phase=name, wall_s=wall, stats=result, budget=budget,
                                      max_error=np.max(abs(delta), axis=0).tolist(),
                                      rms=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                                      changed_extent_m2=float(case.grid.areas[wet!=other].sum())))
            assert solver.time == 60.
            print("policy", json.dumps(dict(method=method, settings=settings, construction_s=built-start,
                  preparation_s=prepared-built, intervals=intervals, wall_s=sum(i["wall_s"] for i in intervals),
                  loop_s=sum(i["stats"]["loop_seconds"] for i in intervals))), flush=True)


def restart(hours, start_hour=0):
    """Use the original 15-minute forcing with the supplied initial state.

    A nonzero start selects an independent event window. No earlier
    simulated water or catchment history is implied by this time offset.
    """
    if start_hour < 0 or hours < 1 or start_hour + hours > flood.END//flood.HOUR:
        raise ValueError("Select an interval within the 1008-hour forcing record")
    loaded = perf_counter()
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    identity = flood.input_id(CASE)+"/auto"
    ready = perf_counter()
    offset = start_hour*flood.HOUR
    if start_hour:
        identity += f"/initial-at-{start_hour}h"
    first = offset//flood.PERIOD
    records = table[first:first+hours*flood.HOUR//flood.PERIOD].copy()
    records[:, :2] -= offset
    plain = case.roughness != flood.CHANNEL_N
    maximum_extent = maximum_plain_depth = worst_residual = 0.
    worst_pressure = 0.
    work = dict(rejected_cfl_trials=0, substeps=0, rejected_substeps=0, pressure_iterations=0,
                pressure_solves=0, cells=0, faces=0, rebuilds=0, pressure_prepare_s=0.,
                pressure_s=0., list_s=0.)
    periods = {}
    history = []
    peak = case.depth.copy()
    hydraulic = output = checkpoints = setup = 0.
    expected = np.zeros(2)
    area = case.grid.areas.sum()
    cpu = runtime()
    previous_outflow = 0.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with case.solver("rust:cpu", integration="auto") as solver:
            solver.prepare()
            constructed = perf_counter()
            for i, record in enumerate(records):
                left, right, q, rain = record
                _forcing(solver, case, record)
                stats = solver.run_device_loop(duration=right-left)
                hydraulic += stats["loop_seconds"]
                setup += stats["interval_seconds"]-stats["loop_seconds"]
                start = perf_counter()
                budget, h = solver.cumulative_accounting(return_depth=True)
                np.maximum(peak, h, out=peak)
                expected += (right-left)*np.array([q, rain*area/3.6e6])
                np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]],
                                           expected, atol=1.e-6, rtol=1.e-8)
                assert abs(budget["residual"]) < 1.e-4 and solver.time == right
                assert stats["pressure_max_residual_ratio"]**2 <= 1.01
                worst_pressure = max(worst_pressure, stats["pressure_max_residual_ratio"])
                worst_residual = max(worst_residual, abs(budget["residual"]))
                outflow = (budget["boundary_outflow"]-previous_outflow)/(right-left)
                previous_outflow = budget["boundary_outflow"]
                maximum_extent = max(maximum_extent, float(case.grid.areas[plain & (h>.05)].sum()))
                maximum_plain_depth = max(maximum_plain_depth, float(h[plain].max()))
                for key in work:
                    work[key] += stats.get(key, 0)
                phase = "dry"
                if start_hour:
                    phase = "base"
                    for edge, name in zip(flood.FLOOD, ("rise", "plateau", "recession", "after"), strict=True):
                        if left + offset >= edge:
                            phase = name
                elif rain > 0.:
                    phase = "excess" if rain > flood.INFILTRATION_MM_H else "rain_within_loss"
                elif left >= (flood.STORMS[0][0]+flood.STORMS[0][1]/2)*flood.HOUR:
                    phase = "after_rain"
                item = periods.setdefault(phase, dict(intervals=0, steps=0, substeps=0, hydraulic_s=0.))
                item["intervals"] += 1
                item["steps"] += stats["steps"]
                item["substeps"] += stats.get("substeps", 0)
                item["hydraulic_s"] += stats["loop_seconds"]
                history.append([right, solver.steps, *(budget[k] for k in flood.BUDGET_KEYS),
                                h.max(), case.grid.areas[h>=.05].sum()])
                output += perf_counter()-start
                # Include one interior checkpoint for an independent restart.
                if (right % flood.HOUR == 0 and i+1 < len(records)) or i+2 == len(records):
                    start = perf_counter()
                    flood.save_progress(path, solver, identity, history, peak)
                    checkpoints += perf_counter()-start
                if right % flood.HOUR == 0:
                    print("hour", json.dumps(dict(time=right, forcing_hour=(offset+right)/flood.HOUR,
                          last_inlet_m3_s=q, last_outlet_m3_s=outflow, steps=solver.steps, hydraulic_s=hydraulic,
                          output_s=output, checkpoints_s=checkpoints, budget=budget,
                          plain_max_m=float(h[plain].max()), plain_over_5cm_m2=float(case.grid.areas[plain & (h>.05)].sum()),
                          final_interval_rain_mm_h=rain)), flush=True)
            state = solver.get_conservative_state().copy()
            totals = solver.cells.totals.numpy().copy()
            volumes = solver.get_interval_face_volumes().copy()
        wall = perf_counter()-loaded
        worker = runtime()-cpu
        with case.solver("rust:cpu", integration="auto") as restored:
            start = perf_counter()
            previous, maximum = flood.restore_progress(path, restored, identity)
            restore_s = perf_counter()-start
            np.testing.assert_array_equal(previous, history[:-1])
            _forcing(restored, case, records[-1])
            replayed = restored.run_device_loop(duration=flood.PERIOD)
            assert restored.time == hours*flood.HOUR and restored.steps == history[-1][1]
            np.testing.assert_array_equal(state, restored.get_conservative_state())
            np.testing.assert_array_equal(totals, restored.cells.totals.numpy())
            np.testing.assert_array_equal(volumes, restored.get_interval_face_volumes())
            np.testing.assert_array_equal(peak, np.maximum(maximum, state[:, 0]))
        print("continuation", json.dumps(dict(identity=identity, cells=case.grid.n, hours=hours, start_hour=start_hour,
              steps=history[-1][1], budget=budget, load_s=ready-loaded, prepare_s=constructed-ready,
              worker_cpu_s=worker, hydraulic_s=hydraulic, binding_and_sync_s=setup, output_s=output,
              checkpoints_s=checkpoints, wall_s=wall, restored_from_s=previous[-1][0], restore_s=restore_s,
              bytes=(path/"checkpoint.npz").stat().st_size, replay_s=replayed["loop_seconds"],
              exact_state_totals_peak_and_faces=True, work=work, periods=periods, worst_residual_m3=worst_residual,
              maximum_pressure_ratio=worst_pressure, maximum_sampled_extent_m2=maximum_extent,
              maximum_sampled_plain_depth_m=maximum_plain_depth)), flush=True)


def crest_accuracy():
    """Separate differences between implementations, timestep choices and integration methods."""
    case, table = flood.read_case(CASE)
    base, storm = hydrograph(table)[:2]
    assert case.grid.n == 304552
    with case.solver("rust:cpu", integration="explicit") as initial:
        _forcing(initial, case, (0, 0, *base[2:]))
        initial.run_device_loop(duration=base[1], sparse=True)
        q = initial.get_conservative_state().copy()
    duration = storm[1]
    expected = [storm[2]*duration, storm[3]*duration*case.grid.areas.sum()/3.6e6]
    print("accuracy inputs", flood.input_id(CASE), *storm, flush=True)
    variants = (
        ("packed","rust:cpu",None,"cell","hydraulic"),
        ("packed","cpu",None,"cell","hydraulic"),
        ("explicit","rust:cpu",None,"cell","hydraulic"),
        ("subcycled","rust:cpu",None,"cell","hydraulic"),
        ("packed","rust:cpu",None,"face","hydraulic"),
        ("auto","rust:cpu",None,"face","measured"),
        ("packed","rust:cpu",2.,"cell","hydraulic"),
        ("explicit","rust:cpu",.1,"cell","hydraulic"),
        ("explicit","rust:cpu",.05,"cell","hydraulic"),
    )
    records = []
    fields = []
    for method,device,cap,predictor,policy in variants:
        solver = case.solver(device, integration=method)
        if cap is not None:
            solver.maximum_dt = cap
        _set_state(solver, q)
        _forcing(solver, case, (0, 0, *storm[2:]))
        if device == "cpu":
            solver.run_device_loop(duration=1.)
            solver._restore_previous_state(0.,0)
        else:
            solver.configure_cpu_schedule(cpu_policy=policy, subcycle_predictor=predictor)
            solver.prepare()
        np.testing.assert_array_equal(q, solver.get_conservative_state())
        before = perf_counter()
        stats = solver.run_device_loop(duration=duration)
        wall = perf_counter()-before
        state = solver.get_conservative_state().copy()
        budget = solver.cumulative_accounting()
        if device == "rust:cpu":
            solver.close()
        assert stats.get("pressure_max_residual_ratio",0.)**2 <= 1.01
        assert abs(budget["residual"]) <= 1.e-4 and solver.time == duration
        assert np.isfinite(state).all() and state[:,0].min()>=0.
        np.testing.assert_allclose([budget["boundary_inflow"],budget["rain"]], expected, rtol=1.e-8, atol=1.e-6)
        fields.append(state)
        record = dict(method=method, device=device, cap=cap, predictor=predictor, policy=policy,
                      wall_s=wall, stats=stats, budget=budget)
        records.append(record)
        print("crest run", json.dumps(record), flush=True)
    focus = int(abs(fields[0][:,0]-fields[2][:,0]).argmax())
    print("focus", json.dumps(dict(index=focus, xy=case.grid.centres[focus].tolist(),
          cell_m=case.grid.widths[focus].tolist(), z=case.bed[focus], roughness=case.roughness[focus],
          initial=q[focus].tolist(), final=[state[focus].tolist() for state in fields])), flush=True)
    for i, state in enumerate(fields):
        error = differences(case,state,fields[-1])
        error["rms_depth_m"] = float(np.mean((state[:,0]-fields[-1][:,0])**2)**.5)
        print("short step difference", i, json.dumps(error), flush=True)
    delta = np.abs(fields[0]-fields[1])
    print("backend difference", json.dumps(dict(maximum=delta.max(axis=0).tolist(),
          rms=np.sqrt(np.mean(delta**2,axis=0)).tolist())), flush=True)
    for key in ("steps","substeps","pressure_solves"):
        assert records[0]["stats"][key] == records[1]["stats"][key]
    np.testing.assert_allclose(fields[0],fields[1],rtol=1.e-6,atol=1.e-6)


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
    parser.add_argument("case", choices=("weekly", "base", "switching", "rank", "restart", "policies", "accuracy"))
    parser.add_argument("--hours", type=int, default=6)
    parser.add_argument("--start-hour", type=int, default=0, help="Start forcing at this hour with the supplied initial state")
    parser.add_argument("--method", choices=flood.INTEGRATIONS, default="explicit")
    parser.add_argument("--compare", action="store_true", help="time Warp baseflow for this method too")
    args = parser.parse_args()
    if args.case == "weekly":
        continuous()
    elif args.case == "accuracy":
        crest_accuracy()
    elif args.case == "policies":
        policies()
    elif args.case == "restart":
        restart(args.hours, args.start_hour)
    elif args.case == "rank":
        rank()
    else:
        refined(base_only=args.case == "base", method=args.method, compare=args.compare)
