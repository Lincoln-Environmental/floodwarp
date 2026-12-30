# SPDX-License-Identifier: AGPL-3.0-only
"""Separate the refinement interface, pressure mask and clock on the shipped river."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing, _set_state, differences
from .floodplain_switching import hydrograph


def observe(case, q, storm, method, cap, inner=None):
    start = perf_counter()
    with case.solver("rust:cpu", integration=method) as solver:
        if cap is not None:
            solver.maximum_dt = cap
        if inner is not None:
            solver.configure_cpu_schedule(maximum_substep=inner)
        _set_state(solver, q)
        _forcing(solver, case, (0, 0, *storm[2:]))
        setup = solver.prepare()
        assert setup["threads"] == 4
        np.testing.assert_array_equal(q, solver.get_conservative_state())
        ready = perf_counter()
        stats = solver.run_device_loop(duration=storm[1])
        finished = perf_counter()
        if inner is not None:
            assert stats["maximum_substep"] == inner and stats["substeps"]*inner >= storm[1]-1.e-10
        budget = solver.cumulative_accounting()
        state = solver.get_conservative_state().copy()
        faces = solver.get_interval_face_volumes().copy()
        assert abs(budget["residual"]) <= 1.e-4 and solver.time == storm[1]
        assert stats.get("pressure_max_residual_ratio", 0.)**2 <= 1.01
        assert np.isfinite(faces).all() and np.isfinite(state).all() and state[:, 0].min() >= 0.
        injected = storm[1]*np.array([storm[2], storm[3]*case.grid.areas.sum()/3.6e6])
        np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]], injected, rtol=1.e-8, atol=1.e-6)
    info = dict(method=method, cap_s=cap, maximum_substep=inner, preparation_s=ready-start, interval_s=finished-ready,
                total_s=perf_counter()-start, stats=stats, budget=budget)
    return info, state, faces


def location(case, q, ref, faces, volumes):
    error = np.abs(q[:, 0]-ref[:, 0])
    i = int(error.argmax())
    x, y = case.grid.centres.T
    # The production narrow pressure region ends at this offset, independently
    # of the local 5 m / 10 m interface and the channel roughness boundary.
    offset = np.abs(y-flood.centreline(x)[0])
    masks = (offset < 33., offset >= 33.)
    return dict(index=i, xy=case.grid.centres[i].tolist(), width_m=case.grid.widths[i].tolist(),
                offset_m=float(offset[i]), q=q[i].tolist(), reference=ref[i].tolist(),
                max_momentum=np.max(abs(q[:, 1:]-ref[:, 1:]), axis=0).tolist(),
                rms_depth_m=float(np.sqrt(np.mean(error**2))),
                inner_outer_max_m=[float(error[mask].max()) for mask in masks],
                inner_outer_over_cm=[int(np.count_nonzero(error[mask] > .01)) for mask in masks],
                area_over_cm_m2=float(case.grid.areas[error > .01].sum()),
                max_face_m3=float(abs(faces-volumes).max()), **differences(case, q, ref))


def compare_inner(case, initial, storm, reference, volumes):
    for inner in (.3125, .25, .125):
        explicit = None
        for method in ("subcycled", "diagonal"):
            row, state, faces = observe(case, initial, storm, method, None, inner)
            row["error"] = location(case, state, reference, faces, volumes)
            if explicit is None:
                explicit = state, faces
            else:
                q, v = explicit
                row["against_subcycled"] = location(case, state, q, faces, v)
            print("crest inner", json.dumps(row), flush=True)


def run(inner=False):
    case, table = flood.read_case(CASE)
    base, storm = hydrograph(table)[:2]
    assert case.grid.n == 304552 and storm[1] == 120
    with case.solver("rust:cpu") as solver:
        _forcing(solver, case, (0, 0, *base[2:]))
        solver.run_device_loop(duration=base[1], sparse=True)
        initial = solver.get_conservative_state().copy()
    print("crest source", flood.input_id(CASE), *base, *storm, flush=True)
    ref_info, reference, volumes = observe(case, initial, storm, "explicit", .05)
    print("crest clock", json.dumps(ref_info), flush=True)
    if inner:
        return compare_inner(case, initial, storm, reference, volumes)
    previous = {}
    for method, cap in (("explicit", .25), ("single-diagonal", .25), ("single-diagonal", .3125),
                        ("single-diagonal", .375), ("single-diagonal", None),
                        ("subcycled", None), ("diagonal", None), ("wide-packed", None)):
        row, state, faces = observe(case, initial, storm, method, cap)
        row["error"] = location(case, state, reference, faces, volumes)
        if method == "single-diagonal" and cap == .25:
            control, q, v = previous["explicit"]
            row["same_clock"] = all(report["stats"]["steps"] == 480 and
                                    report["stats"]["rejected_cfl_trials"] == 0 for report in (control, row))
            row["against_explicit"] = location(case, state, q, faces, v)
            if row["same_clock"] and not row["stats"]["pressure_solves"]:
                np.testing.assert_array_equal(q, state)
                np.testing.assert_array_equal(v, faces)
        if method in ("diagonal", "wide-packed"):
            _, q, v = previous["subcycled"]
            row["against_subcycled"] = location(case, state, q, faces, v)
        if method in ("explicit", "subcycled"):
            previous[method] = row, state, faces
        print("crest clock", json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inner", action="store_true", help="Refine only the subcycled mesh")
    run(parser.parse_args().inner)
