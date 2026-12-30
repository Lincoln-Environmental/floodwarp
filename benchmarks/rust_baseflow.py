# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduce the published 60 s sparse river comparison on a CPU-only host."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing


def measure(case, forcing, control):
    method = control["integration"]
    assert method in ("explicit", "single-diagonal") and control["sparse"]
    begin = perf_counter()
    with case.solver("rust:cpu", integration=method) as solver:
        _forcing(solver, case, forcing)
        built = perf_counter()
        prepared = solver.prepare()
        ready = perf_counter()
        assert prepared["threads"] == 4 and prepared["backend"] == "rust_cpu"
        before = solver.get_conservative_state().copy()
        start = perf_counter()
        solver.run_device_loop(duration=.62, sparse=True)
        warm = perf_counter()
        solver._restore_previous_state(0., 0)
        restored = perf_counter()
        np.testing.assert_array_equal(before, solver.get_conservative_state())
        intervals = []
        for other in control["intervals"]:
            t0 = perf_counter()
            row = solver.run_device_loop(duration=20., sparse=True)
            t1 = perf_counter()
            q = solver.get_conservative_state()
            t2 = perf_counter()
            budget = solver.cumulative_accounting()
            row.update(advance_s=t1-t0, read_s=t2-t1, wall_s=t2-t0, stop=solver.time, balance=budget)
            for key in ("stop", "steps", "rejected_cfl_trials", "pressure_iterations"):
                assert row.get(key) == other.get(key), (method, key, row.get(key), other.get(key))
            assert abs(budget["residual"]) < 1.e-6 and row.get("pressure_max_residual_ratio", 0.)**2 <= 1.01
            assert np.isfinite(q).all() and q[:, 0].min() >= 0.
            for key in ("storage", "boundary_inflow", "boundary_outflow", "rain", "infiltration"):
                np.testing.assert_allclose(budget[key], other["balance"][key], atol=1.e-7, rtol=0.)
            intervals.append(row)
        assert solver.time == 60. and len(intervals) == 3
    return dict(integration=method, construction_s=built-begin, prepare_s=ready-built, prepared=prepared,
                warmup_s=warm-start, restore_s=restored-warm, intervals=intervals,
                hydraulic_s=sum(row["loop_seconds"] for row in intervals),
                wall_s=sum(row["wall_s"] for row in intervals))


def run():
    archive = Path(__file__).with_name("leaf_baseflow_gtx1050.json")
    control = json.loads(archive.read_text())["packedthreads"]
    begin = perf_counter()
    case, table = flood.read_case(CASE)
    read = perf_counter()-begin
    identity = flood.input_id(CASE)
    assert identity == control["identity"] and case.grid.n == 304552
    for run in control["runs"]:
        result = measure(case, table[0], run)
        print("short river", json.dumps(dict(identity=identity, read_s=read, **result)), flush=True)


if __name__ == "__main__":
    run()
