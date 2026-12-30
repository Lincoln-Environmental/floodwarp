# SPDX-License-Identifier: AGPL-3.0-only
"""Measure resident gauge output on the baseflow of the six-week channel."""

from time import perf_counter

import numpy as np

from .floodplain_crest import _forcing


def channel(case, table, before_run=None):
    """Compare identical time boundaries with full and sparse intermediate output."""
    nodes = np.linspace(0, case.grid.n-1, 64, dtype=int)
    nodes[:32] = np.flatnonzero(case.depth > .001)[::max(1, np.count_nonzero(case.depth > .001)//32)][:32]
    gauges = [("depth", nodes), ("hu", nodes)]
    times = np.arange(20., 121., 20.)
    with case.solver("vulkan:0", integration="auto") as solver:
        _forcing(solver, case, table[0])
        prepared = solver.prepare()
        start = solver.get_conservative_state().copy()
        solver.run_device_loop(duration=1.)
        solver._restore_previous_state(0., 0)
        report = dict(device=prepared, cells=case.grid.n, gauge_cells=nodes.tolist(), times=times.tolist())
        for mode in ("full", "gauges"):
            if before_run is not None:
                before_run(mode, 0)
            solver._plan.take_transfers()
            begin = perf_counter()
            if mode == "full":
                records, samples = [], []
                for t in times:
                    records.append(solver.run_device_loop(duration=t-solver.time))
                    q = solver.get_conservative_state()
                    samples.append(np.r_[q[nodes, 0], q[nodes, 1]])
                elapsed = perf_counter()-begin
                steps = [r["steps"] for r in records]
                trial = dict(loop_seconds=sum(r["loop_seconds"] for r in records),
                             rejected=sum(r["rejected_cfl_trials"] for r in records))
                endpoint = q.copy()
            else:
                record = solver.run_gauges(times=times, gauges=gauges)
                elapsed = perf_counter()-begin
                trial = dict(loop_seconds=record["loop_seconds"], rejected=record["rejected_cfl_trials"])
                np.testing.assert_array_equal(steps, record["window_steps"])
                np.testing.assert_allclose(record["gauges"], samples, atol=1.e-11, rtol=1.e-10)
                error = solver.get_conservative_state()-endpoint
                trial.update(max_error=np.max(np.abs(error), axis=0).tolist(),
                             gauge_max=float(np.max(np.abs(record["gauges"]-samples))))
                np.testing.assert_allclose(error, 0., atol=1.e-10)
            trial.update(wall_s=elapsed, steps=steps, **solver._plan.take_transfers(),
                         water_m3=solver.cumulative_accounting())
            assert abs(trial["water_m3"]["residual"]) < 1.e-4
            report[mode] = trial
            if mode == "full":
                solver.cells.q.assign(start)
                solver.cells.totals.zero_()
                solver.time = 0.
                solver.steps = 0
    return report
