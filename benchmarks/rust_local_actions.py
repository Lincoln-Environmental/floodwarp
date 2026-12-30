# SPDX-License-Identifier: AGPL-3.0-only
"""A fixed-clock directional and transpose check on the prepared river."""
import json
from time import perf_counter

import numpy as np

from floodwarp.hydraulic_adjoint import Observation
from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing


def observation_times(pressure):
    # At baseflow the 0.5 s explicit clock does not select any pressure rows.
    return .62*np.arange(1, 5) if pressure else .5*np.arange(1, 9)


def measure(device="rust:cpu", *, checkpoint_budget=4, before_run=None, integration="explicit", short_clock=False):
    """Compare native signed-mesh workers on the same controls, samples and objective weights."""
    if device not in ("rust:cpu", "vulkan:0"):
        raise ValueError("Expected a native signed-mesh action backend")
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    started = perf_counter()
    if integration not in ("explicit", "single-packed", "single-diagonal"):
        raise ValueError("Select a single-rate integration")
    pressure = integration != "explicit"
    times = np.arange(1., 9.) if pressure and not short_clock else observation_times(pressure)
    with case.solver(device, integration=integration) as solver:
        _forcing(solver, case, table[0])
        cells = np.flatnonzero(case.depth > .01)
        ids = cells[np.linspace(0, len(cells)-1, 512, dtype=int)]
        outlets = np.flatnonzero(solver.faces.kind.numpy() == 5)
        rows = []
        for t in times:
            rows.extend([Observation(t, ids), Observation(t, ids, "q", 1),
                         Observation(t, outlets, "volume")])
        built = perf_counter()
        if before_run:
            before_run("record")
        with solver.record_trajectory(rows, checkpoint_budget=checkpoint_budget) as op:
            if device == "rust:cpu":
                assert op.diagnostics["threads"] == 4
            else:
                assert op.diagnostics["backend"] == "direct_vulkan"
            if before_run:
                before_run("replay")
            np.testing.assert_array_equal(op.predictions, op.replay())
            rng = np.random.default_rng(2452)
            seed = rng.normal(size=op.predictions.size)
            dm = .005*rng.normal(size=case.grid.n)
            db = np.zeros_like(op.boundary)
            first, end = solver._boundary_ranges["west"]
            db[first:end] = table[0][2]*case.inlet_weights*.1
            direction = dict(manning=dm, boundary=db)
            if before_run:
                before_run("tangent")
            start = perf_counter()
            tangent = op.jvp(direction)
            middle = perf_counter()
            if before_run:
                before_run("reverse")
            reverse = perf_counter()
            gradient = op.vjp(seed, fields=direction)
            finish = perf_counter()
            projected = gradient["manning"] @ dm + gradient["boundary"] @ db
            direct = seed @ tangent
            np.testing.assert_allclose(direct, projected, atol=2.e-10, rtol=2.e-9)
            assert np.linalg.norm(tangent) > 1.e-5
            if pressure:
                assert op.diagnostics["pressure_solves"] > 0
                for key in ("replay", "reverse", "tangent"):
                    totals = op.diagnostics[key]
                    assert totals["pressure_max_residual_ratio"]**2 <= 1.01
                    assert totals["pressure_solves"] >= op.diagnostics["pressure_solves"]
            return dict(diagnostics=op.diagnostics, seconds=float(times[-1]), times_s=times.tolist(), method=integration, gauges=op.predictions.size,
                        active=case.grid.n, wet_over_1cm=len(cells), identity=flood.input_id(CASE),
                        construction_s=built-started, tangent_s=middle-start, adjoint_s=finish-reverse,
                        prediction_norm=float(np.linalg.norm(op.predictions)),
                        forecast=float(seed @ op.predictions),
                        gradient_norm={k: float(np.linalg.norm(v)) for k, v in gradient.items()},
                        tangent_norm=float(np.linalg.norm(tangent)),
                        direct=float(direct), projected=float(projected),
                        dot_error=float(abs(direct-projected)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integration", choices=["explicit", "single-packed", "single-diagonal"], default="explicit")
    parser.add_argument("--short-clock", action="store_true", help="Sample four pressure steps of 0.62 s")
    parser.add_argument("--device", choices=["rust:cpu", "vulkan:0"], default="rust:cpu")
    args = parser.parse_args()
    print("river derivative", json.dumps(measure(args.device, integration=args.integration, short_clock=args.short_clock)), flush=True)
