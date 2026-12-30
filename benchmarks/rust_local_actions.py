# SPDX-License-Identifier: AGPL-3.0-only
"""A fixed-clock directional and transpose check on the prepared river."""
import json
from time import perf_counter

import numpy as np

from floodwarp.hydraulic_adjoint import Observation
from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing


def measure():
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    started = perf_counter()
    with case.solver("rust:cpu") as solver:
        _forcing(solver, case, table[0])
        cells = np.flatnonzero(case.depth > .01)
        ids = cells[np.linspace(0, len(cells)-1, 512, dtype=int)]
        outlets = np.flatnonzero(solver.faces.kind.numpy() == 5)
        rows = []
        for t in np.arange(.5, 4.1, .5):
            rows.extend([Observation(t, ids), Observation(t, ids, "q", 1),
                         Observation(t, outlets, "volume")])
        built = perf_counter()
        with solver.record_trajectory(rows, checkpoint_budget=4) as op:
            assert op.diagnostics["threads"] == 4
            np.testing.assert_array_equal(op.predictions, op.replay())
            rng = np.random.default_rng(2452)
            seed = rng.normal(size=op.predictions.size)
            dm = .005*rng.normal(size=case.grid.n)
            db = np.zeros_like(op.boundary)
            first, end = solver._boundary_ranges["west"]
            db[first:end] = table[0][2]*case.inlet_weights*.1
            direction = dict(manning=dm, boundary=db)
            start = perf_counter()
            tangent = op.jvp(direction)
            middle = perf_counter()
            gradient = op.vjp(seed, fields=direction)
            finish = perf_counter()
            projected = gradient["manning"] @ dm + gradient["boundary"] @ db
            direct = seed @ tangent
            np.testing.assert_allclose(direct, projected, atol=2.e-10, rtol=2.e-9)
            assert np.linalg.norm(tangent) > 1.e-5
            return dict(diagnostics=op.diagnostics, seconds=4., gauges=op.predictions.size,
                        active=case.grid.n, wet_over_1cm=len(cells), identity=flood.input_id(CASE),
                        construction_s=built-started, tangent_s=middle-start, adjoint_s=finish-middle,
                        tangent_norm=float(np.linalg.norm(tangent)),
                        direct=float(direct), projected=float(projected),
                        dot_error=float(abs(direct-projected)))


if __name__ == "__main__":
    print("river derivative", json.dumps(measure()), flush=True)
