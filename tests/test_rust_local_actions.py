# SPDX-License-Identifier: AGPL-3.0-only
"""Signed-mesh physical controls, independent forward trials and transpose checks."""
import os

import numpy as np
import pytest

from floodwarp import LocalGrid, create_local_solver
from floodwarp.hydraulic_adjoint import Observation


def local_case():
    leaves = [(x, y, 2, 2) for y in range(0, 8, 2) for x in range(0, 8, 2)]
    leaves.extend((x, y, 1, 1) for y in range(8) for x in range(8, 17))
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    rng = np.random.default_rng(99271)
    n = len(x)
    initial = np.column_stack((.31+.02*rng.normal(size=n), .02+.004*rng.normal(size=n),
                               .003*rng.normal(size=n)))
    inputs = dict(bed=.001*(17.-x)+.005*rng.normal(size=n), manning=.025+.001*y, q=initial,
                  rain=np.full(n, .001), infil=np.full(n, .0002))
    return grid, inputs


def build(grid, fields, device, *, slope=.002, discharge=.084, stage=.33):
    solver = create_local_solver(grid, device=device, solver_method="hancock",
                                 bed_elevation=fields["bed"], manning_n=fields["manning"],
                                 boundaries={"north": stage, "south": "free"}, maximum_dt=.012)
    solver.set_boundary_inflow(side="west", discharge_m3_s=np.full(len(solver.graph.boundary("west")[0]), discharge))
    solver.set_boundary_normal_depth(side="east", friction_slope=slope)
    solver.set_water_depth(fields["q"][:, 0])
    solver.set_momentum(hu=fields["q"][:, 1], hv=fields["q"][:, 2])
    solver.set_source_rates(rain=fields["rain"], infil=fields["infil"])
    return solver


def sample(solver, ids):
    solver.run_device_loop(duration=.021)
    levels = solver.get_conservative_state()[ids, 0]+solver.cells.bed.numpy()[ids]
    solver.run_device_loop(duration=.038)
    q = solver.get_conservative_state()
    return np.concatenate((q[ids, 1], 2.*levels+3., q[ids, 0], solver.cells.totals.numpy()[ids, 1]))


@pytest.mark.skipif(os.getenv("FLOODWARP_RUST_CPU") != "1", reason="requires CPU worker")
def test_fixed_local_boundaries():
    grid, inputs = local_case()
    ids = np.r_[np.arange(grid.n), 0, 1]
    rows = [Observation(.059, ids, "q", 1), Observation(.021, ids, "stage", scale=2., offset=3.),
            Observation(.059, ids), Observation(.059, ids, "infiltration")]
    rng = np.random.default_rng(31)
    with build(grid, inputs, "rust:cpu") as solver:
        with solver.record_trajectory(rows, checkpoint_budget=3) as op:
            np.testing.assert_array_equal(op.predictions, op.replay())
            reference = sample(build(grid, inputs, "cpu"), ids)
            np.testing.assert_allclose(op.predictions, reference, rtol=1.e-9, atol=1.e-11)
            direction = {k: rng.normal(size=v.shape)*(.00002 if k in ("infil", "rain") else .002)
                         for k, v in inputs.items()}
            boundary = np.zeros_like(op.boundary)
            for side, value in (("west", .01), ("east", -.0002), ("north", .007)):
                first, last = solver._boundary_ranges[side]
                boundary[first:last] = value
            direction["boundary"] = boundary
            tangent = op.jvp(direction)
            seed = rng.normal(size=len(tangent))
            gradient = op.vjp(seed, fields=direction)
            dot = sum(np.vdot(value, gradient[k]) for k, value in direction.items())
            np.testing.assert_allclose(dot, seed @ tangent, rtol=1.e-10, atol=1.e-12)
            answers = []
            for eps in (-1.e-6, 1.e-6):
                fields = {k: v+eps*direction[k] for k, v in inputs.items()}
                public = build(grid, fields, "cpu", slope=.002-.0002*eps, discharge=.084+.01*eps,
                               stage=.33+.007*eps)
                answers.append(sample(public, ids))
            np.testing.assert_allclose(tangent, (answers[1]-answers[0])/2.e-6, atol=1.e-8, rtol=1.e-6)
            with op.linearized_trial({"manning": 1.1*inputs["manning"]}) as trial:
                np.testing.assert_array_equal(trial.predictions, trial.replay())
                pulled = trial.vjp(seed)
                dot = sum(np.vdot(value, pulled[k]) for k, value in direction.items())
                np.testing.assert_allclose(dot, seed @ trial.jvp(direction), atol=1.e-12, rtol=1.e-10)
            fast = inputs["q"].copy()
            fast[:, 1] = 200.
            with pytest.raises(RuntimeError, match="CFL"):
                op.replay(controls={"q": fast})
            np.testing.assert_array_equal(op.predictions, op.replay())
        assert solver.steps == 0 and solver.time == 0.
        np.testing.assert_array_equal(solver.get_conservative_state(), inputs["q"])
