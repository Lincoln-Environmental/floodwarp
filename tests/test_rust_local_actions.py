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


@pytest.mark.parametrize("device", ["rust:cpu", "vulkan:0"])
def test_fixed_local_boundaries(device):
    flag = "FLOODWARP_VULKAN" if device == "vulkan:0" else "FLOODWARP_RUST_CPU"
    if os.getenv(flag) != "1":
        pytest.skip(f"Requires {flag}=1")
    grid, inputs = local_case()
    ids = np.r_[np.arange(grid.n), 0, 1]
    rows = [Observation(.059, ids, "q", 1), Observation(.021, ids, "stage", scale=2., offset=3.),
            Observation(.059, ids), Observation(.059, ids, "infiltration")]
    rng = np.random.default_rng(31)
    with build(grid, inputs, device) as solver:
        with solver.record_trajectory(rows, checkpoint_budget=3) as op:
            if device == "vulkan:0":
                assert op.diagnostics["backend"] == "direct_vulkan"
                assert op.diagnostics["adapter"]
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
                for fields in (("manning",), ("q", "infil"), ("boundary",)):
                    part = trial.vjp(seed, fields=fields)
                    assert set(part) == set(fields)
                    for name in fields:
                        np.testing.assert_array_equal(part[name], pulled[name])
                    if trial._plan.settings.get("leaf_selected_gradients"):
                        expected = sum(v.nbytes for v in part.values())
                        if "manning" in fields:
                            expected += op.boundary.nbytes
                        assert trial.diagnostics["reverse"]["gradient_bytes"] == expected
                        if device == "vulkan:0":
                            assert trial.diagnostics["reverse"]["bulk_download_bytes"] == expected
                dot = sum(np.vdot(value, pulled[k]) for k, value in direction.items())
                np.testing.assert_allclose(dot, seed @ trial.jvp(direction), atol=1.e-12, rtol=1.e-10)
            fast = inputs["q"].copy()
            fast[:, 1] = 200.
            with pytest.raises(RuntimeError, match="CFL"):
                op.replay(controls={"q": fast})
            np.testing.assert_array_equal(op.predictions, op.replay())
        assert solver.steps == 0 and solver.time == 0.
        np.testing.assert_array_equal(solver.get_conservative_state(), inputs["q"])


@pytest.mark.parametrize("device", ["rust:cpu", "vulkan:0"])
def test_fixed_local_boundaries_dry_bank(device):
    """Cross a split face and a batch boundary with frozen accepted steps."""
    flag = "FLOODWARP_VULKAN" if device == "vulkan:0" else "FLOODWARP_RUST_CPU"
    if os.getenv(flag) != "1":
        pytest.skip(f"Requires {flag}=1")
    grid, fields = local_case()
    bank = grid.centres[:, 0] > 10.
    fields["q"][bank] = 0.
    fields["rain"][bank] = .0002
    fields["infil"][bank] = .0003
    rng = np.random.default_rng(431287)
    direction = {}
    for name, value in fields.items():
        scale = .00002 if name in ("rain", "infil") else .002
        direction[name] = scale*rng.normal(size=value.shape)
    direction["q"][bank] = 0.
    with build(grid, fields, device) as solver:
        ids = np.arange(grid.n)
        faces = np.arange(solver.faces.axis.size)
        rows = []
        for t in (.024, .145):
            rows.extend([Observation(t, ids, "stage"), Observation(t, ids, "q", 1),
                         Observation(t, ids, "q", 2), Observation(t, faces, "volume"),
                         Observation(t, ids, "rain"), Observation(t, ids, "infiltration"),
                         Observation(t, ids, "boundary_inflow"), Observation(t, ids, "boundary_outflow")])
        with solver.record_trajectory(rows, checkpoint_budget=4, max_steps=100) as op:
            assert len(op.schedule) == 13
            seed = rng.normal(size=len(op.predictions))
            direction["boundary"] = .001*rng.normal(size=op.boundary.shape)
            gradient = op.vjp(seed)
            tangent = op.jvp(direction)
            if device == "vulkan:0":
                reverse = op.diagnostics["reverse"]
                assert reverse["retained_steps"] == min(13, reverse["tape_steps"])
                if reverse["tape_steps"] >= 13:
                    assert reverse["additional_forward_steps"] == 0
                    assert reverse["hydraulic_batches"] < 13
            dot = sum(np.vdot(v, gradient[k]) for k, v in direction.items())
            np.testing.assert_allclose(seed @ tangent, dot, atol=1.e-12)
            controls = dict(fields, boundary=op.boundary)
            values = []
            for eps in (-2.e-6, 2.e-6):
                changed = {k: controls[k]+eps*v for k, v in direction.items()}
                values.append(op.replay(controls=changed))
            np.testing.assert_allclose(tangent, (values[1]-values[0])/4.e-6, atol=1.e-8, rtol=1.e-6)
            np.testing.assert_array_equal(op.replay(), op.predictions)


@pytest.mark.parametrize("device", ["rust:cpu", "vulkan:0"])
@pytest.mark.parametrize("pc", ["packed", "diagonal"])
def test_leaf_gravity_actions(monkeypatch, pc, device):
    """Differentiate coarse/fine fluxes and a partially projected channel."""
    flag = "FLOODWARP_VULKAN" if device == "vulkan:0" else "FLOODWARP_RUST_CPU"
    if os.getenv(flag) != "1":
        pytest.skip(f"Requires {flag}=1")
    if device == "vulkan:0":
        monkeypatch.setenv("DW_VK_SURFACE_TAPE_STEPS", "2")
    grid, fields = local_case()
    fields["q"][:, 0] += .68
    x = grid.centres[:, 0]
    dt = .109 if pc == "packed" else .28
    cells = np.arange(grid.n)
    opts = dict(bed_elevation=fields["bed"], manning_n=fields["manning"], maximum_dt=dt,
                implicit_gravity=True, pressure_mask=x < (14 if pc == "packed" else 20),
                pressure_preconditioner=pc)
    with create_local_solver(grid, device=device, **opts) as solver:
        ref = create_local_solver(grid, device="cpu", **opts)
        for m in (solver, ref):
            m.set_water_depth(fields["q"][:, 0])
            m.set_momentum(hu=fields["q"][:, 1], hv=fields["q"][:, 2])
            m.set_source_rates(rain=fields["rain"], infil=fields["infil"])
        fs = np.arange(solver.graph.m)
        rows = [Observation(dt, cells, "stage"), Observation(3*dt, cells), Observation(3*dt, cells, "q", 1),
                Observation(3*dt, cells, "q", 2), Observation(3*dt, fs, "volume")]
        rng = np.random.default_rng(192)
        with solver.record_trajectory(rows, checkpoint_budget=2, max_steps=30) as op:
            assert op.diagnostics["backend"] == ("direct_vulkan" if device == "vulkan:0" else "rust_cpu")
            assert op.diagnostics["pressure_solves"] == len(op.schedule) == 3
            if pc == "packed":
                assert op.diagnostics["pressure_rows"] < grid.n
                assert op.diagnostics["pressure_levels"] == 3
            else:
                assert op.diagnostics["pressure_iterations"] > 9*len(op.schedule)
            volume = np.zeros(len(fs))
            for j, (_, step) in enumerate(op.schedule):
                receipt = ref.step_with_receipt(remaining_time=step)
                volume += receipt.face_volumes.numpy()[:len(fs)]
                if j+1 == op.stops[0]:
                    level = ref.get_conservative_state()[:, 0]+fields["bed"]
            full = np.r_[level, ref.get_conservative_state().T.ravel(), volume]
            np.testing.assert_allclose(op.predictions, full, atol=1.e-10, rtol=1.e-9)
            np.testing.assert_array_equal(op.predictions, op.replay())
            direction = {k: rng.normal(size=v.shape)*(.00002 if k in ("infil", "rain") else .002)
                         for k, v in fields.items()}
            tangent = op.jvp(direction)
            seed = rng.normal(size=len(tangent))
            gradient = op.vjp(seed, fields=direction)
            dot = sum(np.vdot(value, gradient[k]) for k, value in direction.items())
            np.testing.assert_allclose(dot, seed @ tangent, atol=1.e-10, rtol=2.e-9)
            reverse = op.diagnostics["reverse"]
            if device == "vulkan:0":
                assert reverse["retained_steps"] == 2 and reverse["additional_forward_steps"] == 1
                assert reverse["pressure_solves"] == 7
            else:
                assert reverse["replay_steps"] == 5
                assert reverse["pressure_solves"] == 8
            assert reverse["pressure_max_residual_ratio"]**2 <= 1.01
            if device == "rust:cpu":
                with op.linearized_trial({}) as trial:
                    cached = trial.vjp(seed, fields=direction)
                    assert trial.diagnostics["reverse"]["replay_steps"] < reverse["replay_steps"]
                    for field in direction:
                        np.testing.assert_array_equal(cached[field], gradient[field])
            answers = []
            for eps in (-1.e-5, 1.e-5):
                trial = {k: v+eps*direction[k] for k, v in fields.items()}
                answers.append(op.replay(controls=trial))
            np.testing.assert_allclose(tangent, (answers[1]-answers[0])/2.e-5, atol=1.e-8, rtol=1.e-6)
            fast = fields["q"].copy()
            fast[:, 1] = 200.
            with pytest.raises(RuntimeError, match="CFL"):
                op.replay(controls={"q": fast})
            np.testing.assert_array_equal(op.predictions, op.replay())


@pytest.mark.parametrize("device", ["rust:cpu", "vulkan:0"])
def test_sparse_pressure_windows(device):
    flag = "FLOODWARP_VULKAN" if device == "vulkan:0" else "FLOODWARP_RUST_CPU"
    if os.getenv(flag) != "1":
        pytest.skip(f"Requires {flag}=1")
    grid, inputs = local_case()
    x, y = grid.centres.T
    # Keep the two-ring footprint below half the Vulkan domain.
    channel = x > (15 if device == "vulkan:0" else 12)
    opts = dict(device=device, bed_elevation=np.where(channel, inputs["bed"], 2.),
                manning_n=inputs["manning"], maximum_dt=.12,
                implicit_gravity=True, pressure_mask=channel)
    with create_local_solver(grid, **opts) as full, create_local_solver(grid, **opts) as compact:
        for solver in (full, compact):
            solver.set_water_depth(np.where(channel, 1.-inputs["bed"]+.005*np.cos(y), 0.))
        gauges = [("depth", np.arange(grid.n)), ("volume", np.arange(full.faces.axis.size))]
        for t, rain in ((0., 0.), (.48, np.where((y > 5) & (x < 4), .002, 0.))):
            before = compact.time, compact.steps
            if t:
                previous_faces = compact.get_interval_face_volumes().copy()
            for solver in (full, compact):
                solver.set_source_rates(rain=rain)
            times = t+np.array([.24, .48])
            ref = full.run_gauges(times=times, gauges=gauges)
            report = compact.run_gauges(times=times, gauges=gauges, sparse=True)
            assert report["pressure_solves"] == ref["pressure_solves"] > 0
            assert report["cells"] < ref["cells"]
            assert report["pressure_max_residual_ratio"]**2 <= 1.01
            if device == "vulkan:0":
                assert report["backend"] == "direct_vulkan"
            np.testing.assert_array_equal(report["gauges"], ref["gauges"])
            np.testing.assert_array_equal(compact.get_conservative_state(), full.get_conservative_state())
            np.testing.assert_array_equal(compact.get_interval_face_volumes(), full.get_interval_face_volumes())
            assert abs(compact.cumulative_accounting()["residual"]) < 1.e-10
            if t and compact._plan.settings.get("leaf_undo"):
                compact._plan.take_transfers()
                compact._restore_previous_state(*before)
                assert compact._plan.take_transfers()["bulk_upload_bytes"] == 0
                np.testing.assert_array_equal(compact.get_interval_face_volumes(), previous_faces)
                repeated = compact.run_gauges(times=times, gauges=gauges, sparse=True)
                np.testing.assert_array_equal(repeated["gauges"], ref["gauges"])
                assert compact._plan.take_transfers()["bulk_upload_bytes"] < grid.n*8
                # A host edit following undo must still replace the saved state.
                compact._restore_previous_state(*before)
                compact.cells.q.numpy()[0, 0] = .01
                compact.run_device_loop(duration=.01, sparse=True)
                assert compact._plan.take_transfers()["bulk_upload_bytes"] >= grid.n*7*8
        assert np.all(compact.get_conservative_state()[(y > 5) & (x < 4), 0] > 0.)
        if device == "rust:cpu" and full._plan.settings.get("leaf_undo"):
            worker = full._plan
            state = full.get_conservative_state().copy()
            totals = full.cells.totals.numpy().copy()
            volume = full.get_interval_face_volumes().copy()
            clock = full.time, full.steps
            worker.take_transfers()
            with pytest.raises(RuntimeError, match="step limit"):
                full.run_device_loop(duration=.48, max_steps=1)
            assert (full.time, full.steps) == clock
            np.testing.assert_array_equal(state, full.get_conservative_state())
            np.testing.assert_array_equal(totals, full.cells.totals.numpy())
            np.testing.assert_array_equal(volume, full.get_interval_face_volumes())
            full.run_device_loop(duration=.48)
            assert full._plan is worker
            assert worker.take_transfers()["bulk_upload_bytes"] == 0
            assert abs(full.cumulative_accounting()["residual"]) < 1.e-10


@pytest.mark.skipif(os.getenv("FLOODWARP_VULKAN") != "1", reason="Requires Vulkan worker")
def test_leaf_gravity_trial_checkpoints(monkeypatch):
    """Sparse pressure observations span the tape and two stored cuts."""
    monkeypatch.setenv("DW_VK_SURFACE_TAPE_STEPS", "3")
    grid, fields = local_case()
    x = grid.centres[:, 0]
    ids = np.arange(0, grid.n, 5)
    with create_local_solver(grid, device="vulkan:0", bed_elevation=fields["bed"],
                             manning_n=fields["manning"], maximum_dt=.109, implicit_gravity=True,
                             pressure_mask=x < 14, pressure_preconditioner="packed") as solver:
        solver.set_water_depth(.68+fields["q"][:, 0])
        solver.set_momentum(hu=fields["q"][:, 1], hv=fields["q"][:, 2])
        rows = [Observation(.218, ids), Observation(1.09, ids, "q", 1)]
        with solver.record_trajectory(rows, checkpoint_budget=3, max_steps=20) as op:
            assert len(op.schedule) == 10
            seed = np.linspace(-1., 1., len(op.predictions))
            with op.linearized_trial({"manning": fields["manning"]*1.05}) as trial:
                cached = trial.vjp(seed, fields=["manning"])["manning"]
                reused = trial.diagnostics["reverse"]
                assert reused["additional_forward_steps"] == 7
                assert reused["pressure_solves"] == 27
                assert reused["pressure_max_residual_ratio"]**2 <= 1.01
                # The prior reverse consumed the trial's tape and cuts.
                rebuilt = trial.vjp(seed, fields=["manning"])["manning"]
                assert trial.diagnostics["reverse"]["additional_forward_steps"] > 7
                np.testing.assert_array_equal(cached, rebuilt)
            np.testing.assert_array_equal(op.replay(), op.predictions)
        assert solver.steps == 0 and solver.time == 0.
