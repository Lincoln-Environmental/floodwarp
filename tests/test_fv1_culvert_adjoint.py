"""Differentiate real accepted FV1 water and momentum transfers."""

import numpy as np
import pytest

pytest.importorskip("warp")
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation


def _case(delta, *, limited):
    rng = np.random.default_rng(117)
    bed = rng.normal(0.0, 0.003, (5, 11))
    n = bed.size
    q = rng.uniform(-0.02, 0.02, size=(n, 3))
    q[:, 0] = np.tile(np.linspace(0.37, 0.1, 11), 5) + rng.normal(size=n) * 0.01
    direction = dict(q=rng.normal(size=q.shape) * 0.02)
    params = dict(
        diameter=("diameter_m", 0.09),
        invert_a=("inlet_invert_m", 0.02),
        invert_b=("outlet_invert_m", 0.03),
        length=("length_m", 0.25),
        manning=("manning_n", 0.009),
        entrance=("entrance_loss_coefficient", 0.1),
        exit_loss=("exit_loss_coefficient", 0.16),
        capacity=("max_discharge_m3_s", 0.001),
    )
    for name, (_, scale) in params.items():
        direction["structure_" + name] = rng.normal(size=4) * scale
    records = []
    for row in range(4):
        forward = row in (0, 3)
        record = dict(
            id=f"pipe-{row}",
            type="culvert",
            shape="circular",
            inlet_row=row,
            inlet_col=1 if forward else 9,
            outlet_row=row,
            outlet_col=9 if forward else 1,
            diameter_m=0.085 if row == 1 else 0.55,
            inlet_invert_m=0.02,
            outlet_invert_m=0.18 if row == 0 else 0.03,
            length_m=2.0,
            manning_n=0.022,
            entrance_loss_coefficient=0.4,
            exit_loss_coefficient=0.5,
            one_way=row == 2,
            max_discharge_m3_s=0.005 if row == 3 else 5.0,
        )
        if limited and row == 0:
            record.update(diameter_m=2.0, inlet_invert_m=-1.5, outlet_invert_m=-1.4)
        for name, (key, _) in params.items():
            record[key] += delta * direction["structure_" + name][row]
        records.append(record)
    solver = FullSWESolver(
        nx=11,
        ny=5,
        dx=0.35,
        dy=0.37,
        bed_elevation=bed,
        maximum_dt=0.015,
        active_mask=np.ones_like(bed),
        manning_n=np.full_like(bed, 0.03),
        device="cpu",
        structures=records,
        execution_mode="sparse",
    )
    solver.q.assign(q + delta * direction["q"])
    return solver, direction


def test_fv1_culvert_fields_and_transfers():
    limited = True
    end = 0.013
    gauges = [1, 9, 12, 20, 23, 31, 34, 42]
    rows = [Observation(end, gauges, component=j) for j in range(3)]
    rows.extend(
        [
            Observation(end, np.arange(4), "structure_discharge"),
            Observation(end, np.arange(4), "structure_volume"),
        ]
    )
    solver, direction = _case(0.0, limited=limited)
    op = HydraulicLinearization(solver, rows, checkpoint_budget=2)
    ledger = solver._culverts.records.numpy().copy()
    assert ledger[0, 0] > 0.0 and ledger[1, 0] < 0.0 and ledger[2, 0] == 0.0
    assert bool(ledger[0, 5]) == limited
    assert ledger[3, 0] == pytest.approx(0.005)
    np.testing.assert_array_equal(op.predictions, op.replay())
    tangent = op.jvp(direction)
    seed = np.random.default_rng(24).normal(size=len(tangent))
    gradient = op.vjp(seed, fields=direction)
    rhs = sum(np.vdot(gradient[k], d) for k, d in direction.items())
    np.testing.assert_allclose(seed @ tangent, rhs, rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_array_equal(solver._culverts.records.numpy(), ledger)
    for step in (1.0e-4, 1.0e-5):
        values = []
        for delta in (-step, step):
            public, _ = _case(delta, limited=limited)
            earlier = np.empty(0)
            if not limited:
                while public.time < 0.03:
                    public.step(remaining_time=0.03 - public.time)
                earlier = public._culverts.records.numpy()[:2, 0].copy()
            while public.time < end:
                dt = public.step(remaining_time=end - public.time)
            rate = public._culverts.records.numpy()[:, 0]
            values.append(np.concatenate([earlier, public.q.numpy()[gauges].T.ravel(), rate, dt * rate]))
        fd = (values[1] - values[0]) / (2.0 * step)
        error = np.linalg.norm(fd - tangent) / np.linalg.norm(fd)
        print("Relative error", error, "transpose", abs(rhs - seed @ tangent))
        np.testing.assert_allclose(tangent, fd, rtol=2.0e-6, atol=2.0e-9)
