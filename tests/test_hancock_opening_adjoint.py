"""Geometry pullbacks through surveyed openings and donor sill budgets."""

import numpy as np
import pytest

pytest.importorskip("warp")
from floodwarp.fv2_solver import HancockSolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation


def _openings(delta):
    direction = dict(
        structure_width=np.array([0.0, 0.07, 0.13, 0.15]),
        structure_height=np.array([0.0, 0.0, 0.03, -0.02]),
        structure_invert_a=np.array([0.0, -0.025, 0.014, 0.035]),
        structure_invert_b=np.array([0.0, 0.018, 0.01, 0.0]),
        structure_crest=np.array([0.013, 0.0, 0.0, 0.0]),
    )
    width, height, inlet, outlet, crest = [delta * value for value in direction.values()]
    records = [
        dict(
            id="crest",
            type="weir",
            weir_type="broad_crested",
            crest_elevation_m=0.18 + crest[0],
            discharge_coefficient=0.62,
            crest_length_m=1.2,
        ),
        dict(
            id="circle",
            type="culvert",
            shape="circular",
            diameter_m=0.56 + width[1],
            inlet_invert_m=0.04 + inlet[1],
            outlet_invert_m=0.18 + outlet[1],
            manning_n=0.017,
            length_m=0.8,
        ),
        dict(
            id="box",
            type="culvert",
            shape="box",
            width_m=120.0 + width[2],
            height_m=0.36 + height[2],
            inlet_invert_m=0.305 + inlet[2],
            outlet_invert_m=0.01 + outlet[2],
        ),
        dict(
            id="bridge",
            type="bridge",
            opening_width_m=1.2 + width[3],
            opening_height_m=0.085 + height[3],
            opening_invert_m=0.195 + inlet[3],
            entrance_loss_coefficient=0.5,
        ),
    ]
    for i, record in enumerate(records):
        a, b = (1, 9) if i != 3 else (9, 1)
        record.update(inlet_col=a, outlet_col=b, inlet_row=i, outlet_row=i)
    rng = np.random.default_rng(989)
    bed = rng.normal(0.0, 0.003, size=(5, 11))
    q = rng.uniform(-0.02, 0.02, size=(bed.size, 3))
    q[:, 0] = np.tile(np.linspace(0.38, 0.09, 11), 5) + rng.normal(size=bed.size) * 0.003
    solver = HancockSolver(
        nx=11,
        ny=5,
        dx=1.0,
        dy=0.9,
        bed_elevation=bed,
        active_mask=np.ones_like(bed),
        manning_n=np.full_like(bed, 0.03),
        maximum_dt=0.02,
        device="cpu",
        execution_mode="tiles",
        structures=records,
    )
    solver.q.assign(q)
    return solver, direction


def test_hancock_opening_geometry():
    time = 0.019
    gauges = [1, 9, 12, 20, 23, 31, 34, 42]
    rows = [Observation(time, gauges), Observation(time, np.arange(4), "structure_discharge")]
    solver, direction = _openings(0.0)
    op = HydraulicLinearization(solver, rows)
    np.testing.assert_array_equal(op.replay(), op.predictions)
    # The high inlet sill limits donor drawdown independent of barrel width.
    assert 0.0 < solver._structures.scale.numpy()[4, 0] < 1.0
    tangent = op.jvp(direction)
    seed = np.random.default_rng(688).normal(size=tangent.shape)
    gradient = op.vjp(seed, fields=direction)
    lhs = seed @ tangent
    rhs = sum(np.vdot(gradient[k], d) for k, d in direction.items())
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-10, atol=1.0e-12)
    assert tangent[4] == pytest.approx(direction["structure_invert_a"][2], abs=1.0e-13)
    for step in (1.0e-4, 1.0e-5):
        values = []
        for delta in (-step, step):
            public, _ = _openings(delta)
            public.step(remaining_time=time)
            values.append(
                np.concatenate((public.q.numpy()[gauges, 0], public._structures.records.numpy()[:, 0]))
            )
        fd = (values[1] - values[0]) / (2.0 * step)
        print(
            "Geometry relative error",
            np.linalg.norm(fd - tangent) / np.linalg.norm(fd),
            "transpose",
            abs(lhs - rhs),
        )
        np.testing.assert_allclose(tangent, fd, rtol=1.0e-7, atol=1.0e-10)
