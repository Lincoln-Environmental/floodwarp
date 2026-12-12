"""Geometry pullbacks through surveyed openings and donor sill budgets."""

import numpy as np
import pytest

pytest.importorskip("warp")
from floodwarp.fv2_solver import HancockSolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation


def _openings(delta):
    direction = dict(
        structure_width=np.array([0., .07, .13, .15]),
        structure_height=np.array([0., 0., .03, -.02]),
        structure_invert_a=np.array([0., -.025, .014, .035]),
        structure_invert_b=np.array([0., .018, .01, 0.]),
        structure_crest=np.array([.013, 0., 0., 0.]),
    )
    width, height, inlet, outlet, crest = [delta*value for value in direction.values()]
    records = [
        dict(id="crest", type="weir", weir_type="broad_crested", crest_elevation_m=.18+crest[0],
             discharge_coefficient=.62, crest_length_m=1.2),
        dict(id="circle", type="culvert", shape="circular", diameter_m=.56+width[1],
             inlet_invert_m=.04+inlet[1], outlet_invert_m=.18+outlet[1], manning_n=.017, length_m=.8),
        dict(id="box", type="culvert", shape="box", width_m=120.+width[2], height_m=.36+height[2],
             inlet_invert_m=.305+inlet[2], outlet_invert_m=.01+outlet[2]),
        dict(id="bridge", type="bridge", opening_width_m=1.2+width[3], opening_height_m=.085+height[3],
             opening_invert_m=.195+inlet[3], entrance_loss_coefficient=.5),
    ]
    for i, record in enumerate(records):
        a, b = (1, 9) if i != 3 else (9, 1)
        record.update(inlet_col=a, outlet_col=b, inlet_row=i, outlet_row=i)
    rng = np.random.default_rng(989)
    bed = rng.normal(0., .003, size=(5, 11))
    q = rng.uniform(-.02, .02, size=(bed.size, 3))
    q[:, 0] = np.tile(np.linspace(.38, .09, 11), 5)+rng.normal(size=bed.size)*.003
    solver = HancockSolver(nx=11, ny=5, dx=1., dy=.9, bed_elevation=bed, active_mask=np.ones_like(bed),
                            manning_n=np.full_like(bed, .03), maximum_dt=.02, device="cpu",
                            execution_mode="tiles", structures=records)
    solver.q.assign(q)
    return solver, direction


def test_hancock_opening_geometry():
    time = .019
    gauges = [1, 9, 12, 20, 23, 31, 34, 42]
    rows = [Observation(time, gauges), Observation(time, np.arange(4), "structure_discharge")]
    solver, direction = _openings(0.)
    op = HydraulicLinearization(solver, rows)
    np.testing.assert_array_equal(op.replay(), op.predictions)
    # The high inlet sill limits donor drawdown independent of barrel width.
    assert 0. < solver._structures.scale.numpy()[4, 0] < 1.
    tangent = op.jvp(direction)
    seed = np.random.default_rng(688).normal(size=tangent.shape)
    gradient = op.vjp(seed, fields=direction)
    lhs = seed @ tangent
    rhs = sum(np.vdot(gradient[k], d) for k, d in direction.items())
    np.testing.assert_allclose(lhs, rhs, rtol=1.e-10, atol=1.e-12)
    assert tangent[4] == pytest.approx(direction["structure_invert_a"][2], abs=1.e-13)
    for step in (1.e-4, 1.e-5):
        values = []
        for delta in (-step, step):
            public, _ = _openings(delta)
            public.step(remaining_time=time)
            values.append(np.concatenate((public.q.numpy()[gauges, 0], public._structures.records.numpy()[:, 0])))
        fd = (values[1]-values[0])/(2.*step)
        print("Geometry relative error", np.linalg.norm(fd-tangent)/np.linalg.norm(fd),
              "transpose", abs(lhs-rhs))
        np.testing.assert_allclose(tangent, fd, rtol=1.e-7, atol=1.e-10)


def _hubs(delta):
    # Two twelve-link endpoints. The first donor has a high-sill
    # prefix followed by low openings. The other hub is a receiver.
    rng = np.random.default_rng(8281)
    bed = rng.normal(0., .001, size=(4, 20))
    q = rng.uniform(-.02, .02, size=(bed.size, 3))
    q[:, 0] = .45+rng.normal(0., .003, size=bed.size)
    q[24:36, 0] -= .35
    q[58, 0] -= .32
    direction = dict(q=rng.normal(size=q.shape)*.03,
                     structure_width=rng.normal(size=24)*.15,
                     structure_invert_a=rng.normal(size=24)*.02)
    records = []
    for link in range(24):
        hub_donates = link < 12
        row = 1 if hub_donates else 2
        width = 2.6
        sill = .03
        if hub_donates:
            width = 20. if link < 4 else .4
            sill = .4-.002*link if link < 4 else .03-.001*link
        records.append(dict(id=f"box-{link}", type="culvert", shape="box", height_m=.6,
                            width_m=width+delta*direction["structure_width"][link],
                            inlet_invert_m=sill+delta*direction["structure_invert_a"][link],
                            outlet_invert_m=.01, inlet_row=row, outlet_row=row,
                            inlet_col=1 if hub_donates else 4+link%12,
                            outlet_col=4+link if hub_donates else 18))
    solver = HancockSolver(nx=20, ny=4, dx=1., dy=1., bed_elevation=bed, active_mask=np.ones_like(bed),
                            manning_n=np.full_like(bed, .03), maximum_dt=.02, device="cpu",
                            execution_mode="tiles", structures=records)
    solver.q.assign(q+delta*direction["q"])
    return solver, direction


def test_many_incident_links():
    time = .014
    cells = [21, 24, 31, 51, 58]
    rows = [Observation(time, cells, component=i) for i in range(3)]
    rows.append(Observation(time, np.arange(24), "structure_volume"))
    solver, direction = _hubs(0.)
    op = HydraulicLinearization(solver, rows)
    links = solver._structures
    assert np.diff(links.offsets.numpy()).max() == 12
    room = links.head_room.numpy()
    request = links.request.numpy()
    donor, receiver = links.scale.numpy()[0, 0], links.scale.numpy()[-1, 1]
    assert donor < room[:12].min()/request[:12].sum() < 1.
    assert receiver == pytest.approx(room[12:].min()/request[12:].sum())
    assert receiver < 1.
    tangent = op.jvp(direction)
    seed = np.random.default_rng(832).normal(size=tangent.size)
    gradient = op.vjp(seed, fields=direction)
    lhs = seed @ tangent
    rhs = sum(np.vdot(gradient[k], d) for k, d in direction.items())
    np.testing.assert_allclose(lhs, rhs, rtol=1.e-10, atol=1.e-12)
    step = 1.e-5
    values = []
    for delta in (-step, step):
        public, _ = _hubs(delta)
        public.step(remaining_time=time)
        values.append(np.concatenate((public.q.numpy()[cells].T.ravel(), public._structures.actual.numpy())))
    fd = (values[1]-values[0])/(2.*step)
    print("Hub relative error", np.linalg.norm(fd-tangent)/np.linalg.norm(fd), "transpose", abs(lhs-rhs))
    np.testing.assert_allclose(tangent, fd, rtol=1.e-7, atol=1.e-10)
