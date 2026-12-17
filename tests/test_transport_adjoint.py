"""Perturb complete accepted native transport steps, including flux assembly."""

import numpy as np
from floodwarp.transport import FlowInterval, StructuredGrid3D, TransientTransportSolver
from floodwarp.transport_adjoint import TransportStep


def limited(eps=0.0):
    grid = StructuredGrid3D(3, 1, 1)
    w = np.ones(grid.shape)
    dm = np.array([-0.1, 0.3, 0.4])
    mass = np.array([0.02, 0.3, 1.5]) + eps * dm
    solver = TransientTransportSolver(grid, backend="warp")
    solver.reset(mass.reshape(grid.shape), water_volume=w)
    packet = FlowInterval(
        0.0,
        1.0,
        w,
        w,
        np.full((1, 1, 4), 0.75 + eps * 0.1),
        np.zeros((1, 2, 3)),
        np.zeros((2, 1, 3)),
        inflow_concentrations={"xmin": 0.15},
    )
    if eps:
        solver.advance(packet)
        return solver.snapshot()["solute_mass"].ravel()
    op = TransportStep.from_interval(solver, packet)
    dq = np.r_[np.full(4, 0.1), np.zeros(12)]
    return op, dict(mass=dm, start_water_flow=dq, end_water_flow=dq)


def test_muscl_donor_limiter():
    op, d = limited()
    assert op.metrics["limited_faces"] > 0
    tangent = op.jvp(d)["mass"].numpy()
    h = 1.0e-5
    np.testing.assert_allclose(tangent, (limited(h) - limited(-h)) / (2.0 * h), atol=1.0e-10, rtol=1.0e-8)
    weights = np.array([0.2, 0.5, -0.8])
    grad = op.vjp({"mass": weights})
    np.testing.assert_allclose(
        tangent @ weights, sum(v @ grad[k].numpy() for k, v in d.items()), atol=1.0e-12, rtol=1.0e-12
    )
