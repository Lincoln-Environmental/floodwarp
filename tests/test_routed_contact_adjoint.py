"""The second source half step can use newly routed water for contact demand."""
import numpy as np
import pytest

from floodwarp.fv2_solver import HancockSolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation


def make(shift, mode, compact, carry):
    shape = (9, 35)
    depth = np.zeros(shape)
    depth[3:6, :11] = .15
    depth[4, 11] = .00021 + shift*.00008
    rates = np.zeros_like(depth)
    rates[4, 11] = .02 + shift*.006
    solver = HancockSolver(ny=9, nx=35, dx=1., dy=1., device="cpu",
        active_mask=np.ones(shape, bool), bed_elevation=np.zeros_like(depth), manning_n=.035,
        execution_mode=mode, maximum_dt=.04, compact_step=compact, routed_contact_infiltration=carry)
    solver.set_water_depth(depth=depth)
    solver.set_source_rates(infil=rates)
    return solver


def measured(shift, mode, compact, carry=True):
    solver = make(shift, mode, compact, carry)
    solver.run_device_loop(duration=.04)
    uptake = solver.cumulative_infiltration_m()[4, 11]
    solver.run_device_loop(duration=.16)
    return np.r_[uptake, solver.get_water_depth()[4, 10:13]]


@pytest.mark.parametrize("mode,compact", [("dense", False), ("hybrid", True)])
def test_incoming_water_funds_contact_and_adjoint(mode, compact):
    solver = make(0., mode, compact, True)
    site = 4*35+11
    rows = [Observation(.04, [site], "soil"), Observation(.2, np.arange(site-1, site+2))]
    op = HydraulicLinearization(solver, rows, checkpoint_budget=2, device_loop=True)
    np.testing.assert_array_equal(op.predictions, op.replay())
    assert op.predictions[0] > measured(0., mode, compact, False)[0]
    np.testing.assert_allclose(op.predictions[0], .04*.02, atol=1.e-15)
    direction = dict(q=np.zeros((315, 3)), infil=np.zeros(315))
    direction["q"][site, 0] = .00008
    direction["infil"][site] = .006
    step = 1.e-5
    fd = (measured(step, mode, compact)-measured(-step, mode, compact))/(2*step)
    jv = op.jvp(direction)
    np.testing.assert_allclose(jv, fd, rtol=1.e-5, atol=2.e-11)
    w = np.array([.6, -.9, .2, .3])
    g = op.vjp(w, fields=direction)
    np.testing.assert_allclose(jv@w, sum(np.vdot(v, g[k]) for k, v in direction.items()), atol=1.e-13)
