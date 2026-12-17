"""Analytical and conservation tests for the local MUSCL transport path."""
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from floodwarp import GridBuilder, create_local_solver

pytest.importorskip("shapely", minversion="2")


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA device required"))])
def device(request):
    return request.param


def _pulse(x, width, distance):
    # Exact translated cell averages by quadrature, including the two ends.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    phase = (x[..., None]+.5*width[..., None]*nodes-distance-.1)/.45
    return .5*np.sin(np.pi*np.clip(phase, 0., 1.))**4 @ weights


@pytest.mark.parametrize("method,solver", [("blocks", "hancock"), ("quadtree", "fv2")])
def test_translated_pulse_converges_across_both_size_transitions(method, solver, device):
    errors = []
    for n in (80, 160):
        b = GridBuilder(extent=(0., 0., 1., .125), base_size=1./n)
        grid = b.refine_lines([[(.5, 0.), (.5, .125)]], cell_size=.5/n, buffer=.09).build(
            method=method, block_size=2)
        s = create_local_solver(grid, solver_method=solver, manning_n=0.,
                                boundaries={"west": .01, "east": "free"}, device=device)
        s.set_water_depth(.01)
        s.set_momentum(hu=.01, hv=0.)
        x, dx = grid.centres[:, 0], grid.widths[:, 0]
        initial = _pulse(x, dx, 0.)
        high = s.create_solute_transport(initial, advection="muscl")
        low = s.create_solute_transport(initial)
        # The hydraulic solution is stationary with speed 1 m/s.
        # Replay the same accepted transfers with consecutive clocks.
        water = s.step_with_receipt(fixed_dt=.1/n)
        np.testing.assert_allclose(water.water_start.numpy(), water.water_end.numpy(), atol=1.e-16)
        np.testing.assert_allclose(water.face_volumes.numpy(),
                                   .01*water.duration_s*grid.span*(grid.axis == 0), atol=1.e-16)
        for _ in range(2*n):
            r = replace(water, start_time_s=high.time_s)
            assert abs(high.advance(r)["mass_error"]) < 1.e-13
            if n == 160:
                low.advance(r)
        exact = _pulse(x, dx, .2)
        errors.append(np.abs(high.concentration()-exact) @ grid.areas/grid.areas.sum())
        assert high.concentration().min() >= 0. and high.concentration().max() <= 1.
    assert errors[1] < 6.e-4 and errors[0] > 3.4*errors[1]
    assert np.abs(low.concentration()-exact) @ grid.areas/grid.areas.sum() > 20.*errors[1]


def test_mixed_tank_withdrawal_is_second_order_and_transactional(device):
    grid = GridBuilder(extent=(0., 0., 1., 1.), base_size=1.).build_local()
    errors = []
    for n in (16, 32, 64):
        s = create_local_solver(grid, device=device)
        s.set_water_depth(1.)
        s.set_source_rates(rain=1., infil=1.)
        c = s.create_solute_transport(1., advection="muscl")
        exported = 0.
        for _ in range(n):
            report = c.advance(s.step_with_receipt(fixed_dt=1./n))
            exported += report["exported"]
            assert c.exported_mass()[0] == pytest.approx(report["exported"], abs=1.e-15)
        value = c.concentration()[0]
        assert abs(value+exported-1.) < 1.e-13
        errors.append(abs(value-np.exp(-1.)))
    assert min(np.array(errors[:-1])/errors[1:]) > 3.8
    before = c.exported_mass()
    r = s.step_with_receipt(fixed_dt=.01)
    with pytest.raises(ArithmeticError, match="receipt"):
        c.advance(replace(r, extraction=wp.zeros_like(r.extraction)))
    np.testing.assert_array_equal(c.exported_mass(), before)
    assert c.time_s == 1. and c.concentration()[0] == value
    c.advance(r)
    with pytest.raises(ValueError, match="advection"):
        s.create_solute_transport(advection="unsupported")


def test_gross_counterflow_and_high_courant_fallback(device):
    g = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.).build_local()
    s = create_local_solver(g, solver_method="fv2", device=device)
    s.set_water_depth(1.)
    c = s.create_solute_transport([1., 0.], advection="muscl")
    h = s.create_heat_transport([-1., 1.], advection="muscl")
    # Zero net flow. The high-order donor is the mean of the old state
    # and the implicit predictor. At large turnover only the latter is safe.
    for ratio in (.2, 1.5):
        old = c.concentration()
        water = s.step_with_receipt(fixed_dt=.01)
        back = wp.clone(water.counterflow_m3)
        back.fill_(ratio)
        r = replace(water, counterflow_m3=back)
        contrast = (old[0]-old[1])/(1.+2.*ratio)
        if ratio < .5:
            contrast -= ratio*(old[0]-old[1]-contrast)
        assert abs(c.advance(r)["mass_error"]) < 1.e-12
        assert abs(h.advance(r)["mass_error"]) < 1.e-12
        np.testing.assert_allclose(c.concentration(), [.5+.5*contrast, .5-.5*contrast], atol=1.e-12)
        np.testing.assert_allclose(h.temperature(), [-contrast, contrast], atol=1.e-12)


def test_sharp_front_sediment_dispersion_and_rewetting(device):
    b = GridBuilder(extent=(0., 0., 1., 1.), base_size=.05)
    parent = b.refine_points([(.425, .475)], cell_size=.0125, radius=.1).build_local()
    g = parent.restrict(parent.centres.sum(axis=1) > .25)
    s = create_local_solver(g, solver_method="fv2", manning_n=0., device=device)
    s.set_water_depth(.2)
    s.set_momentum(hu=.1, hv=-.05)
    initial = (g.centres[:, 0] < .4).astype(float)
    c = s.create_solute_transport(initial, advection="muscl")
    d = s.create_solute_transport(initial, advection="muscl")
    sediment = s.create_sediment_transport(initial, advection="muscl")
    for _ in range(12):
        r = s.step_with_receipt(remaining_time=.001)
        for report in (c.advance(r), d.advance(r, dispersion=.01), sediment.advance(r)):
            assert abs(report["mass_error"]) < 1.e-10
        for tracer in (c, d, sediment):
            assert tracer.concentration().min() >= 0.
            assert tracer.concentration().max() <= 1.+1.e-10
        np.testing.assert_allclose(c.concentration(), sediment.concentration(), atol=1.e-13)
    s.set_source_rates(infil=1.e4)
    r = s.step_with_receipt(remaining_time=.001)
    assert abs(c.advance(r)["mass_error"]) < 1.e-12
    np.testing.assert_array_equal(c.concentration(), 0.)
    s.set_source_rates(rain=.1)
    r = s.step_with_receipt(remaining_time=.001)
    assert abs(c.advance(r, inflow=2.)["mass_error"]) < 1.e-12
    np.testing.assert_allclose(c.concentration(), 2., atol=1.e-12)


def test_transverse_profile_at_split_faces(device):
    # The exact solution c=y is stationary in an eastward uniform flow.
    # The two halves of a coarse face must not receive the same value.
    b = GridBuilder(extent=(0., 0., 1., 1.), base_size=1./24.)
    g = b.refine_points([(.43, .5)], cell_size=1./48., radius=.16).build_local()
    s = create_local_solver(g, boundaries={"west": .01, "east": "free"}, manning_n=0., device=device)
    s.set_water_depth(.01)
    s.set_momentum(hu=.01, hv=0.)
    initial = g.centres[:, 1]
    c = s.create_solute_transport(initial, advection="muscl")
    low = s.create_solute_transport(initial)
    for _ in range(24):
        r = s.step_with_receipt(fixed_dt=.1/24.)
        assert abs(c.advance(r, inflow=initial)["mass_error"]) < 1.e-12
        low.advance(r, inflow=initial)
    error = np.abs(c.concentration()-initial) @ g.areas
    assert error < 3.e-5
    assert 10.*error < np.abs(low.concentration()-initial) @ g.areas


def test_dry_loading_stays_immobile_until_water_arrives(device):
    grid = GridBuilder(extent=(0., 0., 1., 1.), base_size=1.).build_local()
    s = create_local_solver(grid, device=device)
    c = s.create_solute_transport(advection="muscl")
    dry = s.step_with_receipt(fixed_dt=.05)
    assert c.advance(dry, mass_loading=.1)["inventory"] == pytest.approx(.1)
    assert c.concentration()[0] == 0.
    s.set_source_rates(rain=1.)
    wet = s.step_with_receipt(fixed_dt=.05)
    assert abs(c.advance(wet, inflow=1.)["mass_error"]) < 1.e-13
    assert c.concentration()[0] == pytest.approx(3.)
