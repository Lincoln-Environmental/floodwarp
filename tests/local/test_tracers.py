"""Advection, dispersion, source terms and conservative tracer budgets."""
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from floodwarp import GridBuilder, LocalFV1Solver, create_local_solver

pytest.importorskip("shapely", minversion="2")


def lake(g, device):
    s = LocalFV1Solver(g, device=device)
    s.set_water_depth(.4)
    return s


def test_analytical_dispersion(method, device):
    errors = []
    for n in (8, 16, 32):
        b = GridBuilder(extent=(0., 0., 1., 1.), base_size=1/n)
        b.refine_points([(.41, .44)], cell_size=.5/n, radius=.15)
        g = b.build(method=method, block_size=2)
        mode = .5*np.sinc(.5*g.widths[:, 0])*np.cos(np.pi*g.centres[:, 0])
        s = lake(g, device)
        t = s.create_solute_transport(1.+mode)
        heat = s.create_heat_transport(-2.+mode, solid_capacity_m3=.1*g.areas)
        dt, diffusivity = .0005, .1
        r = s.step_with_receipt(fixed_dt=dt)
        for scalar in (t, heat):
            budget = scalar.advance(r, dispersion=diffusivity)
            assert not budget["limited_dispersion"]
            assert abs(budget["mass_error"]) < 1.e-10
            with pytest.raises(ValueError, match="start time"):
                scalar.advance(r)
        numerical = t.concentration().ravel()
        np.testing.assert_allclose(heat.temperature().ravel(), numerical-3., atol=1.e-9, rtol=0.)
        exact = 1.+mode*np.exp(-np.pi**2*diffusivity*dt)
        errors.append(abs(numerical-exact) @ g.areas)
    assert errors[2] < .5*errors[1] < .25*errors[0]
    assert errors[2] < 1.1e-6


def test_single_cell_drain_and_rewet():
    g = GridBuilder(extent=(0., 0., 1., 1.), base_size=1.).build_local()
    s = lake(g, "cpu")
    t = s.create_solute_transport(3.)
    s.set_source_rates(infil=100.)
    r = s.step_with_receipt(fixed_dt=.01)
    assert r.face_volumes.size == 0 and s.get_water_depth()[0] == 0.
    assert t.advance(r)["exported"] == pytest.approx(1.2)
    s.set_source_rates(rain=.01)
    r = s.step_with_receipt(fixed_dt=.01)
    with pytest.raises(ValueError):
        t.advance(r, maxiter=0)
    assert t.time_s == r.start_time_s
    assert abs(t.advance(r, inflow=2.)["mass_error"]) < 1.e-13
    np.testing.assert_allclose(t.concentration(), 2.)


def test_dispersion_fallback_is_bounded_and_conservative(method, device):
    b = GridBuilder(extent=(0., 0., 1., 1.), base_size=.05)
    b.refine_points([(.425, .475)], cell_size=.0125, radius=.1)
    g = b.build(method=method, block_size=2)
    s = lake(g, device)
    initial = (g.centres[:, 0] < .4).astype(float)
    t = s.create_solute_transport(initial)
    r = s.step_with_receipt(fixed_dt=.001)
    budget = t.advance(r, dispersion=.01)
    assert budget["limited_dispersion"]
    assert t.concentration().min() >= 0.
    assert t.concentration().max() <= 1.+1.e-12
    assert abs(budget["mass_error"]) < 1.e-11
    np.testing.assert_allclose(budget["inventory"], initial @ r.water_start.numpy(), atol=1.e-11)


def test_loads_heat_and_receipt_validation(mesh, device):
    g = mesh
    s = LocalFV1Solver(g, device=device)
    s.set_water_depth(.4)
    x = g.centres[:, 0]
    solute = s.create_solute_transport(.1*x)
    heat = s.create_heat_transport(-5., solid_capacity_m3=.1*g.areas)
    source = s.create_solute_transport()
    water = s.step_with_receipt(fixed_dt=.01)
    with pytest.raises(ValueError):
        replace(water, duration_s=0.)
    with pytest.raises(ValueError):
        replace(water, injection=water.injection[:-1])
    bad = wp.clone(water.injection)
    for value in (-1., .1, np.nan):
        bad.fill_(float(value))
        with pytest.raises(ArithmeticError):
            source.advance(replace(water, injection=bad))
        assert source.time_s == 0.
    solute.advance(water, dispersion=.1, dispersion_boundaries={"west": 0., "east": 1.})
    np.testing.assert_allclose(solute.concentration().ravel(), .1*x, atol=1.e-12, rtol=0.)
    heat.advance(water, power_w=4.18e6*g.areas, heat_flux={"east": 4180., "top": 418.})
    # Integrated power divided by water-equivalent capacity per unit area.
    assert (heat.temperature().ravel()+5.) @ g.areas == pytest.approx((60.+.001*6.*.4+.0001*60.)*.01/.5)
    assert source.advance(water, mass_loading=g.areas*.01)["inventory"] == pytest.approx(.6)


def test_sediment_settling_erosion_and_drying(mesh, device):
    flow = LocalFV1Solver(mesh, device=device)
    flow.set_water_depth(.1)
    settling = flow.create_sediment_transport(1., settling_velocity=.2)
    erosion = flow.create_sediment_transport(bed_inventory=.1, erosion_coefficient=5.)
    filtered = flow.create_sediment_transport(1.)
    r = flow.step_with_receipt(fixed_dt=.05)
    report = settling.advance(r)
    np.testing.assert_allclose(settling.concentration(), np.exp(-.2*.05/.1), rtol=1.e-13)
    assert report["deposition"] == pytest.approx(6.*(1.-np.exp(-.1)))
    assert abs(report["mass_error"]) < 1.e-12
    assert erosion.advance(r, bed_shear_pa=2.)["erosion"] == pytest.approx(6.)
    np.testing.assert_allclose(erosion.bed_inventory(), 0., atol=1.e-15)
    filtered.advance(r)
    flow.set_source_rates(infil=4.)
    r = flow.step_with_receipt(fixed_dt=.05)
    with pytest.raises(ValueError):
        filtered.advance(r, infiltration_transmission=1.2)
    assert filtered.advance(r)["bed_mass"] == pytest.approx(6.)
    assert erosion.advance(r, infiltration_transmission=1.)["exported"] == pytest.approx(6.)
    np.testing.assert_array_equal(filtered.concentration(), 0.)


@pytest.mark.parametrize("dispersion", [0., .1])
def test_upwind_mixing_despite_zero_net_flow(device, dispersion):
    grid = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.).build_local()
    f = create_local_solver(grid, solver_method="fv2", device=device)
    f.set_water_depth(.2)
    c = f.create_solute_transport([1., 0.], advection="upwind")
    r = f.step_with_receipt(fixed_dt=.05)
    gross = wp.clone(r.counterflow_m3)
    gross.fill_(.04)
    budget = c.advance(replace(r, counterflow_m3=gross), dispersion=dispersion)
    contrast = .2/(.2+2.*(.04+dispersion*.05*.2))
    np.testing.assert_allclose(c.concentration(), [.5+.5*contrast, .5-.5*contrast], atol=1.e-12)
    assert abs(budget["mass_error"]) < 1.e-12


def _pulse(x, width, distance):
    # Exact translated cell averages by quadrature, including the two ends.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    phase = (x[..., None]+.5*width[..., None]*nodes-distance-.1)/.45
    return .5*np.sin(np.pi*np.clip(phase, 0., 1.))**4 @ weights


@pytest.mark.parametrize("method,solver", [("blocks", "hancock"), ("quadtree", "fv2")])
def test_translated_pulse_across_both_size_transitions(method, solver, device, full_refinement):
    errors = []
    for n in (80, 160) if full_refinement else (80,):
        b = GridBuilder(extent=(0., 0., 1., .125), base_size=1./n)
        grid = b.refine_lines([[(.5, 0.), (.5, .125)]], cell_size=.5/n, buffer=.09).build(
            method=method, block_size=2)
        s = create_local_solver(grid, solver_method=solver, manning_n=0.,
                                boundaries={"west": .01, "east": "free"}, device=device)
        s.set_water_depth(.01)
        s.set_momentum(hu=.01, hv=0.)
        x, dx = grid.centres[:, 0], grid.widths[:, 0]
        assert dx.min() < dx.max()
        initial = _pulse(x, dx, 0.)
        high = s.create_solute_transport(initial)
        assert high.advection == "muscl"
        low = s.create_solute_transport(initial, advection="upwind")
        # The hydraulic solution is stationary with speed 1 m/s.
        # Replay the same accepted transfers with consecutive clocks.
        water = s.step_with_receipt(fixed_dt=.1/n)
        np.testing.assert_allclose(water.water_start.numpy(), water.water_end.numpy(), atol=1.e-16)
        np.testing.assert_allclose(water.face_volumes.numpy(),
                                   .01*water.duration_s*grid.span*(grid.axis == 0), atol=1.e-16)
        for _ in range(2*n):
            r = replace(water, start_time_s=high.time_s)
            assert abs(high.advance(r)["mass_error"]) < 1.e-13
            assert abs(low.advance(r)["mass_error"]) < 1.e-12
        values = high.concentration()
        exact = np.broadcast_to(_pulse(x, dx, .2), values.shape)
        volume = water.water_end.numpy()
        # Normalizing the weighted MAE by the mean gives absolute mass
        # discrepancies as a fraction of the exact total tracer mass.
        mean = exact.ravel() @ volume / volume.sum()
        mae = np.abs(values-exact).ravel() @ volume / volume.sum()
        upwind = np.abs(low.concentration()-exact).ravel() @ volume / volume.sum()
        peak_loss = 1.-values.max()/exact.max()
        print(f"{method} {device} n={n}  relative L1 {mae/mean:.3%}  "
              f"upwind {upwind/mean:.3%}  peak loss {peak_loss:.3%}")
        assert values.min() >= 0. and values.max() <= 1.
        assert mae/mean < .011
        assert abs(peak_loss) < (.015 if n == 160 else .025)
        assert upwind > (20. if n == 160 else 12.)*mae
        errors.append(mae)
    if full_refinement:
        assert errors[1] < 6.e-4 and errors[0] > 3.4*errors[1]


def test_mixed_tank_withdrawal_is_second_order_and_transactional(device):
    grid = GridBuilder(extent=(0., 0., 1., 1.), base_size=1.).build_local()
    errors = []
    for n in (16, 32, 64):
        s = create_local_solver(grid, device=device)
        s.set_water_depth(1.)
        s.set_source_rates(rain=1., infil=1.)
        c = s.create_solute_transport(1.)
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
    c = s.create_solute_transport([1., 0.])
    h = s.create_heat_transport([-1., 1.])
    assert h.advection == "muscl"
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
    c = s.create_solute_transport(initial)
    d = s.create_solute_transport(initial)
    sediment = s.create_sediment_transport(initial)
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
    c = s.create_solute_transport(initial)
    low = s.create_solute_transport(initial, advection="upwind")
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
    c = s.create_solute_transport()
    dry = s.step_with_receipt(fixed_dt=.05)
    assert c.advance(dry, mass_loading=.1)["inventory"] == pytest.approx(.1)
    assert c.concentration()[0] == 0.
    s.set_source_rates(rain=1.)
    wet = s.step_with_receipt(fixed_dt=.05)
    assert abs(c.advance(wet, inflow=1.)["mass_error"]) < 1.e-13
    assert c.concentration()[0] == pytest.approx(3.)


def test_iteration_limits_and_replay(device):
    grid = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.).build_local()
    flow = create_local_solver(grid, solver_method="fv2", device=device)
    flow.set_water_depth(1.)
    water = flow.step_with_receipt(fixed_dt=.01)
    tracer = flow.create_solute_transport([1., 0.])
    reference = flow.create_solute_transport([1., 0.])
    # Exercise the same conditional graph via Warp's CPU capture when CUDA
    # is unavailable. Always compare to the host-controlled iteration loop.
    if device == "cpu":
        tracer._device_loop = True
    else:
        assert tracer._device_loop == wp.is_conditional_graph_supported()
    reference._device_loop = False
    back = wp.clone(water.face_volumes)
    back.fill_(.05)
    for cap, rtol in ((4, 1.e-8), (3, 1.e-10), (4, 1.e-12)):
        receipt = replace(water, start_time_s=tracer.time_s, counterflow_m3=back)
        before, exported = tracer.concentration(), tracer.exported_mass()
        with pytest.raises(ArithmeticError, match="upwind"):
            tracer.advance(receipt, maxiter=cap)
        assert tracer.time_s == receipt.start_time_s
        np.testing.assert_array_equal(tracer.concentration(), before)
        np.testing.assert_array_equal(tracer.exported_mass(), exported)
        result = tracer.advance(receipt, rtol=rtol)
        expected = reference.advance(receipt, rtol=rtol)
        assert result["iterations"] == expected["iterations"]
        np.testing.assert_allclose(tracer.concentration(), reference.concentration(), rtol=1.e-13)
