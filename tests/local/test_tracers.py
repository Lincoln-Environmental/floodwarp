"""Advection, dispersion, source terms and conservative tracer budgets."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from floodwarp import GridBuilder, LocalFV1Solver, create_local_solver

pytest.importorskip("shapely", minversion="2")


def lake(g, device):
    s = LocalFV1Solver(g, device=device)
    s.set_water_depth(0.4)
    return s


def test_analytical_dispersion(device):
    method = "quadtree"
    errors = []
    for n in (8, 16, 32):
        b = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=1 / n)
        b.refine_points([(0.41, 0.44)], cell_size=0.5 / n, radius=0.15)
        g = b.build(method=method, block_size=2)
        mode = 0.5 * np.sinc(0.5 * g.widths[:, 0]) * np.cos(np.pi * g.centres[:, 0])
        s = lake(g, device)
        t = s.create_solute_transport(1.0 + mode)
        heat = s.create_heat_transport(-2.0 + mode, solid_capacity_m3=0.1 * g.areas)
        dt, diffusivity = 0.0005, 0.1
        r = s.step_with_receipt(fixed_dt=dt)
        for scalar in (t, heat):
            budget = scalar.advance(r, dispersion=diffusivity)
            assert not budget["limited_dispersion"]
            assert abs(budget["mass_error"]) < 1.0e-10
            with pytest.raises(ValueError, match="start time"):
                scalar.advance(r)
        numerical = t.concentration().ravel()
        np.testing.assert_allclose(heat.temperature().ravel(), numerical - 3.0, atol=1.0e-9, rtol=0.0)
        exact = 1.0 + mode * np.exp(-(np.pi**2) * diffusivity * dt)
        errors.append(abs(numerical - exact) @ g.areas)
    assert errors[2] < 0.5 * errors[1] < 0.25 * errors[0]
    assert errors[2] < 1.1e-6


def test_single_cell_drain_and_rewet():
    g = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=1.0).build_local()
    s = lake(g, "cpu")
    t = s.create_solute_transport(3.0)
    s.set_source_rates(infil=100.0)
    r = s.step_with_receipt(fixed_dt=0.01)
    assert r.face_volumes.size == 0 and s.get_water_depth()[0] == 0.0
    assert t.advance(r)["exported"] == pytest.approx(1.2)
    s.set_source_rates(rain=0.01)
    r = s.step_with_receipt(fixed_dt=0.01)
    with pytest.raises(ValueError):
        t.advance(r, maxiter=0)
    assert t.time_s == r.start_time_s
    assert abs(t.advance(r, inflow=2.0)["mass_error"]) < 1.0e-13
    np.testing.assert_allclose(t.concentration(), 2.0)


def test_dispersion_fallback_is_bounded_and_conservative(device):
    method = "blocks"
    b = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=0.05)
    b.refine_points([(0.425, 0.475)], cell_size=0.0125, radius=0.1)
    g = b.build(method=method, block_size=2)
    s = lake(g, device)
    initial = (g.centres[:, 0] < 0.4).astype(float)
    t = s.create_solute_transport(initial)
    r = s.step_with_receipt(fixed_dt=0.001)
    budget = t.advance(r, dispersion=0.01)
    assert budget["limited_dispersion"]
    assert t.concentration().min() >= 0.0
    assert t.concentration().max() <= 1.0 + 1.0e-12
    assert abs(budget["mass_error"]) < 1.0e-11
    np.testing.assert_allclose(budget["inventory"], initial @ r.water_start.numpy(), atol=1.0e-11)


def test_loads_heat_and_receipt_validation(mesh, device):
    g = mesh
    s = LocalFV1Solver(g, device=device)
    s.set_water_depth(0.4)
    x = g.centres[:, 0]
    solute = s.create_solute_transport(0.1 * x)
    heat = s.create_heat_transport(-5.0, solid_capacity_m3=0.1 * g.areas)
    source = s.create_solute_transport()
    water = s.step_with_receipt(fixed_dt=0.01)
    with pytest.raises(ValueError):
        replace(water, duration_s=0.0)
    with pytest.raises(ValueError):
        replace(water, injection=water.injection[:-1])
    bad = wp.clone(water.injection)
    for value in (-1.0, 0.1, np.nan):
        bad.fill_(float(value))
        with pytest.raises(ArithmeticError):
            source.advance(replace(water, injection=bad))
        assert source.time_s == 0.0
    solute.advance(water, dispersion=0.1, dispersion_boundaries={"west": 0.0, "east": 1.0})
    np.testing.assert_allclose(solute.concentration().ravel(), 0.1 * x, atol=1.0e-12, rtol=0.0)
    heat.advance(water, power_w=4.18e6 * g.areas, heat_flux={"east": 4180.0, "top": 418.0})
    # Integrated power divided by water-equivalent capacity per unit area.
    assert (heat.temperature().ravel() + 5.0) @ g.areas == pytest.approx(
        (60.0 + 0.001 * 6.0 * 0.4 + 0.0001 * 60.0) * 0.01 / 0.5
    )
    assert source.advance(water, mass_loading=g.areas * 0.01)["inventory"] == pytest.approx(0.6)


def test_sediment_settling_erosion_and_drying(mesh, device):
    flow = LocalFV1Solver(mesh, device=device)
    flow.set_water_depth(0.1)
    settling = flow.create_sediment_transport(1.0, settling_velocity=0.2)
    erosion = flow.create_sediment_transport(bed_inventory=0.1, erosion_coefficient=5.0)
    filtered = flow.create_sediment_transport(1.0)
    r = flow.step_with_receipt(fixed_dt=0.05)
    report = settling.advance(r)
    np.testing.assert_allclose(settling.concentration(), np.exp(-0.2 * 0.05 / 0.1), rtol=1.0e-13)
    assert report["deposition"] == pytest.approx(6.0 * (1.0 - np.exp(-0.1)))
    assert abs(report["mass_error"]) < 1.0e-12
    assert erosion.advance(r, bed_shear_pa=2.0)["erosion"] == pytest.approx(6.0)
    np.testing.assert_allclose(erosion.bed_inventory(), 0.0, atol=1.0e-15)
    filtered.advance(r)
    flow.set_source_rates(infil=4.0)
    r = flow.step_with_receipt(fixed_dt=0.05)
    with pytest.raises(ValueError):
        filtered.advance(r, infiltration_transmission=1.2)
    assert filtered.advance(r)["bed_mass"] == pytest.approx(6.0)
    assert erosion.advance(r, infiltration_transmission=1.0)["exported"] == pytest.approx(6.0)
    np.testing.assert_array_equal(filtered.concentration(), 0.0)


def test_upwind_mixing_despite_zero_net_flow(device):
    dispersion = 0.1
    grid = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0).build_local()
    f = create_local_solver(grid, solver_method="fv2", device=device)
    f.set_water_depth(0.2)
    c = f.create_solute_transport([1.0, 0.0], advection="upwind")
    r = f.step_with_receipt(fixed_dt=0.05)
    gross = wp.clone(r.counterflow_m3)
    gross.fill_(0.04)
    budget = c.advance(replace(r, counterflow_m3=gross), dispersion=dispersion)
    contrast = 0.2 / (0.2 + 2.0 * (0.04 + dispersion * 0.05 * 0.2))
    np.testing.assert_allclose(c.concentration(), [0.5 + 0.5 * contrast, 0.5 - 0.5 * contrast], atol=1.0e-12)
    assert abs(budget["mass_error"]) < 1.0e-12


def _pulse(x, width, distance):
    # Exact translated cell averages by quadrature, including the two ends.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    phase = (x[..., None] + 0.5 * width[..., None] * nodes - distance - 0.1) / 0.45
    return 0.5 * np.sin(np.pi * np.clip(phase, 0.0, 1.0)) ** 4 @ weights


@pytest.mark.parametrize("method,solver", [("blocks", "hancock"), ("quadtree", "fv2")])
def test_translated_pulse_across_both_size_transitions(method, solver, device, full_refinement):
    errors = []
    for n in (80, 160) if full_refinement else (80,):
        b = GridBuilder(extent=(0.0, 0.0, 1.0, 0.125), base_size=1.0 / n)
        grid = b.refine_lines([[(0.5, 0.0), (0.5, 0.125)]], cell_size=0.5 / n, buffer=0.09).build(
            method=method, block_size=2
        )
        s = create_local_solver(
            grid,
            solver_method=solver,
            manning_n=0.0,
            boundaries={"west": 0.01, "east": "free"},
            device=device,
        )
        s.set_water_depth(0.01)
        s.set_momentum(hu=0.01, hv=0.0)
        x, dx = grid.centres[:, 0], grid.widths[:, 0]
        assert dx.min() < dx.max()
        initial = _pulse(x, dx, 0.0)
        high = s.create_solute_transport(initial)
        assert high.advection == "muscl"
        low = s.create_solute_transport(initial, advection="upwind")
        # The hydraulic solution is stationary with speed 1 m/s.
        # Replay the same accepted transfers with consecutive clocks.
        water = s.step_with_receipt(fixed_dt=0.1 / n)
        np.testing.assert_allclose(water.water_start.numpy(), water.water_end.numpy(), atol=1.0e-16)
        np.testing.assert_allclose(
            water.face_volumes.numpy(), 0.01 * water.duration_s * grid.span * (grid.axis == 0), atol=1.0e-16
        )
        for _ in range(2 * n):
            r = replace(water, start_time_s=high.time_s)
            assert abs(high.advance(r)["mass_error"]) < 1.0e-13
            assert abs(low.advance(r)["mass_error"]) < 1.0e-12
        values = high.concentration()
        exact = np.broadcast_to(_pulse(x, dx, 0.2), values.shape)
        volume = water.water_end.numpy()
        # Normalizing the weighted MAE by the mean gives absolute mass
        # discrepancies as a fraction of the exact total tracer mass.
        mean = exact.ravel() @ volume / volume.sum()
        mae = np.abs(values - exact).ravel() @ volume / volume.sum()
        upwind = np.abs(low.concentration() - exact).ravel() @ volume / volume.sum()
        peak_loss = 1.0 - values.max() / exact.max()
        print(
            f"{method} {device} n={n}  relative L1 {mae / mean:.3%}  "
            f"upwind {upwind / mean:.3%}  peak loss {peak_loss:.3%}"
        )
        assert values.min() >= 0.0 and values.max() <= 1.0
        assert mae / mean < 0.011
        assert abs(peak_loss) < (0.015 if n == 160 else 0.025)
        assert upwind > (20.0 if n == 160 else 12.0) * mae
        errors.append(mae)
    if full_refinement:
        assert errors[1] < 6.0e-4 and errors[0] > 3.4 * errors[1]


def test_mixed_tank_withdrawal_is_second_order_and_transactional(device):
    grid = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=1.0).build_local()
    errors = []
    for n in (16, 32, 64):
        s = create_local_solver(grid, device=device)
        s.set_water_depth(1.0)
        s.set_source_rates(rain=1.0, infil=1.0)
        c = s.create_solute_transport(1.0)
        exported = 0.0
        for _ in range(n):
            report = c.advance(s.step_with_receipt(fixed_dt=1.0 / n))
            exported += report["exported"]
            assert c.exported_mass()[0] == pytest.approx(report["exported"], abs=1.0e-15)
        value = c.concentration()[0]
        assert abs(value + exported - 1.0) < 1.0e-13
        errors.append(abs(value - np.exp(-1.0)))
    assert min(np.array(errors[:-1]) / errors[1:]) > 3.8
    before = c.exported_mass()
    r = s.step_with_receipt(fixed_dt=0.01)
    with pytest.raises(ArithmeticError, match="receipt"):
        c.advance(replace(r, extraction=wp.zeros_like(r.extraction)))
    np.testing.assert_array_equal(c.exported_mass(), before)
    assert c.time_s == 1.0 and c.concentration()[0] == value
    c.advance(r)
    with pytest.raises(ValueError, match="advection"):
        s.create_solute_transport(advection="unsupported")


def test_gross_counterflow_and_high_courant_fallback(device):
    g = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0).build_local()
    s = create_local_solver(g, solver_method="fv2", device=device)
    s.set_water_depth(1.0)
    c = s.create_solute_transport([1.0, 0.0])
    h = s.create_heat_transport([-1.0, 1.0])
    assert h.advection == "muscl"
    # Zero net flow. The high-order donor is the mean of the old state
    # and the implicit predictor. At large turnover only the latter is safe.
    for ratio in (0.2, 1.5):
        old = c.concentration()
        water = s.step_with_receipt(fixed_dt=0.01)
        back = wp.clone(water.counterflow_m3)
        back.fill_(ratio)
        r = replace(water, counterflow_m3=back)
        contrast = (old[0] - old[1]) / (1.0 + 2.0 * ratio)
        if ratio < 0.5:
            contrast -= ratio * (old[0] - old[1] - contrast)
        assert abs(c.advance(r)["mass_error"]) < 1.0e-12
        assert abs(h.advance(r)["mass_error"]) < 1.0e-12
        np.testing.assert_allclose(
            c.concentration(), [0.5 + 0.5 * contrast, 0.5 - 0.5 * contrast], atol=1.0e-12
        )
        np.testing.assert_allclose(h.temperature(), [-contrast, contrast], atol=1.0e-12)


def test_sharp_front_sediment_dispersion_and_rewetting(device):
    b = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=0.05)
    parent = b.refine_points([(0.425, 0.475)], cell_size=0.0125, radius=0.1).build_local()
    g = parent.restrict(parent.centres.sum(axis=1) > 0.25)
    s = create_local_solver(g, solver_method="fv2", manning_n=0.0, device=device)
    s.set_water_depth(0.2)
    s.set_momentum(hu=0.1, hv=-0.05)
    initial = (g.centres[:, 0] < 0.4).astype(float)
    c = s.create_solute_transport(initial)
    d = s.create_solute_transport(initial)
    sediment = s.create_sediment_transport(initial)
    for _ in range(12):
        r = s.step_with_receipt(remaining_time=0.001)
        for report in (c.advance(r), d.advance(r, dispersion=0.01), sediment.advance(r)):
            assert abs(report["mass_error"]) < 1.0e-10
        for tracer in (c, d, sediment):
            assert tracer.concentration().min() >= 0.0
            assert tracer.concentration().max() <= 1.0 + 1.0e-10
        np.testing.assert_allclose(c.concentration(), sediment.concentration(), atol=1.0e-13)
    s.set_source_rates(infil=1.0e4)
    r = s.step_with_receipt(remaining_time=0.001)
    assert abs(c.advance(r)["mass_error"]) < 1.0e-12
    np.testing.assert_array_equal(c.concentration(), 0.0)
    s.set_source_rates(rain=0.1)
    r = s.step_with_receipt(remaining_time=0.001)
    assert abs(c.advance(r, inflow=2.0)["mass_error"]) < 1.0e-12
    np.testing.assert_allclose(c.concentration(), 2.0, atol=1.0e-12)


def test_transverse_profile_at_split_faces(device):
    # The exact solution c=y is stationary in an eastward uniform flow.
    # The two halves of a coarse face must not receive the same value.
    b = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=1.0 / 24.0)
    g = b.refine_points([(0.43, 0.5)], cell_size=1.0 / 48.0, radius=0.16).build_local()
    s = create_local_solver(g, boundaries={"west": 0.01, "east": "free"}, manning_n=0.0, device=device)
    s.set_water_depth(0.01)
    s.set_momentum(hu=0.01, hv=0.0)
    initial = g.centres[:, 1]
    c = s.create_solute_transport(initial)
    low = s.create_solute_transport(initial, advection="upwind")
    for _ in range(24):
        r = s.step_with_receipt(fixed_dt=0.1 / 24.0)
        assert abs(c.advance(r, inflow=initial)["mass_error"]) < 1.0e-12
        low.advance(r, inflow=initial)
    error = np.abs(c.concentration() - initial) @ g.areas
    assert error < 3.0e-5
    assert 10.0 * error < np.abs(low.concentration() - initial) @ g.areas


def test_dry_loading_stays_immobile_until_water_arrives(device):
    grid = GridBuilder(extent=(0.0, 0.0, 1.0, 1.0), base_size=1.0).build_local()
    s = create_local_solver(grid, device=device)
    c = s.create_solute_transport()
    dry = s.step_with_receipt(fixed_dt=0.05)
    assert c.advance(dry, mass_loading=0.1)["inventory"] == pytest.approx(0.1)
    assert c.concentration()[0] == 0.0
    s.set_source_rates(rain=1.0)
    wet = s.step_with_receipt(fixed_dt=0.05)
    assert abs(c.advance(wet, inflow=1.0)["mass_error"]) < 1.0e-13
    assert c.concentration()[0] == pytest.approx(3.0)


def test_cpu_counterflow_uses_packed_correction():
    grid = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0).build_local()
    flow = create_local_solver(grid, solver_method="fv2", device="cpu")
    flow.set_water_depth(1.0)
    tracer = flow.create_solute_transport([1.0, 0.0], advection="upwind")
    reference = flow.create_solute_transport([1.0, 0.0], advection="upwind",
                                             linear_preconditioner="diagonal")
    water = flow.step_with_receipt(fixed_dt=0.01)
    back = wp.clone(water.face_volumes)
    back.fill_(1.0)
    receipt = replace(water, counterflow_m3=back)
    for model in (tracer, reference):
        report = model.advance(receipt, rtol=1.e-12)
        assert abs(report["mass_error"]) < 1.e-10
    assert tracer._cpu_mixture._packed is not None
    assert reference._cpu_mixture._packed is None
    np.testing.assert_allclose(tracer.concentration(), reference.concentration(), atol=1.e-10, rtol=0.)


def test_iteration_limits_and_replay(device):
    grid = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0).build_local()
    flow = create_local_solver(grid, solver_method="fv2", device=device)
    flow.set_water_depth(1.0)
    water = flow.step_with_receipt(fixed_dt=0.01)
    tracer = flow.create_solute_transport([1.0, 0.0], linear_preconditioner="diagonal")
    reference = flow.create_solute_transport([1.0, 0.0], linear_preconditioner="diagonal")
    # Exercise the same conditional graph via Warp's CPU capture when CUDA
    # is unavailable. Always compare to the host-controlled iteration loop.
    if device == "cpu":
        tracer._device_loop = True
    else:
        assert tracer._device_loop == wp.is_conditional_graph_supported()
    reference._device_loop = False
    back = wp.clone(water.face_volumes)
    back.fill_(0.05)
    for cap, rtol in ((4, 1.0e-8), (3, 1.0e-10), (4, 1.0e-12)):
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
        np.testing.assert_allclose(tracer.concentration(), reference.concentration(), rtol=1.0e-13)
