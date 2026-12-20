"""Shallow water waves, wetting, boundaries and rollback."""

import numpy as np
import pytest
import warp as wp

from floodwarp import (
    GridBuilder,
    LocalFV1Solver,
    LocalHancockSolver,
    RectilinearGrid,
    create_local_solver,
    create_overland_solver,
)

pytest.importorskip("shapely", minversion="2")


def test_ritter_convergence(device):
    method = "blocks"
    errors = []
    for n in (40, 80, 160):
        b = GridBuilder(extent=(-10.0, 0.0, 10.0, 2.0), base_size=20 / n)
        b.refine_lines([[(0.0, 0.0), (0.0, 2.0)]], cell_size=10 / n, buffer=0.7)
        g = b.build(method=method, block_size=2)
        x = g.centres[:, 0]
        s = LocalFV1Solver(g, manning_n=0.0, device=device)
        s.set_water_depth(x < 0.0)
        result = s.run_device_loop(duration=1.0)
        assert result["cuda_graph"] == wp.get_device(device).is_cuda
        h = s.get_water_depth()
        exact = np.clip((2.0 - x / np.sqrt(9.81)) / 3.0, 0.0, 1.0) ** 2
        assert h.min() >= 0.0
        assert abs(s.cumulative_accounting()["residual"]) < 1.0e-11
        errors.append(abs(h - exact) @ g.areas / g.areas.sum())
        if n == 40:
            tracer = s.create_solute_transport(abs(x) < 1.0)
            for _ in range(4):
                r = s.step_with_receipt(remaining_time=0.05)
                budget = tracer.advance(r)
                assert abs(budget["mass_error"]) < 1.0e-11
                assert tracer.concentration().min() >= 0.0
                assert tracer.concentration().max() <= 1.0 + 1.0e-11
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.006


def test_lake_at_rest_and_motion(mesh, device):
    g = mesh
    x, y = g.centres.T
    bed = 0.05 * np.sin(x) * np.cos(y)
    s = LocalFV1Solver(g, bed_elevation=bed, device=device)
    s.set_water_depth(0.2 - bed)
    s.run_device_loop(duration=0.4)
    np.testing.assert_allclose(s.get_water_depth() + bed, 0.2, atol=1.0e-14, rtol=0.0)
    assert np.max(abs(s.get_conservative_state()[:, 1:])) < 1.0e-14
    s.set_source_rates(rain=0.03 * (x < 3.3), infil=0.001)
    a = s.create_solute_transport(2.0)
    b = s.create_solute_transport(1.0 + x)
    for _ in range(5):
        r = s.step_with_receipt(remaining_time=0.04)
        assert abs(r.defect()).max() < 1.0e-14
        assert abs(a.advance(r, inflow=2.0)["mass_error"]) < 1.0e-10
        assert abs(b.advance(r, dispersion=0.02)["mass_error"]) < 1.0e-9
    assert np.max(abs(r.face_volumes.numpy())) > 1.0e-6
    assert np.max(abs(a.concentration() - 2.0)) < 1.0e-11
    assert np.max(abs(b.concentration() - 1.0 - x)) > 1.0e-4
    assert abs(s.cumulative_accounting()["residual"]) < 1.0e-11


def test_boundaries_and_rollback(mesh):
    g = mesh
    s = LocalFV1Solver(g, boundaries={"west": 0.6, "east": "free"})
    s.set_water_depth(0.3)
    s.set_momentum(hu=0.02, hv=0.0)
    start = s.get_conservative_state()
    before = s.cumulative_accounting()
    for call in (
        lambda: s.step_with_receipt(fixed_dt=1.0),
        lambda: s.run_device_loop(duration=1.0, max_steps=2),
    ):
        with pytest.raises(ArithmeticError):
            call()
        assert s.steps == s.time == 0
        assert s.cumulative_accounting() == before
        np.testing.assert_array_equal(s.get_conservative_state(), start)
    t = s.create_solute_transport(0.7)
    receipt = s.step_with_receipt()
    assert abs(receipt.defect()).max() < 1.0e-14
    assert abs(t.advance(receipt, inflow=0.7)["mass_error"]) < 1.0e-11
    np.testing.assert_allclose(t.concentration(), 0.7)
    budget = s.cumulative_accounting()
    assert budget["boundary_inflow"] > 0 and budget["boundary_outflow"] > 0
    assert abs(budget["residual"]) < 1.0e-11


def test_clock_and_thin_film_are_datum_independent(device):
    g = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0).build_local()
    flow = LocalFV1Solver(g, maximum_dt=0.1, device=device)
    assert flow.run_device_loop(duration=1.0, max_steps=10)["steps"] == 10
    assert flow.time == 1.0
    assert flow.run_device_loop(duration=100.0, max_steps=1000)["steps"] == 1000
    assert flow.time == 101.0
    flux = []
    for z in (0.0, 500000.0):
        solver = LocalFV1Solver(g, bed_elevation=z, dry_depth=0.0, device=device)
        solver.set_water_depth([1.0e-11, 0.0])
        flux.append(solver.step_with_receipt(fixed_dt=1.0).face_volumes.numpy()[0])
    assert flux[0] > 0.0 and flux[0] == flux[1]
    flow = LocalFV1Solver(g, device=device)
    flow.set_source_rates(rain=1.0e308)
    with pytest.raises(ArithmeticError):
        flow.step_with_receipt(fixed_dt=10.0)
    assert flow.time == 0.0
    np.testing.assert_array_equal(flow.get_water_depth(), 0.0)


def test_disconnected_cells_cannot_leak(device):
    method = "quadtree"
    grid = GridBuilder(extent=(0.0, 0.0, 3.0, 1.0), base_size=1.0).build(method=method).restrict([1, 0, 1])
    flow = LocalFV1Solver(grid, device=device)
    flow.set_water_depth([0.1, 0.0])
    tracer = flow.create_solute_transport([1.0, 0.0])
    water = flow.step_with_receipt(fixed_dt=0.1)
    tracer.advance(water, dispersion=1.0)
    np.testing.assert_array_equal(tracer.concentration(), [1.0, 0.0])
    np.testing.assert_array_equal(flow.get_water_depth(), [0.1, 0.0])


@pytest.fixture
def wave_mesh():
    builder = GridBuilder(extent=(0.0, 0.0, 10.0, 6.0), base_size=1.0)
    return builder.refine_points([(4.1, 3.4)], cell_size=0.25).build(method="quadtree", block_size=2)


def _simple_wave(grid, t):
    # A right-going characteristic has u=2(c-c0), speed 3c-2c0 and
    # constant c along its path. Invert before shock formation and
    # integrate the exact depth and discharge over each leaf.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    x = grid.centres[:, 0, None] + 0.5 * grid.widths[:, 0, None] * nodes
    c0 = np.sqrt(9.81)
    x0 = x - c0 * t
    for _ in range(16):
        c = c0 + 0.12 * np.sin(np.pi * np.clip((x0 - 0.15) / 0.45, 0.0, 1.0)) ** 4
        x0 = x - (3.0 * c - 2.0 * c0) * t
    h = c * c / 9.81
    return 0.5 * h @ weights, (h * (c - c0)) @ weights


@pytest.mark.parametrize("method,solver", [("blocks", "hancock"), ("quadtree", "fv2")])
def test_simple_wave_convergence(method, solver, device, full_refinement):
    errors = []
    for n in (40, 80, 160) if full_refinement else (40, 80):
        builder = GridBuilder(extent=(0.0, 0.0, 1.0, 0.125), base_size=1.0 / n)
        builder.refine_lines([[(0.5, 0.0), (0.5, 0.125)]], cell_size=0.5 / n, buffer=0.095)
        g = builder.build(method=method, block_size=2)
        assert (g.level[g.left] != g.level[g.right]).any()
        flow = create_overland_solver(**g.solver_kwargs, solver_method=solver, device=device, manning_n=0.0)
        h, hu = _simple_wave(g, 0.0)
        flow.set_water_depth(h)
        flow.set_momentum(hu=hu, hv=0.0)
        flow.run_device_loop(duration=0.05)
        expected, _ = _simple_wave(g, 0.05)
        errors.append(abs(flow.get_water_depth() - expected) @ g.areas / g.areas.sum())
        assert abs(flow.cumulative_accounting()["residual"]) < 1.0e-12
    assert errors[0] / errors[1] > 3.0
    assert errors[1] < 1.3e-4
    if full_refinement:
        assert errors[1] / errors[2] > 3.5
        assert errors[2] < 4.0e-5


@pytest.mark.parametrize("solver", ["hancock", "fv2", "fv1_muscl_euler"])
def test_shoreline_and_timestep_rollback(wave_mesh, solver, device):
    x, y = wave_mesh.centres.T
    grid = wave_mesh.restrict((x - 0.3 * y > 0.9) & (np.sin(x + 2 * y) > 0.0))
    bed = (50000.0 + 0.05 * x + 0.02 * y + 0.1 * np.sin(x + y))[grid.parent_ids]
    h = np.maximum(50000.3 - bed, 0.0)
    assert h.min() == 0.0 < h.max()
    flow = create_local_solver(grid, solver_method=solver, bed_elevation=bed, device=device)
    flow.set_water_depth(h)
    with pytest.raises(ArithmeticError, match="CFL"):
        flow.step_with_receipt(fixed_dt=10.0)
    np.testing.assert_array_equal(flow.get_water_depth(), h)
    assert flow.time == flow.steps == 0
    flow.run_device_loop(duration=1.0)
    np.testing.assert_allclose(flow.get_water_depth(), h, atol=2.0e-14, rtol=0.0)
    np.testing.assert_allclose(flow.get_conservative_state()[:, 1:], 0.0, atol=2.0e-14)


def test_tangential_correction_preserves_affine_fields(wave_mesh, device):
    assert isinstance(create_overland_solver(grid=wave_mesh, device=device), LocalHancockSolver)
    f = create_local_solver(wave_mesh, solver_method="fv1_muscl_euler", manning_n=0.0, device=device)
    x, y = wave_mesh.centres.T
    h = 1.0 + 0.02 * x + 0.015 * y
    f.set_water_depth(h)
    f.set_momentum(hu=h * (0.3 + 0.1 * x), hv=0.0)
    f.step_with_receipt(fixed_dt=0.005)
    keep = f._geometry.complete.numpy() == 3
    for axis, data, expected in (
        (0, f._geometry.sx, [0.02, 0.0, 0.1, 0.0]),
        (1, f._geometry.sy, [0.015, 0.0, 0.0, 0.0]),
    ):
        slopes = data.numpy()[keep] / wave_mesh.widths[keep, axis, None]
        np.testing.assert_allclose(slopes - expected, 0.0, atol=3.0e-14)


def test_adaptive_wetting_and_open_receipts(wave_mesh, device):
    x, y = wave_mesh.centres.T
    flow = create_local_solver(
        wave_mesh,
        solver_method="fv2",
        bed_elevation=0.08 * x + 0.06 * y,
        boundaries={"west": 0.5, "east": "free"},
        device=device,
    )
    flow.set_source_rates(rain=2.0e-5, infil=3.0e-6)
    tracer = flow.create_solute_transport()
    sediment = flow.create_sediment_transport(settling_velocity=0.002)
    exported = 0.0
    for _ in range(6):
        r = flow.step_with_receipt(remaining_time=1.0)
        assert 1.0e-4 < r.duration_s < 1.0
        np.testing.assert_allclose(r.defect(), 0.0, atol=2.0e-14)
        budget = tracer.advance(r, inflow=2.0)
        exported += budget["exported"]
        assert abs(sediment.advance(r, inflow=0.2)["mass_error"]) < 1.0e-11
    volumes = flow.cumulative_accounting()
    assert volumes["boundary_inflow"] > 0.0
    assert abs(volumes["residual"]) < 1.0e-12
    assert (
        abs(budget["inventory"] + exported - 2.0 * (volumes["rain"] + volumes["boundary_inflow"])) < 1.0e-10
    )


def test_rk2_stage_reversal(wave_mesh, device):
    flow = create_local_solver(wave_mesh, solver_method="fv2", device=device)
    x, y = wave_mesh.centres.T
    flow.set_water_depth(0.3 + 0.05 * np.sin(4.0 * x) * np.cos(3.0 * y))
    solute = flow.create_solute_transport(2.0)
    for _ in range(15):
        r = flow.step_with_receipt(remaining_time=0.03)
        np.testing.assert_allclose(r.defect(), 0.0, atol=1.0e-14)
        solute.advance(r, dispersion=0.02, inflow=2.0)
        if r.counterflow_m3.numpy().max() > 0.0:
            break
    assert r.counterflow_m3.numpy().max() > 0.0
    np.testing.assert_allclose(solute.concentration(), 2.0, rtol=1.0e-11)


def test_flat_uniform_limit_matches_structured_scheme(device):
    solver = 'fv1_muscl_euler'
    plan = RectilinearGrid.uniform(nx=16, ny=12, dx=1.0)
    options = {
        "explicit_minimum_dt": 0.0,
        "explicit_maximum_dt": 0.01,
        "solver_method": solver,
        "manning_n": 0.0,
        "bed_elevation": 0.0,
        "limiter": "mc",
        "device": device,
    }
    native = create_overland_solver(
        nx=16, ny=12, dx=1.0, dy=1.0, active_mask=np.ones((12, 16), bool), **options
    )
    local = create_local_solver(
        plan, solver_method=solver, device=device, manning_n=0.0, maximum_dt=0.01, limiter="mc"
    )
    grid = local.grid
    x, y = grid.centres.T
    h = 0.3 + 0.1 * np.exp(-((x - 7.0) ** 2 + (y - 5.0) ** 2) / 10.0)
    native.set_water_depth(depth=plan.to_native(h.reshape(12, 16)))
    local.set_water_depth(h)
    native.run_device_loop(duration=0.1)
    local.run_device_loop(duration=0.1)
    np.testing.assert_allclose(
        local.get_conservative_state(),
        native.get_conservative_state()[::-1].reshape(-1, 3),
        atol=5.0e-14,
        rtol=0.0,
    )


def test_local_pressure_wave_convergence(device, full_refinement):
    """A right-going characteristic crossing a hanging-face transition."""
    errors = []
    for n in (40, 80, 160) if full_refinement else (40, 80):
        builder = GridBuilder(extent=(0., 0., 1., .125), base_size=1./n)
        builder.refine_lines([[(.5, 0.), (.5, .125)]], cell_size=.5/n, buffer=.095)
        grid = builder.build(method="quadtree")
        h, hu = _simple_wave(grid, 0.)
        model = create_overland_solver(grid=grid, implicit_gravity=True,
                                       pressure_preconditioner="packed",
                                       device=device, manning_n=0.)
        model.set_water_depth(h)
        model.set_momentum(hu=hu, hv=0.)
        stats = model.run_device_loop(duration=.05)
        expected, _ = _simple_wave(grid, .05)
        errors.append(abs(model.get_water_depth()-expected) @ grid.areas / grid.areas.sum())
        assert stats["pressure_solves"] > 0
        assert abs(model.cumulative_accounting()["residual"]) < 1.e-12
    assert errors[0] / errors[1] > 2.8
    assert errors[1] < 1.5e-4
    if full_refinement:
        assert errors[1] / errors[2] > 2.8
