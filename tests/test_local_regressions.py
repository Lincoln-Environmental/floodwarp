"""Geometry, ledger and equation checks on the two fixed local meshes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from floodwarp import GridBuilder, LocalFV1Solver, RectilinearGrid

pytest.importorskip("shapely", minversion="2")


@pytest.fixture(params=["blocks", "quadtree"])
def method(request):
    return request.param


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA device required"))])
def device(request):
    return request.param


@pytest.fixture
def mesh(method):
    builder = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
    return builder.refine_points([(3.1, 3.4)], cell_size=.25).build(method=method, block_size=2)


def test_long_fractional_axis_has_common_extent():
    fine = RectilinearGrid.uniform(nx=100_000, ny=1, dx=.1, dy=1.)
    coarse = RectilinearGrid.uniform(nx=10_000, ny=1, dx=1.)
    np.testing.assert_array_equal(fine.extent, coarse.extent)
    totals = coarse.remap(np.ones((1, fine.nx)), source=fine, extensive=True)
    np.testing.assert_allclose(totals, 10., rtol=1.e-12)


def test_projected_remapping(method):
    x, y = 1575800., 5166715.
    source = RectilinearGrid.uniform(nx=5, ny=5, dx=.002, x_origin=x, y_origin=y)
    other = RectilinearGrid.uniform(nx=13, ny=13, dx=.01/13, x_origin=x, y_origin=y)
    builder = GridBuilder(extent=(x, y, x+.01, y+.01), base_size=.0021)
    local = builder.refine_points([(x+.005, y+.005)], cell_size=.00028).build(method=method)
    for a, b in ((source, other), (other, local), (local, source)):
        ones = np.ones_like(a.cell_areas)
        np.testing.assert_allclose(b.remap(ones, source=a), 1., rtol=1.e-13)
        assert b.remap(ones, source=a, extensive=True).sum() == pytest.approx(ones.sum(), rel=1.e-13)


def test_partial_exposure_and_inactive_gap(method):
    builder = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.)
    parent = builder.refine_points([(.25, .25)], cell_size=.5).build(method=method, block_size=1)
    active = (parent.centres != .75).any(axis=1)
    grid = parent.restrict(active)
    np.testing.assert_array_equal(parent.centres[grid.parent_ids], grid.centres)
    np.testing.assert_array_equal(grid.extent, parent.extent)
    edges = dict(zip(grid.boundary_cells("west"), grid.boundary_spans("west")))
    assert edges[grid.world_to_cell(1.5, .5)] == .5
    for side, axis, owners in (("west", 0, grid.right), ("east", 0, grid.left),
                                ("north", 1, grid.left), ("south", 1, grid.right)):
        subset = grid.axis == axis
        span = np.bincount(owners[subset], grid.span[subset], minlength=grid.n)
        span[grid.boundary_cells(side)] += grid.boundary_spans(side)
        np.testing.assert_array_equal(span, grid.widths[:, 1-axis])
    path = grid.intersect_line([(-1., .75), (3., .75)])
    assert [(a, b) for _, a, b in path] == [(1., 1.5), (2., 3.)]
    with pytest.raises(ValueError):
        grid.world_to_cell(.75, .75)
    restored = parent.remap(np.ones(grid.n), source=grid)
    np.testing.assert_array_equal(restored, active)
    with pytest.raises(ValueError):
        parent.restrict(np.zeros(parent.n))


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


def test_clock_and_thin_film_are_datum_independent(device):
    g = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.).build_local()
    flow = LocalFV1Solver(g, maximum_dt=.1, device=device)
    assert flow.run_device_loop(duration=1., max_steps=10)["steps"] == 10
    assert flow.time == 1.
    assert flow.run_device_loop(duration=100., max_steps=1000)["steps"] == 1000
    assert flow.time == 101.
    flux = []
    for z in (0., 500000.):
        solver = LocalFV1Solver(g, bed_elevation=z, dry_depth=0., device=device)
        solver.set_water_depth([1.e-11, 0.])
        flux.append(solver.step_with_receipt(fixed_dt=1.).face_volumes.numpy()[0])
    assert flux[0] > 0. and flux[0] == flux[1]
    flow = LocalFV1Solver(g, device=device)
    flow.set_source_rates(rain=1.e308)
    with pytest.raises(ArithmeticError):
        flow.step_with_receipt(fixed_dt=10.)
    assert flow.time == 0.
    np.testing.assert_array_equal(flow.get_water_depth(), 0.)


def test_disconnected_cells_cannot_leak(method, device):
    grid = GridBuilder(extent=(0., 0., 3., 1.), base_size=1.).build(method=method).restrict([1, 0, 1])
    flow = LocalFV1Solver(grid, device=device)
    flow.set_water_depth([.1, 0.])
    tracer = flow.create_solute_transport([1., 0.])
    water = flow.step_with_receipt(fixed_dt=.1)
    tracer.advance(water, dispersion=1.)
    np.testing.assert_array_equal(tracer.concentration(), [1., 0.])
    np.testing.assert_array_equal(flow.get_water_depth(), [.1, 0.])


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


def test_darcywarp_face_only_grid(mesh):
    # The original DarcyWarp mesh has no boundary lookup methods.
    names = ("areas", "centres", "widths", "n", "left", "right", "axis", "span", "level")
    grid = SimpleNamespace(**{name: getattr(mesh, name) for name in names})
    solver = LocalFV1Solver(grid, boundaries={"east": "free"})
    solver.set_water_depth(.4)
    receipt = solver.step_with_receipt(fixed_dt=.01)
    for side in ("west", "east", "south", "north"):
        cells, spans = solver.graph.boundary(side)
        np.testing.assert_array_equal(cells, mesh.boundary_cells(side))
        np.testing.assert_array_equal(spans, mesh.boundary_spans(side))
    np.testing.assert_allclose(receipt.defect(), 0., atol=1.e-13)
