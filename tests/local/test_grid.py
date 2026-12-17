"""Grid geometry, masks, conservative transfers and DarcyWarp interoperability."""
from types import SimpleNamespace

import numpy as np
import pytest

from floodwarp import GridBuilder, LocalFV1Solver, LocalGrid, RectilinearGrid

sh = pytest.importorskip("shapely", minversion="2")


def test_geometry_and_transfer(builder, method, mesh):
    g = mesh
    assert isinstance(g, LocalGrid)
    assert g.n == (72 if method == "quadtree" else 168)
    assert g.areas.sum() == 60.
    assert np.abs(g.level[g.left]-g.level[g.right]).max() == 1
    assert g.disv()["ncpl"] == g.n
    assert any(row[3] > 4 for row in g.disv()["cell2d"])
    # Both sides of every leaf must be covered once in each direction.
    for axis, sides in enumerate((("east", "west"), ("north", "south"))):
        keep = g.axis == axis
        span = g.widths[:, 1-axis]
        for ids, side in zip((g.left, g.right), sides):
            total = np.bincount(ids[keep], g.span[keep], minlength=g.n)
            ids = g.boundary_cells(side)
            total[ids] += span[ids]
            np.testing.assert_allclose(total, span)
    coarse = RectilinearGrid.uniform(nx=10, ny=6, dx=1.)
    values = np.arange(120.).reshape(2, 6, 10)
    local = g.remap(values, source=coarse)
    mass = g.remap(values, source=coarse, extensive=True)
    np.testing.assert_allclose(local*g.areas, mass)
    np.testing.assert_allclose(coarse.remap(mass, source=g, extensive=True), values)
    other = builder.build(method="blocks" if method == "quadtree" else "quadtree", block_size=2)
    np.testing.assert_allclose(other.remap(mass, source=g, extensive=True).sum(1), values.sum((1, 2)))
    np.testing.assert_allclose(other.remap(local, source=g), other.remap(values, source=coarse))
    point = (3.1, 3.4)
    i = g.world_to_cell(*point)
    assert g.well_entries([(*point, 1, -4.)]*2) == [((1, i), -4.)]*2
    line = g.line_entries([(-2., 3.), (12., 3.)], layer=0, conductance_per_length=2.,
                          levels=lambda distance: (distance,))
    assert sum(q for _, q, _ in line) == pytest.approx(20.)
    assert sum(q*h for _, q, h in line) == pytest.approx(140.)
    assert g.intersect_polygon(sh.box(2., 2., 5., 4.))[1].sum() == pytest.approx(6.)


def test_overlapping_features_and_cap(method):
    b = GridBuilder(extent=(100., 200., 109.8, 206.1), base_size=1.)
    b.refine_polygons([sh.box(102., 202., 103., 203.)], cell_size=.45)
    b.refine_lines([[(101., 201.), (108., 205.)]], cell_size=.25)
    b.refine_points([(102., 202.)], cell_size=.125)
    g = b.build_local(method=method, block_size=2)
    assert np.allclose(g.extent, b.extent)
    assert g.widths[g.world_to_cell(102., 202.)].max() <= .125
    assert np.abs(g.level[g.left]-g.level[g.right]).max() == 1
    with pytest.raises(ValueError, match="max_cells"):
        b.build(method=method, block_size=2, max_cells=g.n-1)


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
