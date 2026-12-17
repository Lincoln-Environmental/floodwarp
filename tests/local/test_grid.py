"""Grid geometry, masks, conservative transfers and DarcyWarp interoperability."""

from types import SimpleNamespace

import numpy as np
import pytest
from floodwarp import GridBuilder, LocalFV1Solver, LocalGrid, RectilinearGrid, as_local_grid

sh = pytest.importorskip("shapely", minversion="2")


@pytest.mark.parametrize("method", ["blocks", "quadtree"])
def test_geometry_and_transfer(builder, method):
    g = builder.build(method=method, block_size=2)
    assert isinstance(g, LocalGrid)
    assert g.n == (72 if method == "quadtree" else 168)
    assert g.areas.sum() == 60.0
    assert np.abs(g.level[g.left] - g.level[g.right]).max() == 1
    assert g.disv()["ncpl"] == g.n
    assert any(row[3] > 4 for row in g.disv()["cell2d"])
    # Both sides of every leaf must be covered once in each direction.
    for axis, sides in enumerate((("east", "west"), ("north", "south"))):
        keep = g.axis == axis
        span = g.widths[:, 1 - axis]
        for ids, side in zip((g.left, g.right), sides):
            total = np.bincount(ids[keep], g.span[keep], minlength=g.n)
            ids = g.boundary_cells(side)
            total[ids] += span[ids]
            np.testing.assert_allclose(total, span)
    coarse = RectilinearGrid.uniform(nx=10, ny=6, dx=1.0)
    values = np.arange(120.0).reshape(2, 6, 10)
    cells = as_local_grid(coarse)
    flat = cells.remap(values, source=coarse)
    np.testing.assert_allclose(flat, values.reshape(2, -1))
    np.testing.assert_allclose(coarse.remap(flat, source=cells), values)
    np.testing.assert_array_equal(cells.world_to_cell(*cells.centres.T), np.arange(cells.n))
    np.testing.assert_allclose(np.array(cells.cell_to_world(np.arange(cells.n))).T, cells.centres)
    assert np.all(cells.centres[cells.right, cells.axis] > cells.centres[cells.left, cells.axis])
    local = g.remap(flat, source=cells)
    mass = g.remap(values, source=coarse, extensive=True)
    np.testing.assert_allclose(local * g.areas, mass)
    np.testing.assert_allclose(coarse.remap(mass, source=g, extensive=True), values)
    other = builder.build(method="blocks" if method == "quadtree" else "quadtree", block_size=2)
    np.testing.assert_allclose(other.remap(mass, source=g, extensive=True).sum(1), values.sum((1, 2)))
    np.testing.assert_allclose(other.remap(local, source=g), other.remap(values, source=coarse))
    point = (3.1, 3.4)
    i = g.world_to_cell(*point)
    assert g.well_entries([(*point, 1, -4.0)] * 2) == [((1, i), -4.0)] * 2
    line = g.line_entries(
        [(-2.0, 3.0), (12.0, 3.0)], layer=0, conductance_per_length=2.0, levels=lambda distance: (distance,)
    )
    assert sum(q for _, q, _ in line) == pytest.approx(20.0)
    assert sum(q * h for _, q, h in line) == pytest.approx(140.0)
    assert g.intersect_polygon(sh.box(2.0, 2.0, 5.0, 4.0))[1].sum() == pytest.approx(6.0)


def test_overlapping_features_and_cap():
    method = "quadtree"
    b = GridBuilder(extent=(100.0, 200.0, 109.8, 206.1), base_size=1.0)
    b.refine_polygons([sh.box(102.0, 202.0, 103.0, 203.0)], cell_size=0.45)
    b.refine_lines([[(101.0, 201.0), (108.0, 205.0)]], cell_size=0.25)
    b.refine_points([(102.0, 202.0)], cell_size=0.125)
    g = b.build_local(method=method, block_size=2)
    assert np.allclose(g.extent, b.extent)
    assert g.widths[g.world_to_cell(102.0, 202.0)].max() <= 0.125
    assert np.abs(g.level[g.left] - g.level[g.right]).max() == 1
    with pytest.raises(ValueError, match="max_cells"):
        b.build(method=method, block_size=2, max_cells=g.n - 1)


def test_long_fractional_axis_has_common_extent():
    fine = RectilinearGrid.uniform(nx=100_000, ny=1, dx=0.1, dy=1.0)
    coarse = RectilinearGrid.uniform(nx=10_000, ny=1, dx=1.0)
    np.testing.assert_array_equal(fine.extent, coarse.extent)
    totals = coarse.remap(np.ones((1, fine.nx)), source=fine, extensive=True)
    np.testing.assert_allclose(totals, 10.0, rtol=1.0e-12)


def test_projected_remapping():
    method = "quadtree"
    x, y = 1575800.0, 5166715.0
    source = RectilinearGrid.uniform(nx=5, ny=5, dx=0.002, x_origin=x, y_origin=y)
    other = RectilinearGrid.uniform(nx=13, ny=13, dx=0.01 / 13, x_origin=x, y_origin=y)
    builder = GridBuilder(extent=(x, y, x + 0.01, y + 0.01), base_size=0.0021)
    local = builder.refine_points([(x + 0.005, y + 0.005)], cell_size=0.00028).build(method=method)
    for a, b in ((source, other), (other, local), (local, source)):
        ones = np.ones_like(a.cell_areas)
        np.testing.assert_allclose(b.remap(ones, source=a), 1.0, rtol=1.0e-13)
        assert b.remap(ones, source=a, extensive=True).sum() == pytest.approx(ones.sum(), rel=1.0e-13)


def test_partial_exposure_and_inactive_gap():
    method = "blocks"
    builder = GridBuilder(extent=(0.0, 0.0, 2.0, 1.0), base_size=1.0)
    parent = builder.refine_points([(0.25, 0.25)], cell_size=0.5).build(method=method, block_size=1)
    active = (parent.centres != 0.75).any(axis=1)
    grid = parent.restrict(active)
    np.testing.assert_array_equal(parent.centres[grid.parent_ids], grid.centres)
    np.testing.assert_array_equal(grid.extent, parent.extent)
    edges = dict(zip(grid.boundary_cells("west"), grid.boundary_spans("west")))
    assert edges[grid.world_to_cell(1.5, 0.5)] == 0.5
    for side, axis, owners in (
        ("west", 0, grid.right),
        ("east", 0, grid.left),
        ("north", 1, grid.left),
        ("south", 1, grid.right),
    ):
        subset = grid.axis == axis
        span = np.bincount(owners[subset], grid.span[subset], minlength=grid.n)
        span[grid.boundary_cells(side)] += grid.boundary_spans(side)
        np.testing.assert_array_equal(span, grid.widths[:, 1 - axis])
    path = grid.intersect_line([(-1.0, 0.75), (3.0, 0.75)])
    assert [(a, b) for _, a, b in path] == [(1.0, 1.5), (2.0, 3.0)]
    with pytest.raises(ValueError):
        grid.world_to_cell(0.75, 0.75)
    restored = parent.remap(np.ones(grid.n), source=grid)
    np.testing.assert_array_equal(restored, active)
    with pytest.raises(ValueError):
        parent.restrict(np.zeros(parent.n))


def test_darcywarp_face_only_grid(mesh):
    # The original DarcyWarp mesh has no boundary lookup methods.
    names = ("areas", "centres", "widths", "n", "left", "right", "axis", "span", "level")
    grid = SimpleNamespace(**{name: getattr(mesh, name) for name in names})
    solver = LocalFV1Solver(grid, boundaries={"east": "free"})
    solver.set_water_depth(0.4)
    receipt = solver.step_with_receipt(fixed_dt=0.01)
    for side in ("west", "east", "south", "north"):
        cells, spans = solver.graph.boundary(side)
        np.testing.assert_array_equal(cells, mesh.boundary_cells(side))
        np.testing.assert_array_equal(spans, mesh.boundary_spans(side))
    np.testing.assert_allclose(receipt.defect(), 0.0, atol=1.0e-13)
