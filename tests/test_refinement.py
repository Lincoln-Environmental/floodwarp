"""Cross-package DIS ordering, grading and conservative field transfer."""
import numpy as np
import pytest
from floodwarp import GridBuilder, RectilinearGrid
from floodwarp.refinement import spacing


def test_order_and_remap():
    g = RectilinearGrid(delr=[1., 2., 1.], delc=[.5, 1., 1.5], x_origin=3., y_origin=-1.)
    src = RectilinearGrid.uniform(nx=2, ny=3, dx=2., dy=1., x_origin=3., y_origin=-1.)
    field = np.arange(12.).reshape(2, 3, 2)
    from types import SimpleNamespace
    foreign = SimpleNamespace(delr=src.delr, delc=src.delc, x_edges=src.x_edges, y_edges=src.y_edges)
    depth = g.remap(field, source=foreign)
    totals = g.remap(field * src.cell_areas, source=src, extensive=True)
    np.testing.assert_allclose(depth * g.cell_areas, totals)
    np.testing.assert_allclose(totals.sum((1, 2)), (field * src.cell_areas).sum((1, 2)))
    np.testing.assert_array_equal(g.to_native(g.to_native(depth)), depth)
    np.testing.assert_array_equal(g.solver_kwargs["dy"], [1.5, 1., .5])
    assert g.native_cell(4., 1.5) == (1, 1)
    assert g.native_cell(3., -1.) == (0, 0)
    assert g.native_cell(7., 2.) == (2, 2)
    assert sum(b-a for _, _, a, b in g.intersect_line([(1., 0.), (8., 0.)])) == 4.


def test_grading():
    sh = pytest.importorskip("shapely", minversion="2")
    plan = GridBuilder(extent=(0., 0., 120., 80.), base_size=8.)
    plan.refine_points([(22., 33.)], cell_size=2., radius=3.)
    plan.refine_lines([[(19., 25.), (44., 12.)]], cell_size=4., buffer=1.)
    polygon = sh.box(50., 55., 60., 60.)
    plan.refine_polygons([polygon], cell_size=5.)
    grid = plan.build(max_cells=10000, max_growth_ratio=1.4)
    for widths in (grid.delr, grid.delc):
        assert np.max(np.abs(np.diff(np.log(widths)))) <= np.log(1.4) + 1.e-12
    np.testing.assert_allclose(grid.intersect_polygon(polygon)[2].sum(), polygon.area)
    with pytest.raises(ValueError):
        plan.build(max_cells=5)


def test_spacing():
    assert spacing([2., 2.], 2, "dx") == 2.
    for bad in [[1., 0.], [-1., 2.], [3.], [1., np.nan], [[1., 1.]]]:
        with pytest.raises(ValueError):
            spacing(bad, 2, "dx")
