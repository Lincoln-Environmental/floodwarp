"""Conservative remapping, cell grading and catchment storage."""

import numpy as np
import pytest
from floodwarp import GridBuilder, RectilinearGrid
from floodwarp.terrain_advisor.diagnostics import analyse_array


def test_order_and_remap():
    g = RectilinearGrid(delr=[1.0, 2.0, 1.0], delc=[0.5, 1.0, 1.5], x_origin=3.0, y_origin=-1.0)
    src = RectilinearGrid.uniform(nx=2, ny=3, dx=2.0, dy=1.0, x_origin=3.0, y_origin=-1.0)
    field = np.arange(12.0).reshape(2, 3, 2)
    from types import SimpleNamespace

    foreign = SimpleNamespace(delr=src.delr, delc=src.delc, x_edges=src.x_edges, y_edges=src.y_edges)
    depth = g.remap(field, source=foreign)
    totals = g.remap(field * src.cell_areas, source=src, extensive=True)
    np.testing.assert_allclose(depth * g.cell_areas, totals)
    np.testing.assert_allclose(totals.sum((1, 2)), (field * src.cell_areas).sum((1, 2)))
    np.testing.assert_array_equal(g.to_native(g.to_native(depth)), depth)
    np.testing.assert_array_equal(g.solver_kwargs["dy"], [1.5, 1.0, 0.5])
    assert g.native_cell(4.0, 1.5) == (1, 1)
    assert g.native_cell(3.0, -1.0) == (0, 0)
    assert g.native_cell(7.0, 2.0) == (2, 2)
    assert sum(b - a for _, _, a, b in g.intersect_line([(1.0, 0.0), (8.0, 0.0)])) == 4.0


def test_grading():
    sh = pytest.importorskip("shapely", minversion="2")
    plan = GridBuilder(extent=(0.0, 0.0, 120.0, 80.0), base_size=8.0)
    plan.refine_points([(22.0, 33.0)], cell_size=2.0, radius=3.0)
    plan.refine_lines([[(19.0, 25.0), (44.0, 12.0)]], cell_size=4.0, buffer=1.0)
    polygon = sh.box(50.0, 55.0, 60.0, 60.0)
    plan.refine_polygons([polygon], cell_size=5.0)
    grid = plan.build(max_cells=10000, max_growth_ratio=1.4)
    for widths in (grid.delr, grid.delc):
        assert np.max(np.abs(np.diff(np.log(widths)))) <= np.log(1.4) + 1.0e-12
    np.testing.assert_allclose(grid.intersect_polygon(polygon)[2].sum(), polygon.area)
    with pytest.raises(ValueError):
        plan.build(max_cells=5)


def test_closed_pit_volume_and_planar_grid_identity():
    z = np.ones((9, 11))
    z[3:6, 4:7] = 0.0
    same, maps, _ = analyse_array(elevation=z, native_resolution=1, resolution=1, channel_area_m2=4)
    assert same["native"]["depression_storage_m3"] == 9.0
    assert same["comparison"]["elevation_rmse_m"] == 0
    assert same["comparison"]["changed_outlet_fraction"] == 0
    assert maps["fill_depth"][4, 5] == 1
    plane = np.broadcast_to(np.arange(11.0) * 0.01, (9, 11)).copy()
    coarse, _, _ = analyse_array(elevation=plane, native_resolution=1, resolution=2.5)
    assert coarse["model"]["area_m2"] == plane.size
    np.testing.assert_allclose(coarse["native"]["mean_slope"], 0.01)
    assert coarse["native"]["depression_storage_m3"] == 0
