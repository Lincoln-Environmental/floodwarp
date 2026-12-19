"""Compaction must leave wetting, rollback and subsequent receipts unchanged."""

import numpy as np
import pytest

from floodwarp import GridBuilder, RectilinearGrid, create_local_solver


def compare(sparse, dense):
    assert (sparse.time, sparse.steps) == (dense.time, dense.steps)
    np.testing.assert_array_equal(
        sparse.get_conservative_state(), dense.get_conservative_state()
    )
    np.testing.assert_array_equal(
        sparse.cells.totals.numpy(), dense.cells.totals.numpy()
    )
    assert sparse.cumulative_accounting() == dense.cumulative_accounting()


@pytest.mark.parametrize("entry", ["stage", "river", "rain", "dam"])
def test_new_water_reaches_the_outer_ring(device, entry):
    grid = RectilinearGrid(delr=[1.0] * 120, delc=[1.0] * 6)
    boundaries = {"west": 0.45} if entry == "stage" else {"east": "free"}

    def build():
        s = create_local_solver(
            grid, device=device, boundaries=boundaries, maximum_dt=0.08
        )
        x, y = s.grid.centres.T
        s.set_water_depth(np.where(x < 3.0, 0.6 if entry == "dam" else 0.0, 0.0))
        if entry == "river":
            s.set_boundary_inflow(
                side="west", discharge_m3_s=[0.0, 0.0, 0.3, 0.3, 0.0, 0.0]
            )
        if entry == "rain":
            s.set_source_rates(rain=np.where((x < 2.0) & (y < 2.0), 0.1, 0.0))
        return s

    sparse, dense = build(), build()
    with pytest.raises(ArithmeticError):
        sparse.run_device_loop(duration=4.0, max_steps=12, sparse=True)
    compare(sparse, dense)
    result = sparse.run_device_loop(duration=3.0, sparse=True)
    dense.run_device_loop(duration=3.0)
    assert result["packs"] > 1 and result["active_cells"] < dense.grid.n // 2
    assert result["active_faces"] < dense.graph.m
    compare(sparse, dense)
    # Recover dense receipts after a compact run. A nonzero rain at every
    # cell must select dense work even before the flood reaches the far end.
    for s in (sparse, dense):
        receipt = s.step_with_receipt(fixed_dt=0.001)
        np.testing.assert_allclose(receipt.defect(), 0, atol=1e-13)
        s.set_source_rates(rain=1e-6)
    compare(sparse, dense)
    result = sparse.run_device_loop(duration=0.5, sparse=True)
    dense.run_device_loop(duration=0.5)
    assert result["active_cells"] == dense.grid.n
    compare(sparse, dense)


def test_compaction_across_hanging_faces_and_dry_back(device):
    pytest.importorskip("shapely", minversion="2")
    g = GridBuilder(extent=(0.0, 0.0, 72.0, 16.0), base_size=1.0)
    g.refine_points([(5.0, 8.0)], cell_size=0.25, radius=2.0)
    grid = g.build(method="quadtree")
    sorted_grid = grid.with_cell_ordered_faces()

    def adjacency(plan, role):
        index = np.argsort(getattr(plan, role), kind="stable")
        return np.column_stack((plan.left, plan.right, plan.axis, plan.span))[index]

    for name in ("left", "right"):
        np.testing.assert_array_equal(
            adjacency(grid, name), adjacency(sorted_grid, name)
        )
    assert not sorted_grid.left.flags.writeable
    sparse = create_local_solver(sorted_grid, device=device)
    dense = create_local_solver(grid, device=device)
    # Force the general MUSCL reconstruction on the reference grid.
    dense._geometry.neighbours.fill_(-1)
    x, y = grid.centres.T
    for model in (sparse, dense):
        model.set_water_depth(np.where((x < 5.0) & (abs(y - 8.0) < 1.0), 0.4, 0.0))
    for duration, infil in [(1.0, 0.0), (1.0, 2.0), (0.15, 0.0)]:
        for model in (sparse, dense):
            model.set_source_rates(infil=infil)
            if duration == 0.15:
                model.set_boundary_inflow(side="east", discharge_m3_s=0.5)
        sparse.run_device_loop(duration=duration, sparse=True)
        dense.run_device_loop(duration=duration)
        compare(sparse, dense)
