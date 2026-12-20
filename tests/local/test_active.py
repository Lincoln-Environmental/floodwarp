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


def test_dry_bank_retries_before_commit(device):
    grid = RectilinearGrid.uniform(nx=80, ny=4, dx=1.0)

    def build():
        bank = np.tile(np.arange(80) >= 3, 4)
        s = create_local_solver(
            grid, device=device, bed_elevation=0.2 * bank, maximum_dt=0.05
        )
        s.set_water_depth(np.where(bank, 0.0, 0.1))
        s.set_source_rates(rain=np.where(bank, 0.0, 1.0))
        return s

    compact, dense = build(), build()
    # The initial 10% margin omits the high bank. Rain pushes water
    # over it on the third step. Failure after that step must undo both
    # the narrow part of the interval and the retry with both rings.
    with pytest.raises(ArithmeticError, match="step limit"):
        compact.run_device_loop(duration=0.25, max_steps=3, sparse=True)
    compare(compact, dense)
    result = compact.run_device_loop(duration=0.15, max_steps=3, sparse=True)
    assert result["packs"] == 2 and result["steps"] == 3
    assert compact.get_water_depth().reshape(4, 80)[:, 3].min() > 0.0
    dense.run_device_loop(duration=0.15)
    compare(compact, dense)
    assert (
        compact.get_conservative_state().tobytes()
        == dense.get_conservative_state().tobytes()
    )
    assert compact.cumulative_accounting()["rain"] == pytest.approx(1.8)


def test_return_to_guarded_work_after_front_stops(device):
    grid = RectilinearGrid.uniform(nx=80, ny=4, dx=1.0)
    x = np.tile(np.arange(80), 4)

    def build():
        # Rain spills across a low bank, then encounters a tall wall.
        s = create_local_solver(
            grid,
            device=device,
            bed_elevation=np.where(x < 3, 0.0, np.where(x == 3, 0.2, 10.0)),
            maximum_dt=0.01,
        )
        s.set_water_depth(np.where(x < 3, 0.1, 0.0))
        s.set_source_rates(rain=np.where(x < 3, 1.0, 0.0))
        return s

    compact, dense = build(), build()
    result = compact.run_device_loop(duration=1.6, sparse=True)
    dense.run_device_loop(duration=1.6)
    assert result["packs"] == 3
    assert compact._active.guarded and result["active_cells"] == 16
    compare(compact, dense)


@pytest.mark.parametrize("limiter", ["adaptive", "minmod", "mc"])
def test_compact_regular_stencil_and_cfl_retries(device, limiter):
    grid = RectilinearGrid.uniform(nx=80, ny=8, dx=1.0)
    x, y = np.tile(np.arange(80), 8), np.repeat(np.arange(8), 80)
    bed = np.where(x < 8, 0.01 * x, 5.0)
    depth = np.where(x < 8, 0.08 + 0.03 * np.sin(y), 0.0)

    def build():
        s = create_local_solver(
            grid, device=device, bed_elevation=bed, limiter=limiter, manning_n=0.032
        )
        s.set_water_depth(depth)
        # Put negative zero on the dry neighbour excluded from every step.
        hv = np.where(x < 8, depth * np.cos(y), np.where(x == 8, -0.0, 0.0))
        s.set_momentum(hu=np.where(x == 2, 1.2 * depth, 0.0), hv=hv)
        # A faster inlet than the initial cell signals forces the first
        # face check to reject its tentative step.
        s.set_boundary_inflow(side="west", discharge_m3_s=160.0)
        return s

    compact, dense = build(), build()
    dense._geometry.neighbours.fill_(-1)
    result = compact.run_device_loop(duration=0.25, sparse=True)
    dense.run_device_loop(duration=0.25)
    assert result["active_cells"] == 8 * 8
    assert result["packs"] == 1 and compact._active.regular
    assert result["steps"] >= 4
    compare(compact, dense)
    assert (
        compact.get_conservative_state().tobytes()
        == dense.get_conservative_state().tobytes()
    )
    budget, h = compact.cumulative_accounting(return_depth=True)
    assert budget["boundary_inflow"] == pytest.approx(40.0)
    assert abs(budget["residual"]) < 1e-10
    h[:] = -1.0
    compare(compact, dense)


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
