"""Leaf pressure solve, hanging interfaces and conservative local time steps."""

import numpy as np
import pytest
import warp as wp
from scipy import sparse

from floodwarp import GridBuilder, create_overland_solver
from floodwarp._leaf_pressure import LeafPressure, _refresh

pytest.importorskip("shapely", minversion="2")


@pytest.fixture
def mixed_grid():
    builder = GridBuilder(extent=(0.0, 0.0, 24.0, 12.0), base_size=2.0)
    builder.refine_lines([[(8.0, 0.0), (8.0, 12.0)]], cell_size=0.5, buffer=2.0)
    return builder.build(method="quadtree").with_cell_ordered_faces()


def test_packed_leaf_operator_and_refresh(mixed_grid, device):
    """Check P.T A P and the actual pressure solve independently of Warp."""
    g = mixed_grid
    mask = g.centres[:, 0] < 18.0
    pressure = LeafPressure(g, mask, device)
    assert len(pressure.mg.levels) == 3
    rng = np.random.default_rng(31)
    row = pressure.mg.row.numpy()
    faces = pressure.mg.faces.numpy()
    a, b = row[g.left[faces]], row[g.right[faces]]
    assert np.any(g.areas[g.left[faces]] != g.areas[g.right[faces]])
    for scale in (10.0, 0.2):
        weights = rng.uniform(0.0, scale, size=faces.size)
        weights[::17] = 0.0
        rhs = rng.normal(size=pressure.count)
        matrix = sparse.coo_matrix(
            (-weights, (a, b)), shape=(rhs.size, rhs.size)
        ).tocsr()
        matrix += matrix.T
        matrix += sparse.diags(g.areas[mask] - np.asarray(matrix.sum(axis=1)).ravel())
        pressure.level.weight.assign(weights)
        pressure.launch(_refresh, pressure.level)
        pressure.delta.zero_()
        pressure.b.assign(rhs)
        pressure.r.assign(rhs)
        pressure.solve()
        error = matrix @ pressure.delta.numpy() - rhs
        assert np.linalg.norm(error) < 1.01e-9 * np.linalg.norm(rhs)
        for j, transfer in enumerate(pressure.mg.transfers):
            coarse = pressure.mg.levels[j + 1]
            parent = transfer.parent.numpy()
            prolong = sparse.csr_matrix(
                (np.ones(parent.size), (np.arange(parent.size), parent))
            )
            matrix = prolong.T @ matrix @ prolong
            np.testing.assert_allclose(
                1.0 / coarse.inverse.numpy(), matrix.diagonal(), rtol=2.0e-13
            )
            start = coarse.offsets.numpy()
            rows = np.repeat(np.arange(coarse.area.size), np.diff(start))
            values = matrix.tocsr()[rows, coarse.column.numpy().copy()]
            np.testing.assert_allclose(
                np.asarray(values).ravel(),
                -coarse.weight.numpy()[coarse.edge.numpy()],
                atol=1.0e-13,
            )


@pytest.mark.parametrize("preconditioner", ["packed", "diagonal"])
def test_moving_water_on_split_faces(mixed_grid, device, preconditioner):
    g = mixed_grid
    x, y = g.centres.T
    s = create_overland_solver(
        grid=g,
        implicit_gravity=True,
        device=device,
        pressure_preconditioner=preconditioner,
    )
    s.set_water_depth(1.0 + 0.01 * np.sin(x / 2.0) * np.cos(y))
    receipt = s.step_with_receipt(remaining_time=1.0)
    pressure = s._pressure
    split = g.areas[g.left] != g.areas[g.right]
    # A pressure link across an actual 2:1 transition, not just an
    # implicit uniform patch embedded inside an explicit quadtree.
    assert np.any(pressure.level.weight.numpy()[split] > 0.0)
    assert np.max(abs(receipt.face_volumes.numpy()[split])) > 1.0e-6
    assert np.max(abs(receipt.defect())) < 2.0e-14
    stats = s.run_device_loop(duration=1.0)
    assert stats["pressure_iterations"] > 0
    assert stats["pressure_max_residual_ratio"] <= 1.01
    assert stats["cuda_graph"] is wp.get_device(device).is_cuda
    assert 0.97 < s.get_water_depth().min() <= s.get_water_depth().max() < 1.03
    assert abs(s.cumulative_accounting()["residual"]) < 1.0e-11


@pytest.mark.parametrize("subcycle", [False, True])
def test_still_water(mixed_grid, device, subcycle):
    g = mixed_grid
    x, y = g.centres.T
    bed = 1.0e4 + 0.03 * x + 0.08 * np.cos(y)
    h = np.maximum(0.0, 1.0e4 + 0.62 - bed)
    fast = g.widths[:, 0] <= 1.0 if subcycle else None
    s = create_overland_solver(
        grid=g,
        device=device,
        bed_elevation=bed,
        implicit_gravity=True,
        subcycle_mask=fast,
    )
    s.set_water_depth(h)
    s.run_device_loop(duration=2.0)
    np.testing.assert_allclose(s.get_water_depth(), h, rtol=0.0, atol=2.0e-14)
    np.testing.assert_allclose(s.get_conservative_state()[:, 1:], 0.0, atol=2.0e-14)


@pytest.mark.parametrize("implicit", [False, True])
def test_subcycled_budget_and_rollback(mixed_grid, device, implicit):
    g = mixed_grid
    fast = g.widths[:, 0] <= 1.0
    s = create_overland_solver(
        grid=g, device=device, subcycle_mask=fast, implicit_gravity=implicit
    )
    s.set_water_depth(0.3 + 0.005 * np.sin(g.centres[:, 0]))
    s.set_momentum(hu=0.01, hv=0.0)
    s.set_boundary_inflow(side="west", discharge_m3_s=0.2)
    s.set_boundary_normal_depth(side="east", friction_slope=0.0004)
    s.set_source_rates(rain=2.0e-5, infil=1.0e-5)
    start = s.get_conservative_state()
    with pytest.raises(ArithmeticError, match="CFL"):
        s.run_device_loop(duration=2.0, max_steps=1)
    assert s.time == s.steps == 0
    np.testing.assert_array_equal(s.get_conservative_state(), start)
    assert not s.cells.totals.numpy().any()
    stats = s.run_device_loop(duration=2.0)
    assert stats["substeps"] >= stats["steps"] > 1
    assert stats["subcycle_cells"] == fast.sum()
    budget = s.cumulative_accounting()
    assert budget["boundary_inflow"] == pytest.approx(0.4)
    assert budget["boundary_outflow"] > 0.0
    assert budget["rain"] == pytest.approx(4.0e-5 * g.areas.sum())
    assert budget["infiltration"] == pytest.approx(2.0e-5 * g.areas.sum())
    assert abs(budget["residual"]) < 1.0e-11
    # One receipt always covers a single common hydraulic step.
    assert np.max(abs(s.step_with_receipt(remaining_time=0.1).defect())) < 1.0e-13


@pytest.mark.parametrize("predictor", ["cell", "face"])
def test_dry_front_reaches_large_cells(mixed_grid, device, predictor):
    g = mixed_grid
    fast = g.centres[:, 0] < 12.0
    s = create_overland_solver(
        grid=g, device=device, implicit_gravity=True, subcycle_mask=fast, manning_n=0.0,
        subcycle_predictor=predictor, explicit_maximum_dt=8.0,
    )
    s.set_water_depth((g.centres[:, 0] < 10.0) * 1.0)
    stats = s.run_device_loop(duration=3.0)
    h = s.get_water_depth()
    assert stats["steps"] > 1
    assert stats["subcycle_predictor"] == predictor
    if predictor == "face":
        assert 0 < stats["rejected_substeps"] < stats["substeps"] // 2
    else:
        assert stats["rejected_substeps"] > stats["substeps"] // 2
    assert h.min() >= 0.0 and h[~fast].max() > 0.1 and h.max() < 1.1
    assert abs(s.cumulative_accounting()["residual"]) < 1.0e-11


def test_masks(mixed_grid):
    g = mixed_grid
    fast = g.widths[:, 0] < 2.0
    for kwargs in [
        {"implicit_gravity": 1},
        {"pressure_mask": fast},
        {"implicit_gravity": True, "pressure_mask": np.zeros(g.n, bool)},
        {"implicit_gravity": True, "pressure_mask": ~fast, "subcycle_mask": fast},
        {"subcycle_mask": fast.astype(float)},
        {"subcycle_predictor": "face"},
        {"subcycle_mask": fast, "subcycle_predictor": "bad"},
        {"pressure_preconditioner": "packed"},
        {"implicit_gravity": True, "pressure_preconditioner": "invalid"},
    ]:
        with pytest.raises(ValueError):
            create_overland_solver(grid=g, **kwargs)


def test_replay_nested_pressure_and_substep_graph(mixed_grid):
    """Exercise the captured loop bodies even on a machine without CUDA."""
    grid = mixed_grid
    x, y = grid.centres.T

    def build():
        solver = create_overland_solver(
            grid=grid,
            implicit_gravity=True,
            pressure_preconditioner="packed",
            subcycle_mask=grid.widths[:, 0] <= 1.0,
            device="cpu",
        )
        solver.set_water_depth(0.5 + 0.005 * np.sin(x / 2.0) * np.cos(y))
        solver.set_boundary_inflow(side="west", discharge_m3_s=0.2)
        solver.set_boundary_normal_depth(side="east", friction_slope=0.0004)
        solver.run_device_loop(duration=0.45)
        return solver

    host, replay = build(), build()
    with wp.ScopedCapture(device="cpu") as capture:
        replay._subcycle.enqueue(replay)

    def schedule(steps, elapsed):
        return (lambda: wp.capture_launch(capture.graph)), None

    for duration, rain in [(1.0, 0.0), (1.5, 0.001), (2.0, 0.0002)]:
        for s in (host, replay):
            s.set_source_rates(rain=rain, infil=1.0e-5)
            s.set_boundary_inflow(side="west", discharge_m3_s=0.2 + 100 * rain)
        expected = host.run_device_loop(duration=duration)
        actual = replay._run(duration, 100000, scheduler=schedule)
        assert actual["pressure_iterations"] == expected["pressure_iterations"] > 0
        np.testing.assert_array_equal(
            host.get_conservative_state(), replay.get_conservative_state()
        )
        np.testing.assert_array_equal(
            host.cells.totals.numpy(), replay.cells.totals.numpy()
        )
