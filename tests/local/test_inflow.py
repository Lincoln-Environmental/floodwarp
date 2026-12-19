"""Prescribed local discharges are external transfers in the accepted ledger."""

import numpy as np
import pytest

from floodwarp import RectilinearGrid, create_local_solver


@pytest.mark.parametrize("method", ["hancock", "fv1", "fv2", "fv1_muscl_euler"])
@pytest.mark.parametrize("side", ["west", "east", "south", "north"])
def test_inflow_volumes_and_momentum(device, method, side):
    grid = RectilinearGrid(delr=[1.0, 2.0, 1.0], delc=[2.0, 1.0, 1.0])
    model = create_local_solver(
        grid, solver_method=method, device=device, manning_n=0.0
    )
    model.set_water_depth(0.5)
    model.set_boundary_inflow(side=side, discharge_m3_s=[0.1, 0.0, 0.05])
    receipt = model.step_with_receipt(fixed_dt=0.01)
    ids = model.grid.boundary_cells(side)
    np.testing.assert_allclose(receipt.defect(), 0, atol=2e-14)
    budget = model.cumulative_accounting()
    assert budget["boundary_inflow"] == pytest.approx(0.0015, abs=1e-14)
    assert budget["boundary_outflow"] == budget["rain"] == 0
    coordinate = 1 if side in ("west", "east") else 2
    sign = 1 if side in ("west", "south") else -1
    assert np.all(sign * model.get_conservative_state()[ids[[0, 2]], coordinate] > 0)
    # Change the total and mask after capture. A zero total shuts the side.
    model.set_boundary_inflow(side=side, discharge_m3_s=0.2)
    model.run_device_loop(duration=0.3)
    model.set_boundary_inflow(side=side, discharge_m3_s=0.0)
    model.run_device_loop(duration=0.1)
    budget = model.cumulative_accounting()
    assert model.closed_boundaries
    assert budget["boundary_inflow"] == pytest.approx(0.0615, abs=1e-13)
    assert abs(budget["residual"]) < 1e-12


@pytest.mark.parametrize("method", ["hancock", "fv1", "fv2", "fv1_muscl_euler"])
def test_matched_subcritical_flow_on_unequal_spans(device, method):
    grid = RectilinearGrid(delr=[2.0, 1.0, 1.0], delc=[2.0, 1.0, 1.0])
    model = create_local_solver(
        grid,
        solver_method=method,
        device=device,
        manning_n=0.0,
        boundaries={"east": "free"},
    )
    model.set_water_depth(0.8)
    model.set_momentum(hu=0.24, hv=0.0)
    model.set_boundary_inflow(side="west", discharge_m3_s=0.24 * 4.0)
    before = model.get_conservative_state()
    model.run_device_loop(duration=2.0)
    np.testing.assert_allclose(
        model.get_conservative_state(), before, atol=1e-13, rtol=0
    )
    budget = model.cumulative_accounting()
    for key in ("boundary_inflow", "boundary_outflow"):
        assert budget[key] == pytest.approx(1.92, abs=1e-13)


def test_quadtree_dry_inlet_and_rejected_inputs(builder, device):
    pytest.importorskip("shapely", minversion="2")
    mesh = builder.build(method="quadtree")
    model = create_local_solver(mesh, device=device)
    model.set_boundary_inflow(side="west", discharge_m3_s=0.6)
    for rates in (np.nan, -1.0, [0.1] * (mesh.n + 1)):
        with pytest.raises(ValueError):
            model.set_boundary_inflow(side="west", discharge_m3_s=rates)
    with pytest.raises(ArithmeticError):
        model.step_with_receipt(fixed_dt=100.0)
    assert model.cumulative_accounting()["boundary_inflow"] == 0
    model.run_device_loop(duration=0.2)
    assert np.min(model.get_water_depth()) >= 0.0
    budget = model.cumulative_accounting()
    assert budget["boundary_inflow"] == pytest.approx(0.12, abs=1e-13)
    assert budget["storage"] == pytest.approx(0.12, abs=1e-13)
