"""Stage and free outlets on masked domains."""

import numpy as np
import pytest
from floodwarp.boundary_conditions import BOUNDARY_MASKED_NORTH_FREE, BOUNDARY_MASKED_NORTH_STAGE
from floodwarp.config import _float_env
from floodwarp.diagnostics import compute_diagnostics
from floodwarp.local_inertial_solver import LocalInertialSolver


def _mass_tolerance() -> float:
    return 1.0e-12 if _float_env == "float64" else 2.0e-6


# Each orientation: which strip of the 4x4 grid is inactive (nodata), which
# interior face array entry carries the masked FREE code, where water ponds
# initially, and the sign of outward flux through the masked face.
#   qx face i lies between cells i-1 and i; qy face j lies between rows j-1
#   and j.  Outward signs: west/south faces drain at q < 0, east/north at
#   q > 0.


def _advance(solver: LocalInertialSolver, *, steps: int, dt: float) -> None:
    for _ in range(steps):
        solver.step(remaining_time=dt, fixed_dt=dt)


def test_channel_drains_through_masked_free_coast(device: str) -> None:
    """A 1-cell-wide sloped channel exits into an exterior nodata strip."""
    ny, nx = 6, 4
    active_mask = np.zeros((ny, nx), dtype=np.int32)
    active_mask[0:5, 1] = 1
    bed = np.zeros((ny, nx), dtype=np.float64)
    bed[0:5, 1] = 0.2 * np.arange(5, 0, -1, dtype=np.float64)
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=5.0,
        dy=5.0,
        bed_elevation=bed,
        manning_n=np.full((ny, nx), 0.04, dtype=np.float64),
        active_mask=active_mask,
        device=device,
    )
    boundary = solver.boundary_type_qy.numpy()
    boundary[5, 1] = BOUNDARY_MASKED_NORTH_FREE
    solver.set_boundary_type_qy(boundary_type=boundary)
    depth_field = np.zeros((ny, nx), dtype=np.float64)
    depth_field[0:5, 1] = 0.3
    solver.set_water_depth(depth=depth_field)
    initial_volume = solver.initial_volume

    _advance(solver, steps=200, dt=0.1)

    depth = solver.get_water_depth()
    accounting = solver.cumulative_accounting()
    final_volume = float(depth.sum()) * float(solver.dx) * float(solver.dy)

    assert np.all(depth[active_mask == 0] == 0.0)
    assert np.all(depth[0:5, 1] < 0.3)
    assert final_volume < 0.5 * initial_volume
    assert accounting["boundary_outflow"] > 0.0
    assert accounting["boundary_inflow"] == 0.0
    assert initial_volume - final_volume == pytest.approx(
        accounting["boundary_outflow"], abs=_mass_tolerance()
    )


def test_masked_north_stage_allows_sea_level_inflow_below_zero_datum() -> None:
    bed = np.array([[-1.0], [-1.0]], dtype=np.float64)
    active_mask = np.array([[1], [0]], dtype=np.int32)
    solver = LocalInertialSolver(
        ny=2,
        nx=1,
        dx=5.0,
        dy=5.0,
        bed_elevation=bed,
        manning_n=np.full((2, 1), 0.04, dtype=np.float64),
        active_mask=active_mask,
        device="cpu",
    )
    boundary_type_qy = solver.boundary_type_qy.numpy()
    boundary_type_qy[1, 0] = BOUNDARY_MASKED_NORTH_STAGE
    solver.set_boundary_type_qy(boundary_type=boundary_type_qy)
    boundary_stage_qy = solver.boundary_stage_qy.numpy()
    boundary_stage_qy[1, 0] = 0.0
    solver.set_boundary_stage_qy(stage=boundary_stage_qy)
    solver.set_water_depth(depth=np.zeros((2, 1), dtype=np.float64))

    solver.step(remaining_time=0.05, fixed_dt=0.05)

    assert solver.get_qy()[1, 0] < 0.0
    assert solver.get_water_depth()[0, 0] > 0.0
    accounting = solver.cumulative_accounting()
    assert accounting["boundary_inflow"] > 0.0
    assert accounting["boundary_outflow"] == 0.0
    mass_tolerance = 1.0e-12 if _float_env == "float64" else 2.0e-6
    assert abs(compute_diagnostics(solver)["mass_balance_residual"]) < mass_tolerance
