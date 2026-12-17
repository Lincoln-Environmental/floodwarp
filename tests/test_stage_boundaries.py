"""Stage forcing and drawdown across partially wet boundaries."""

import numpy as np
import pytest
import warp as wp
from floodwarp.boundary_conditions import (
    BOUNDARY_MASKED_NORTH_STAGE,
    BOUNDARY_MASKED_WEST_STAGE,
    BOUNDARY_SPECIFIED_STAGE,
)
from floodwarp.config import NP_FLOAT, PRECISION_MODE
from floodwarp.local_inertial_solver import LocalInertialSolver


def stage_case(*, side, device, bed, stage, depth, mode="coarse", fused=True, minimum_dt=0.001):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    shape = (1, 1)
    if side == "masked_west":
        shape = (1, 2)
    elif side == "masked_north":
        shape = (2, 1)
    active = np.ones(shape, dtype=np.int32)
    if side == "masked_west":
        active[0, 0] = 0
    elif side == "masked_north":
        active[1, 0] = 0
    terrain = np.where(active, bed, 1.0e6)
    options = {}
    if mode == "traditional":
        options = dict(
            subgrid_bed_elevation=terrain.repeat(2, axis=0).repeat(2, axis=1), subgrid_resolution_m=1.0
        )
    solver = LocalInertialSolver(
        ny=shape[0],
        nx=shape[1],
        dx=2.0,
        dy=2.0,
        bed_elevation=terrain,
        manning_n=np.full(shape, 0.035),
        active_mask=active,
        device=device,
        maximum_dt=0.02,
        hydraulic_geometry_mode=mode,
        use_fused_kernels=fused,
        minimum_dt=minimum_dt,
        **options,
    )
    axis = "x" if side in ("west", "east", "masked_west") else "y"
    index = (0, 0)
    code = BOUNDARY_SPECIFIED_STAGE
    outward = -1.0
    if side in ("east", "masked_west"):
        index = (0, 1)
    elif side in ("north", "masked_north"):
        index = (1, 0)
    if side in ("east", "north", "masked_north"):
        outward = 1.0
    if side == "masked_west":
        code = BOUNDARY_MASKED_WEST_STAGE
    elif side == "masked_north":
        code = BOUNDARY_MASKED_NORTH_STAGE
    if axis == "x":
        types = solver.boundary_type_qx.numpy()
        values = solver.boundary_stage_qx.numpy()
        types[index], values[index] = code, stage
        solver.set_boundary_type_qx(boundary_type=types)
        solver.set_boundary_stage_qx(stage=values)
    else:
        types = solver.boundary_type_qy.numpy()
        values = solver.boundary_stage_qy.numpy()
        types[index], values[index] = code, stage
        solver.set_boundary_type_qy(boundary_type=types)
        solver.set_boundary_stage_qy(stage=values)
    solver.set_water_depth(depth=depth * active.astype(np.float64))
    return solver, axis, index, outward


def port_discharge(*, solver, axis, index, outward):
    values = solver.get_qx() if axis == "x" else solver.get_qy()
    return outward * float(values[index])


def assert_conservation(*, solver):
    totals = solver.cumulative_accounting()
    storage = float(solver.get_water_depth().sum()) * float(solver.dx) * float(solver.dy)
    residual = solver.initial_volume + totals["rain"] + totals["boundary_inflow"]
    residual -= storage + totals["infiltration"] + totals["boundary_outflow"]
    tolerance = 1.0e-12 if PRECISION_MODE == "fp64" else 2.0e-6
    assert abs(residual) < tolerance
    assert np.all(solver.get_water_depth() >= 0.0)


def test_masked_sea_boundary_floods_a_dry_cell_below_sea_level(device):
    side = 'masked_west'
    bed, depth = -1.0, 0.0
    solver, axis, index, outward = stage_case(side=side, device=device, bed=bed, stage=0.0, depth=depth)
    solver.step(remaining_time=0.02, fixed_dt=0.02)
    discharge = port_discharge(solver=solver, axis=axis, index=index, outward=outward)
    assert discharge < 0.0
    assert solver.cumulative_accounting()["boundary_inflow"] > 0.0
    assert_conservation(solver=solver)


def make_stage_case(*, orientation, spacing, maximum_dt, mode='coarse', device='cpu'):
    if PRECISION_MODE == 'mixed' and mode != 'coarse':
        pytest.skip('Traditional/enhanced SGS do not support conditioned mixed precision')
    active = np.ones((4, 4), np.int32)
    if orientation == 'west':
        active[:, 0] = 0
    elif orientation == 'east':
        active[:, -1] = 0
    elif orientation == 'south':
        active[0, :] = 0
    else:
        active[-1, :] = 0
    options = {}
    if mode != 'coarse':
        options = dict(
            hydraulic_geometry_mode=mode,
            subgrid_bed_elevation=np.zeros((8, 8)),
            subgrid_resolution_m=spacing / 2.0,
        )
    solver = LocalInertialSolver(
        ny=4,
        nx=4,
        dx=spacing,
        dy=spacing,
        bed_elevation=np.zeros((4, 4)),
        manning_n=np.full((4, 4), 0.035),
        active_mask=active,
        device=device,
        maximum_dt=maximum_dt,
        minimum_dt=0.000001,
        adaptive_dt_growth_factor=None,
        infiltration_method='none',
        track_max_water_depth=True,
        **options,
    )
    if orientation in ('west', 'east'):
        boundary = solver.boundary_type_qx.numpy().copy()
        boundary[:, 1 if orientation == 'west' else 3] = 5 if orientation == 'west' else 10
        solver.set_boundary_type_qx(boundary_type=boundary)
    else:
        boundary = solver.boundary_type_qy.numpy().copy()
        boundary[1 if orientation == 'south' else 3, :] = 11 if orientation == 'south' else 4
        solver.set_boundary_type_qy(boundary_type=boundary)
    return solver


def simulate_stage(*, orientation, spacing, maximum_dt, rise_time, mode='coarse', device='cpu', graph=False):
    solver = make_stage_case(
        orientation=orientation, spacing=spacing, maximum_dt=maximum_dt, mode=mode, device=device
    )
    series = (np.array([0.0, rise_time, 1.0, 2.0]), np.array([0.0, 1.0, 0.0, 0.0]))
    options = {'stage_series_qx': series} if orientation in ('west', 'east') else {'stage_series_qy': series}
    rows = []
    for target in np.arange(0.1, 2.01, 0.1):
        solver.run_device_loop(
            duration=float(target - solver.simulation_time), use_cuda_graph=graph, **options
        )
        ledger = solver.cumulative_accounting()
        rows.append([float(target), ledger['boundary_inflow'], ledger['boundary_outflow']])
    depth = solver.get_water_depth().copy()
    ledger = solver.cumulative_accounting()
    residual = (
        ledger['boundary_inflow']
        - ledger['boundary_outflow']
        - float(depth.sum(dtype=np.float64)) * spacing**2
    )
    # Roundoff scales with supplied m³ and state precision, not a universal
    # dimensionless tolerance. The existing FP64 conservation bound remains.
    tolerance = (
        1e-9 * max(1.0, ledger['boundary_inflow']) + 16.0 * np.finfo(NP_FLOAT).eps * ledger['boundary_inflow']
    )
    assert abs(residual) < tolerance
    assert np.isfinite(depth).all() and depth.min() >= 0.0
    return depth, solver.get_max_water_depth().copy(), np.asarray(rows)


def test_rising_and_triangular_stages_converge(record_property):
    orientation = 'north'
    spacing = 5.0
    rise_time = 0.05
    depth, maximum, rows = simulate_stage(
        orientation=orientation, spacing=spacing, maximum_dt=60.0, rise_time=rise_time
    )
    reference, reference_max, expected = simulate_stage(
        orientation=orientation, spacing=spacing, maximum_dt=0.002, rise_time=rise_time
    )
    refined, _, _ = simulate_stage(
        orientation=orientation, spacing=spacing, maximum_dt=0.005, rise_time=rise_time
    )
    # The late reflected wave remains first-order in the hydraulic timestep;
    # refinement must reduce that error independently of boundary quadrature.
    assert np.linalg.norm(refined - reference) <= np.linalg.norm(depth - reference) + 1e-6
    np.testing.assert_allclose(refined, reference, atol=0.01, rtol=0.05)
    np.testing.assert_allclose(maximum, reference_max, atol=0.01, rtol=0.05)
    volume_budget = 1e-5 * spacing**2 + 0.05 * expected[-1, 1]
    assert np.max(np.abs(rows[-1, 1:] - expected[-1, 1:])) <= volume_budget
    q = np.diff(np.r_[0.0, rows[:, 1] - rows[:, 2]]) / 0.1
    qref = np.diff(np.r_[0.0, expected[:, 1] - expected[:, 2]]) / 0.1
    nrmse = float(np.sqrt(np.mean((q - qref) ** 2)) / max(1e-12, float(np.max(np.abs(qref)))))
    assert nrmse < 0.05
    assert abs(rows[int(np.argmax(q)), 0] - expected[int(np.argmax(qref)), 0]) <= 0.1 + 1e-9
    record_property('default_final_depth_rmse_m', float(np.sqrt(np.mean((depth - reference) ** 2))))
    record_property('refined_final_depth_rmse_m', float(np.sqrt(np.mean((refined - reference) ** 2))))
    record_property(
        'default_maximum_envelope_rmse_m', float(np.sqrt(np.mean((maximum - reference_max) ** 2)))
    )
    record_property('default_hydrograph_nrmse', nrmse)
