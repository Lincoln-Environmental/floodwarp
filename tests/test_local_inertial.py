"""Local inertia, independent flux references, precision and local time stepping."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from floodwarp.boundary_conditions import BOUNDARY_FREE_OUTFLOW, BOUNDARY_SPECIFIED_STAGE
from floodwarp.config import PRECISION_MODE, _float_env
from floodwarp.diagnostics import compute_diagnostics
from floodwarp.local_inertial_reference import step_local_inertial_numpy
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.rainfall import build_uniform_hyetograph
from validation.lisflood_fp_free_boundary import free_boundary_unit_discharge


def get_tol():
    if _float_env == "float64":
        return {"atol": 1e-12, "rtol": 1e-10, "mass_atol": 1e-12, "mass_rtol": 1e-10}
    return {"atol": 1e-5, "rtol": 1e-5, "mass_atol": 1e-5, "mass_rtol": 1e-5}


def test_cpu_warp_equivalence():
    tol = get_tol()
    ny, nx = 3, 3
    dx, dy = 10.0, 10.0

    device = "cuda:0" if wp.is_device_available("cuda:0") else "cpu"

    np.random.seed(42)
    bed = np.random.rand(ny, nx)
    manning = np.full((ny, nx), 0.035)
    mask = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)

    solver = LocalInertialSolver(
        ny, nx, dx, dy, bed, manning, mask, device=device, validation_profile='default'
    )

    b_qx = solver.boundary_type_qx.numpy()
    b_qx[0, 0] = BOUNDARY_FREE_OUTFLOW
    b_qx[0, nx] = BOUNDARY_SPECIFIED_STAGE
    solver.set_boundary_type_qx(b_qx)

    b_stage = solver.boundary_stage_qx.numpy()
    b_stage[0, nx] = 2.0
    solver.set_boundary_stage_qx(b_stage)

    h_init = np.random.rand(ny, nx)
    h_init[mask == 0] = 0.0
    solver.set_water_depth(h_init)

    rain = np.random.rand(ny, nx) * 1e-4
    infil = np.random.rand(ny, nx) * 1e-5
    solver.set_source_rates(rain=rain, infil=infil)

    # Re-run numpy with actual accepted dt to ensure exact match step-by-step
    solver2 = LocalInertialSolver(
        ny, nx, dx, dy, bed, manning, mask, device="cpu", validation_profile='default'
    )
    solver2.set_boundary_type_qx(b_qx)
    solver2.set_boundary_stage_qx(b_stage)
    solver2.set_water_depth(h_init)
    solver2.set_source_rates(rain=rain, infil=infil)

    h_np = h_init.copy()
    qx_np = solver2.get_qx().copy()
    qy_np = solver2.get_qy().copy()

    for _ in range(3):
        dt = solver2.step()

        res = step_local_inertial_numpy(
            water_depth=h_np,
            bed_elevation=bed,
            manning_n=manning,
            active_mask=mask,
            qx=qx_np,
            qy=qy_np,
            rainfall_rate=rain,
            other_source_rate=np.zeros((ny, nx)),
            infiltration_capacity=infil,
            boundary_type_qx=b_qx,
            boundary_stage_qx=b_stage,
            boundary_type_qy=solver2.boundary_type_qy.numpy(),
            boundary_stage_qy=solver2.boundary_stage_qy.numpy(),
            dx=dx,
            dy=dy,
            dt=dt,  # Force numpy to use the exact same dt accepted by warp
            gravity=9.80665,
            dry_depth=1.0e-4,
            depth_epsilon=1.0e-6,
            cfl_number=0.4,
            limiter_epsilon=1e-12,
            negative_depth_tolerance=1e-8,
        )
        h_np = res["water_depth"]
        qx_np = res["qx"]
        qy_np = res["qy"]

        assert np.allclose(solver2.get_water_depth(), h_np, atol=tol["atol"])
        assert np.allclose(solver2.get_qx(), qx_np, atol=tol["atol"])
        assert np.allclose(solver2.get_qy(), qy_np, atol=tol["atol"])


def test_float32_free_operator_matches_reference_intermediate_rounding() -> None:
    result = free_boundary_unit_discharge(
        q_old=0.13,
        edge_depth=0.3456789,
        edge_bed=1000.125,
        inward_depth=0.3123456,
        inward_bed=1000.0,
        manning_n=0.035,
        spacing=10.0,
        dt=0.25,
        arithmetic="float32",
    )
    assert isinstance(result, np.float32)
    assert float(result) == pytest.approx(0.14275598526000977, abs=1e-9)


def create_valley_solver(ny=8, nx=8, device="cpu"):
    wp.init()
    downstream_slope = 0.002
    bed = np.zeros((ny, nx), dtype=np.float64)
    for j in range(ny):
        bed[j, :] = downstream_slope * (ny - 1 - j) * 10.0
    manning = np.full((ny, nx), 0.035, dtype=np.float64)
    mask = np.ones((ny, nx), dtype=np.int32)
    solver = LocalInertialSolver(
        ny, nx, 10.0, 10.0, bed, manning, mask, device=device, adaptive_dt_growth_factor=None
    )
    boundary = solver.boundary_type_qy.numpy()
    boundary[ny, :] = BOUNDARY_FREE_OUTFLOW
    solver.set_boundary_type_qy(boundary)
    return solver


def run_lts(solver, duration, rainfall_hyetograph=None, **kwargs):
    defaults = {"max_levels": 6, "wet_max_level": 2}
    defaults.update(kwargs)
    return solver.run_spatially_adaptive_loop(
        duration=duration, rainfall_hyetograph=rainfall_hyetograph, **defaults
    )


def test_accuracy_control_conserves_mass_with_rainfall():
    solver = create_valley_solver()
    hyetograph = build_uniform_hyetograph(duration_s=3600.0, total_depth_m=0.02)
    result = run_lts(solver, duration=1800.0, rainfall_hyetograph=hyetograph)
    diagnostics = compute_diagnostics(solver)
    assert abs(diagnostics["relative_mass_balance_error"]) < 1.0e-9
    assert result["macro_steps"] > 0
    assert result["base_steps"] >= result["macro_steps"]


def build_solver(bed: np.ndarray) -> LocalInertialSolver:
    """Build a closed mixed-precision solver with a supplied FP64 DEM."""
    ny, nx = bed.shape
    return LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=10.0,
        dy=10.0,
        bed_elevation=bed,
        manning_n=np.full((ny, nx), 0.035),
        active_mask=np.ones((ny, nx), dtype=np.int32),
        device="cpu",
    )


@pytest.mark.parametrize("source", ["rain", "other", "infil"])
def test_lts_accumulates_small_sources_across_calls(source):
    # Each second adds or removes 1/8 of the upward FP32 spacing at 1 m.
    initial = np.ones((3, 4))
    solver = build_solver(np.zeros_like(initial))
    solver.set_water_depth(initial)
    rate = 2.0 ** -26
    solver.set_source_rates(**{source: np.full_like(initial, rate)})
    signed = -rate if source == "infil" else rate
    for n in range(1, 9):
        # Grow the schedule buffer while a fractional volume is pending.
        run_lts(solver, 1.0, max_levels=2 if n == 1 else 3)
        diag = compute_diagnostics(solver)
        expected = (1.0 + n * signed) * initial.size * 100.0
        rounded = solver.get_water_depth().sum(dtype=np.float64) * 100.0
        assert diag["total_surface_water_volume"] == pytest.approx(expected, rel=1e-14)
        assert rounded + diag["lts_storage_remainder_m3"] == pytest.approx(expected, rel=1e-14)
        assert abs(diag["mass_balance_residual"]) < 1e-11
    np.testing.assert_array_equal(solver.get_water_depth(), initial + 8 * signed)

    run_lts(solver, 1.0)
    solver.set_water_depth(initial)
    assert compute_diagnostics(solver)["lts_storage_remainder_m3"] == 0.0
    run_lts(solver, 1.0)
    assert abs(compute_diagnostics(solver)["mass_balance_residual"]) < 1e-11


def test_lts_global_transition_uses_stored_precision():
    initial = np.ones((3, 4))
    solver = build_solver(np.zeros_like(initial))
    solver.set_water_depth(initial)
    solver.set_source_rates(rain=initial * 2.0 ** -26)
    run_lts(solver, 1.0)
    solver.set_source_rates(rain=np.zeros_like(initial))
    solver.step(fixed_dt=0.1)
    run_lts(solver, 1.0)
    assert compute_diagnostics(solver)["lts_storage_remainder_m3"] == 0.0


@pytest.mark.parametrize("ny,nx", [(1, 1), (1, 4), (3, 1), (3, 4)])
def test_free_outlet_trace_counts_each_face_and_storage_once(ny, nx):
    dx, dy, dt = 2.0, 3.0, 0.02
    shape = (ny, nx)
    solver = LocalInertialSolver(
        ny, nx, dx, dy, np.zeros(shape), np.full(shape, 0.03), np.ones(shape, dtype=np.int32),
        device="cpu", free_outflow_closure="local_or_prescribed_slope",
    )
    solver.set_water_depth(np.full(shape, 0.5))
    bx = solver.boundary_type_qx.numpy().copy()
    by = solver.boundary_type_qy.numpy().copy()
    bx[:, [0, -1]] = BOUNDARY_FREE_OUTFLOW
    by[[0, -1], :] = BOUNDARY_FREE_OUTFLOW
    solver.set_boundary_type_qx(bx)
    solver.set_boundary_type_qy(by)

    # A missing inward neighbour has the same stage as the edge.
    solver.step(fixed_dt=dt)
    np.testing.assert_array_equal(solver.get_water_depth(), 0.5)
    trace = solver.free_outlet_trace_snapshot()
    assert trace["outlet_face_count"] == 2 * (ny + nx)
    assert trace["outlet_abs_surface_slope_max"] == 0.0
    assert trace["overlander_surface_volume_m3"] == 0.5 * nx * ny * dx * dy

    sx, sy = np.zeros(bx.shape), np.zeros(by.shape)
    sx[:, [0, -1]] = (0.01, 0.02)
    sy[[0, -1], :] = np.array([[0.03], [0.04]])
    solver.set_free_outflow_slope_qx(sx)
    solver.set_free_outflow_slope_qy(sy)
    solver.step(fixed_dt=dt)
    # Starting from rest eliminates the Manning term for this step.
    expected = 9.80665 * dt * 0.5 * (ny * dy * 0.03 + nx * dx * 0.07)
    tol = 1e-12 if PRECISION_MODE == "fp64" else 5e-7
    trace = solver.free_outlet_trace_snapshot()
    assert trace["overlander_boundary_qout_m3_per_s"] == pytest.approx(expected, rel=tol)
    assert solver.cumulative_accounting()["boundary_outflow"] == pytest.approx(dt * expected, rel=tol)
    volume = solver.get_water_depth().sum(dtype=np.float64) * dx * dy
    assert trace["overlander_surface_volume_m3"] == pytest.approx(volume, rel=1e-14)


@pytest.mark.skipif(PRECISION_MODE != "mixed", reason="Conditioned face fields require mixed precision")
def test_high_datum_still_water_remains_still() -> None:
    """The relative formulation is invariant to an otherwise irrelevant datum."""
    wp.init()
    ny, nx = 4, 5
    y, x = np.mgrid[0:ny, 0:nx]
    bed = 1.0e6 + 0.001 * x + 0.0007 * y
    solver = build_solver(bed=bed)
    eta = 1.0e6 + 2.0
    initial_depth = eta - bed
    solver.set_water_depth(depth=initial_depth)

    for _ in range(5):
        solver.step(fixed_dt=0.1)

    assert np.allclose(solver.get_water_depth(), initial_depth, rtol=0.0, atol=2.0e-6)
    assert np.allclose(solver.get_qx(), 0.0, rtol=0.0, atol=2.0e-6)
    assert np.allclose(solver.get_qy(), 0.0, rtol=0.0, atol=2.0e-6)


def test_cpu_front_buffer_tracks_a_radial_release_and_conserves_water():
    y, x = np.indices((80, 160))
    initial = np.where((y - 40)**2 + (x - 52)**2 < 12.8**2, 1.0, 0.0)
    results = {}
    for method in ("fine", "global", "buffered"):
        solver = build_solver(np.zeros_like(initial))
        solver.set_water_depth(initial)
        if method == "buffered":
            stats = run_lts(solver, duration=60., max_levels=5, buffer_wetting_front=True)
            assert stats["buffered_cell_classifications"] > 0
        else:
            if method == "fine":
                solver.maximum_dt = 0.25
            solver.run_device_loop(duration=60.)
        depth = solver.get_water_depth()
        assert depth.min() >= 0
        np.testing.assert_allclose(
            depth.sum(dtype=np.float64), initial.sum(), rtol=max(1e-10, 4 * np.finfo(depth.dtype).eps)
        )
        results[method] = depth
    error = abs(results["buffered"] - results["global"])
    assert error.max() < 0.02
    assert np.sqrt(np.mean((results["buffered"] - results["fine"])**2)) < 0.01
