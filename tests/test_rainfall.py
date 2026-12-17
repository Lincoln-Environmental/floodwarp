"""Rainfall timing, spatial weighting and cumulative water accounting."""

import numpy as np
import pytest
import warp as wp
from floodwarp.config import _float_env
from floodwarp.diagnostics import compute_diagnostics
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.rainfall import Hyetograph


def build(interval, monkeypatch=None, reduce_mass="1"):
    if monkeypatch is not None:
        monkeypatch.setenv("OVERLANDER_REDUCE_MASS", reduce_mass)
    rng = np.random.default_rng(3)
    ny, nx = 30, 40
    bed = rng.random((ny, nx)) * 0.3
    manning = np.full((ny, nx), 0.04)
    mask = np.ones((ny, nx), dtype=np.int32)
    solver = LocalInertialSolver(
        ny, nx, 10.0, 10.0, bed, manning, mask, device="cpu", accounting_interval=interval
    )
    solver.set_water_depth(rng.random((ny, nx)) * 0.1)
    solver.set_source_rates(rain=np.full((ny, nx), 2.0e-5), infil=np.full((ny, nx), 1.0e-7))
    return solver


def test_deferred_accounting_preserves_trajectory_and_totals(monkeypatch):
    wp.init()
    reference = build(1, monkeypatch)
    deferred = build(7, monkeypatch)
    assert deferred._deferred_mass_accounting

    for _ in range(20):
        reference.step(fixed_dt=0.5)
        deferred.step(fixed_dt=0.5)

    assert np.array_equal(reference.get_water_depth(), deferred.get_water_depth())
    assert np.array_equal(reference.get_qx(), deferred.get_qx())
    assert np.array_equal(reference.get_qy(), deferred.get_qy())
    reference_totals = reference.cumulative_accounting()
    deferred_totals = deferred.cumulative_accounting()
    for key in reference_totals:
        assert deferred_totals[key] == pytest.approx(reference_totals[key], rel=1.0e-9, abs=1.0e-12)


def get_tol():
    if _float_env == "float64":
        return {"atol": 1e-12, "rtol": 1e-10, "mass_atol": 1e-12, "mass_rtol": 1e-10}
    return {"atol": 1e-5, "rtol": 1e-5, "mass_atol": 1e-5, "mass_rtol": 1e-5}


def create_base_solver(ny, nx, dx, dy, device="cpu"):
    wp.init()
    bed = np.zeros((ny, nx))
    manning = np.full((ny, nx), 0.035)
    mask = np.ones((ny, nx), dtype=np.int32)
    return LocalInertialSolver(ny, nx, dx, dy, bed, manning, mask, device=device)


def test_rainfall_conservation():
    tol = get_tol()
    ny, nx = 5, 5
    dx, dy = 10.0, 10.0
    solver = create_base_solver(ny, nx, dx, dy)

    R = 1e-4
    source = np.full((ny, nx), R)
    solver.set_source_rates(rain=source)

    dt = 10.0
    steps = 5
    for _ in range(steps):
        solver.step(remaining_time=dt)

    diag = compute_diagnostics(solver)
    expected_h = R * dt * steps
    assert np.allclose(solver.get_water_depth(), expected_h, atol=tol["atol"])
    assert abs(diag["mass_balance_residual"]) < tol["mass_atol"]


def _storm() -> Hyetograph:
    return Hyetograph(
        node_times_s=np.array([0.0, 10.0]),
        node_rates_m_per_s=np.array([0.001, 0.001]),
        storm_type="uniform",
        metadata={},
    )


def _solver(mask=None, device="cpu") -> LocalInertialSolver:
    if mask is None:
        mask = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.int32)
    ny, nx = mask.shape
    return LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=10.0,
        dy=10.0,
        bed_elevation=np.zeros((ny, nx)),
        manning_n=np.full((ny, nx), 0.04),
        active_mask=mask,
        device=device,
        infiltration_method="none",
        maximum_dt=2.0,
        adaptive_dt_growth_factor=None,
    )


def _multiplier() -> np.ndarray:
    return np.array([[0.5, 0.0, 1.5], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float64)


def _assert_expected_rain(solver: LocalInertialSolver, multiplier: np.ndarray) -> None:
    expected_depth = 0.01 * multiplier
    np.testing.assert_allclose(solver.get_water_depth(), expected_depth, rtol=2e-5, atol=2e-7)
    assert solver.cumulative_accounting()["rain"] == pytest.approx(
        float(np.sum(expected_depth) * 100.0), rel=2e-5
    )
    assert solver.cumulative_accounting()["infiltration"] == 0.0


def test_lts_spatial_rain_and_segmented_continuation():
    multiplier = _multiplier()
    continuous = _solver()
    segmented = _solver()
    for solver in (continuous, segmented):
        solver.set_rainfall_spatial_multiplier(multiplier)
    continuous.run_spatially_adaptive_loop(10.0, rainfall_hyetograph=_storm())
    segmented.run_spatially_adaptive_loop(5.0, rainfall_hyetograph=_storm())
    segmented.run_spatially_adaptive_loop(5.0, rainfall_hyetograph=_storm())
    _assert_expected_rain(continuous, multiplier)
    np.testing.assert_allclose(
        segmented.get_water_depth(), continuous.get_water_depth(), rtol=2e-5, atol=2e-7
    )
    assert segmented.cumulative_accounting()["rain"] == pytest.approx(
        continuous.cumulative_accounting()["rain"], rel=2e-5
    )
