"""Committed outflow, water availability and soil infiltration laws."""

import numpy as np
import pytest
import warp as wp
from floodwarp.config import NP_FLOAT, PRECISION_MODE, WP_FLOAT, _float_env
from floodwarp.diagnostics import compute_diagnostics
from floodwarp.infiltration import green_ampt_infiltration_increment_m
from floodwarp.local_inertial_kernels import DL_DT, DL_RAIN_RATE, DL_SIZE, device_loop_apply_sources_kernel
from floodwarp.local_inertial_solver import LocalInertialSolver


def get_tol():
    if _float_env == "float64":
        return {"mass_atol": 1e-12}
    return {"mass_atol": 1e-5}


def build_draining_case(device):
    """One thin-film cell forced to drain fully within a single step."""
    wp.init()
    ny, nx = 1, 2
    bed = np.array([[50.0, 0.0]])  # extreme slope drives a limiter-capped drain
    manning = np.full((ny, nx), 0.035)
    mask = np.ones((ny, nx), dtype=np.int32)
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=10.0,
        dy=10.0,
        bed_elevation=bed,
        manning_n=manning,
        active_mask=mask,
        device=device,
        validation_profile="lisflood_fp_acc",
    )
    # Thin film above the ACC dry/infiltration gate (1e-3 m).
    solver.set_water_depth(np.array([[2.0e-3, 0.0]]))
    # Strong infiltration: uncapped this removes 5e-5 m in the step below,
    # far beyond the 1e-8 m negative-depth tolerance.
    solver.set_source_rates(infil=np.full((ny, nx), 1.0e-4))
    return solver


def run_draining_step(device):
    solver = build_draining_case(device)
    solver.step(remaining_time=0.5, fixed_dt=0.5)
    return solver


def assert_draining_step_survives(solver):
    tol = get_tol()
    h_final = solver.get_water_depth()
    assert np.all(h_final >= 0.0)
    diag = compute_diagnostics(solver)
    assert abs(diag["mass_balance_residual"]) < tol["mass_atol"]
    # The infiltration sink must have been capped below its nominal 5e-5 m
    # (only the limiter slack remaining after the committed drain applies).
    full_infiltration = 1.0e-4 * 0.5 * 100.0
    assert 0.0 <= diag["cumulative_infiltration_volume"] < full_infiltration


def test_acc_infiltration_capped_at_committed_outflow_cpu():
    assert_draining_step_survives(run_draining_step("cpu"))


def make_constant_subgrid_solver(
    *, ny=1, nx=1, device="cpu", rate_m_per_s=30.0 / 1000.0 / 3600.0, maximum_dt=3600.0
):
    """Build cells with five low native subcells (a 20% wet fraction)."""
    factor = 5
    native = np.full((ny * factor, nx * factor), 10.0)
    for j in range(ny):
        for i in range(nx):
            native[j * factor, i * factor : (i + 1) * factor] = 0.0
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=5.0,
        dy=5.0,
        bed_elevation=np.full((ny, nx), 8.0),
        manning_n=np.full((ny, nx), 0.05),
        active_mask=np.ones((ny, nx), dtype=np.int32),
        device=device,
        maximum_dt=maximum_dt,
        adaptive_dt_growth_factor=None,
        hydraulic_geometry_mode="traditional",
        subgrid_bed_elevation=native,
        subgrid_resolution_m=1.0,
        infiltration_method="constant",
    )
    solver.set_source_rates(infil=np.full((ny, nx), rate_m_per_s))
    return solver, rate_m_per_s


def _set_constant_rate(solver, rate_m_per_s, ny=1, nx=1):
    solver.set_source_rates(infil=np.full((ny, nx), rate_m_per_s))


def _committed_constant_source_result(device: str, execution_path: str):
    """Run the host or device-loop source kernel with a prescribed outflow."""
    solver, rate = make_constant_subgrid_solver(device=device, rate_m_per_s=0.1)
    _set_constant_rate(solver, rate)
    # At 2.2 m storage, the 20% low subcells and 80% high subcells are all
    # wet. A 2.0 m committed outflow leaves 0.2 m in the low 20% channel.
    solver.set_water_depth(np.array([[2.2]]))
    committed_qx = wp.array(np.array([[0.0, 10.0]]), dtype=WP_FLOAT, device=device)
    committed_qy = wp.zeros((2, 1), dtype=WP_FLOAT, device=device)

    if execution_path == "host_source":
        solver._apply_sources(
            dt_wp=WP_FLOAT(1.0), defer=False, flush=True, committed_qx=committed_qx, committed_qy=committed_qy
        )
    elif execution_path == "device_loop_source":
        control_host = np.zeros(DL_SIZE, dtype=np.float64)
        control_host[DL_DT] = 1.0
        control_host[DL_RAIN_RATE] = 0.0
        control = wp.array(control_host, dtype=wp.float64, device=device)
        wp.launch(
            kernel=device_loop_apply_sources_kernel,
            dim=(1, 1),
            inputs=[
                solver.water_depth,
                solver.rainfall_rate,
                solver.rainfall_spatial_multiplier,
                solver.other_source_rate,
                solver.infiltration_capacity,
                solver.infiltration_f0,
                solver.infiltration_fd,
                solver.infiltration_k,
                solver.green_ampt_ks,
                solver.green_ampt_psi,
                solver.green_ampt_delta_theta,
                solver.cumulative_infiltration,
                solver.infiltration_method,
                solver._source_subgrid_infiltration_enabled,
                solver._source_subgrid_cell_z,
                solver._source_subgrid_cell_breakpoints,
                solver._source_subgrid_cell_count,
                solver.active_mask,
                control,
                0,
                solver.source_mode,
                solver.dry_depth,
                committed_qx,
                committed_qy,
                1,
                solver.applied_rain,
                solver.applied_other,
                solver.applied_infil,
                solver.dx,
                solver.dy,
                solver.cumulative_totals,
                1,
                0,
                solver.additional_source_rate,
                solver.infiltration_exclusion_mask,
                solver.infiltration_cap_active,
                solver.infiltration_cap_remaining_m,
                solver._metrics,
            ],
            device=device,
        )
    else:
        raise ValueError(f"Unknown execution path: {execution_path}")

    wp.synchronize_device(device)
    return (float(solver.get_water_depth()[0, 0]), float(solver.applied_infil.numpy()[0, 0]))


@pytest.mark.skipif(PRECISION_MODE != "mixed", reason="Only mixed rejects traditional subgrid geometry")
def test_mixed_rejects_unsupported_subgrid_sources():
    with pytest.raises(ValueError, match="conditioned mixed-precision kernel path"):
        make_constant_subgrid_solver()


@pytest.mark.skipif(PRECISION_MODE == "mixed", reason="Traditional subgrid requires FP32 or FP64")
@pytest.mark.parametrize("execution_path", ["host_source", "device_loop_source"])
def test_constant_committed_outflow_uses_post_outflow_wet_fraction(device, execution_path):
    if device == "cuda:0" and not wp.is_device_available(device):
        pytest.skip("CUDA is unavailable")

    source_depth, applied_infil = _committed_constant_source_result(
        device=device, execution_path=execution_path
    )
    committed_outflow_depth = 2.0
    capacity_depth = 0.1  # rate 0.1 m/s over the 1 s source interval
    # The wet fraction, rate and stored depth use the hydraulic precision.
    # Check their representable values, including the FP32 multiplication.
    expected_infiltration = NP_FLOAT(0.2) * NP_FLOAT(capacity_depth)
    expected_depth = NP_FLOAT(2.2) - expected_infiltration

    # Source application itself retains the committed flux for continuity.
    assert source_depth == pytest.approx(float(expected_depth), abs=1.0e-12)
    assert applied_infil == pytest.approx(float(expected_infiltration), abs=1.0e-12)
    assert source_depth - committed_outflow_depth >= 0.0

    # Once continuity consumes the prescribed outflow, H_initial - Q_out =
    # H_final + I exactly. This distinguishes the correct 20% result from
    # the erroneous pre-outflow full-wet result.
    post_continuity_depth = source_depth - committed_outflow_depth
    recovered = NP_FLOAT(post_continuity_depth + applied_infil + committed_outflow_depth)
    assert float(recovered) == pytest.approx(float(NP_FLOAT(2.2)), abs=1.0e-12)


def exponential_solver(ny=1, nx=1, *, f0=0.01, fd=0.1, k=0.001, active_mask=None, **kwargs):
    if active_mask is None:
        active_mask = np.ones((ny, nx), dtype=np.uint8)
    return LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros((ny, nx)),
        manning_n=np.full((ny, nx), 0.05),
        active_mask=active_mask,
        device="cpu",
        infiltration_method="exponential",
        infiltration_f0_m_per_s=f0,
        infiltration_fd_m=fd,
        infiltration_k_m_per_s=k,
        **kwargs,
    )


def test_mass_balance_and_diagnostics_for_exponential_mode():
    solver = exponential_solver(maximum_dt=0.25)
    solver.set_uniform_rainfall_rate(0.02)
    solver.set_water_depth(np.zeros((1, 1)))
    solver.run_spatially_adaptive_loop(
        duration=2.0, max_levels=0, wet_max_level=0, accuracy_fraction=0.25, accuracy_depth_scale=1.0e-3
    )
    diagnostics = compute_diagnostics(solver)
    assert diagnostics["total_infiltration_volume_m3"] > 0.0
    assert diagnostics["maximum_cumulative_infiltration_m"] > 0.0
    assert abs(diagnostics["mass_balance_residual"]) < 1.0e-12
    assert diagnostics["cumulative_rainfall_volume"] == pytest.approx(
        diagnostics["total_surface_water_volume"] + diagnostics["total_infiltration_volume_m3"]
    )


def test_lts_matches_small_global_steps_for_a_flat_source_case():
    kwargs = dict(maximum_dt=0.25, adaptive_dt_growth_factor=None)
    global_solver = exponential_solver(**kwargs)
    lts_solver = exponential_solver(**kwargs)
    for solver in (global_solver, lts_solver):
        solver.set_uniform_rainfall_rate(0.02)
        solver.set_water_depth(np.zeros((1, 1)))
    for _ in range(4):
        global_solver.step(0.25, fixed_dt=0.25)
    lts_solver.run_spatially_adaptive_loop(
        duration=1.0, max_levels=0, wet_max_level=0, accuracy_fraction=0.25, accuracy_depth_scale=1.0e-3
    )
    np.testing.assert_allclose(
        lts_solver.get_water_depth(), global_solver.get_water_depth(), rtol=0.0, atol=2.0e-7
    )
    np.testing.assert_allclose(
        lts_solver.cumulative_infiltration_m, global_solver.cumulative_infiltration_m, rtol=0.0, atol=2.0e-7
    )


def scalar_reference(f0, ks, psi, delta_theta, dt):
    a = psi * delta_theta
    if ks == 0.0 or dt == 0.0:
        return 0.0
    if a == 0.0:
        return ks * dt
    lower = 0.0
    upper = ks * dt + 2.0 * np.sqrt(a * ks * dt) + 2.0 * a
    for _ in range(160):
        middle = 0.5 * (lower + upper)
        residual = middle - a * np.log1p(middle / (f0 + a))
        if residual < ks * dt:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def green_ampt_solver(
    *, method="green_ampt", ks=0.001, psi=0.1, deficit=0.2, ny=1, nx=1, device="cpu", **kwargs
):
    return LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros((ny, nx)),
        manning_n=np.full((ny, nx), 0.05),
        active_mask=np.ones((ny, nx), dtype=np.uint8),
        device=device,
        infiltration_method=method,
        infiltration_ks_m_per_s=ks,
        infiltration_psi_f_m=psi,
        infiltration_delta_theta=deficit,
        **kwargs,
    )


def test_numpy_finite_step_matches_high_accuracy_reference_and_limits():
    actual = green_ampt_infiltration_increment_m(0.012, 0.0004, 0.2, 0.31, 120.0)
    expected = scalar_reference(0.012, 0.0004, 0.2, 0.31, 120.0)
    assert actual == pytest.approx(expected, rel=1e-13)
    assert green_ampt_infiltration_increment_m(0.0, 0.002, 0.5, 0.0, 10.0) == pytest.approx(0.02)
    assert green_ampt_infiltration_increment_m(0.0, 0.0, 0.5, 0.2, 10.0) == 0.0


def test_single_cell_solver_matches_analytical_ponding_transition(device):
    import warp as wp

    if device == "cuda:0" and not wp.is_device_available(device):
        pytest.skip("CUDA unavailable")
    solver = green_ampt_solver(ks=0.001, psi=0.1, deficit=0.2, device=device)
    solver.set_uniform_rainfall_rate(0.002)
    solver.step(20.0, fixed_dt=20.0)
    ponding_f = 0.02
    expected = ponding_f + scalar_reference(ponding_f, 0.001, 0.1, 0.2, 10.0)
    assert solver.cumulative_infiltration_m[0, 0] == pytest.approx(expected, rel=2e-4)
    assert solver.get_water_depth()[0, 0] == pytest.approx(0.04 - expected, abs=2e-6)
    assert abs(compute_diagnostics(solver)["mass_balance_residual"]) < 1e-9


def test_device_loop_and_lts_match_global_green_ampt_source_update():
    def build():
        solver = green_ampt_solver(
            ks=0.001, psi=0.2, deficit=0.3, maximum_dt=0.25, adaptive_dt_growth_factor=None
        )
        solver.set_uniform_rainfall_rate(0.003)
        solver.set_water_depth(np.zeros((1, 1)))
        return solver

    global_solver = build()
    for _ in range(4):
        global_solver.step(0.25, fixed_dt=0.25)
    device_loop = build()
    device_loop.run_device_loop(1.0, sync_interval=4)
    lts = build()
    lts.run_spatially_adaptive_loop(
        duration=1.0, max_levels=0, wet_max_level=0, accuracy_fraction=0.25, accuracy_depth_scale=1e-3
    )
    for solver in (device_loop, lts):
        np.testing.assert_allclose(solver.get_water_depth(), global_solver.get_water_depth(), atol=2e-6)
        np.testing.assert_allclose(
            solver.cumulative_infiltration_m, global_solver.cumulative_infiltration_m, atol=2e-6
        )


@pytest.mark.skipif(PRECISION_MODE == "mixed", reason="Traditional subgrid requires FP32 or FP64")
def test_subgrid_green_ampt_uses_available_water_and_conserves_mass():
    native = np.zeros((5, 5), dtype=np.float64)
    solver = LocalInertialSolver(
        ny=1,
        nx=1,
        dx=5.0,
        dy=5.0,
        bed_elevation=np.zeros((1, 1)),
        manning_n=np.full((1, 1), 0.05),
        active_mask=np.ones((1, 1), dtype=np.uint8),
        device="cpu",
        hydraulic_geometry_mode="traditional",
        subgrid_bed_elevation=native,
        subgrid_resolution_m=1.0,
        infiltration_method="green_ampt",
        infiltration_ks_m_per_s=1e-5,
        infiltration_psi_f_m=0.2,
        infiltration_delta_theta=0.3,
        maximum_dt=1.0,
        adaptive_dt_growth_factor=None,
    )
    solver.set_water_depth(np.array([[0.001]]))
    solver.step(1.0, fixed_dt=1.0)
    assert solver.cumulative_infiltration_m[0, 0] <= 0.001 + 1e-12
    assert solver.get_water_depth()[0, 0] >= 0.0
    assert abs(compute_diagnostics(solver)["mass_balance_residual"]) < 1e-10
