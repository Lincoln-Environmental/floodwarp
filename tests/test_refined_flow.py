"""Analytical hydraulic and accepted-transport checks on asymmetric axes."""

import numpy as np
from examples.refined_flow import run
from floodwarp import create_overland_solver
from floodwarp.diagnostics import compute_diagnostics

DX = np.array([0.9, 0.65, 0.5, 0.7, 0.95, 1.2])
DY = np.array([0.8, 1.0, 1.3])
AREA = np.outer(DY, DX)


def solver(method, device, bed=0.0, **options):
    s = create_overland_solver(
        nx=len(DX),
        ny=len(DY),
        dx=DX,
        dy=DY,
        device=device,
        explicit_minimum_dt=0.0,
        explicit_maximum_dt=0.02,
        solver_method=method,
        active_mask=np.ones(AREA.shape, bool),
        manning_n=0.0,
        bed_elevation=bed,
        **options,
    )
    s.set_water_depth(depth=0.4 - bed)
    return s


def test_dry_break(device):
    method = 'hancock'
    coarse, fine = [run(n, method, device) for n in (80, 160)]
    assert fine["mean_error_m"] < coarse["mean_error_m"] < 0.035
    assert fine["min_depth_m"] >= 0.0
    assert abs(fine["volume_defect_m3"]) < 1.0e-11


def test_midpoint_water_and_mass(device):
    method = 'fv2'
    s = solver(method, device)
    s.set_water_depth(depth=0.4 + np.arange(AREA.size).reshape(AREA.shape) * 0.001)
    s.set_momentum(hu=0.025, hv=-0.01)
    s.set_source_rates(rain=0.003, infil=0.001)
    tracer = s.create_solute_transport(2.0, backend="warp", device=device)
    accepted = s.advance_transport(tracer, fixed_dt=0.01, injection_concentration=2.0)
    step = accepted.receipt.to_host()
    defect = AREA * (
        step.water_depth_end - step.water_depth_start - step.injection_depth + step.extraction_depth
    )
    defect += np.diff(step.qx_volume, axis=1) + np.diff(step.qy_volume, axis=0)
    np.testing.assert_allclose(defect, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(tracer.snapshot()["concentration"], 2.0, atol=1.0e-12, rtol=0.0)
    assert abs(accepted.transport.budget.mass_error) < 1.0e-12


def test_sediment_crosses_graded_faces_at_uniform_concentration(device):
    s = solver("hancock", device)
    s.set_momentum(hu=0.04, hv=0.0)
    types = np.zeros((len(DY), len(DX) + 1), np.int32)
    types[:, [0, -1]] = 3
    s.set_boundary_type_qx(boundary_type=types)
    s.set_boundary_stage_qx(stage=np.full(types.shape, 0.4))
    kw = dict(backend="warp", device=device)
    t = s.create_sediment_transport(2.0, settling_velocity=0.0, **kw)
    step = s.advance_sediment(
        t, fixed_dt=0.01, bed_shear_stress=0.0, inflow_concentrations={"xmin": 2.0, "xmax": 2.0}
    )
    np.testing.assert_allclose(t.snapshot()["concentration"], 2.0, atol=1.0e-12)
    np.testing.assert_allclose(
        step.receipt.to_host().qx_volume,
        np.broadcast_to(DY[:, None] * 0.0004, types.shape),
        atol=1.0e-15,
        rtol=0.0,
    )


def test_local_inertia(device, monkeypatch):
    reduced = '1'
    monkeypatch.setenv("OVERLANDER_REDUCE_MASS", reduced)
    bed = 0.003 * np.sin(np.arange(AREA.size)).reshape(AREA.shape)
    rain = 0.001 * (1.0 + bed)
    s = create_overland_solver(
        nx=len(DX),
        ny=len(DY),
        dx=DX,
        dy=DY,
        device=device,
        explicit_minimum_dt=1.0e-6,
        explicit_maximum_dt=0.01,
        solver_method="li",
        active_mask=np.ones(AREA.shape, bool),
        manning_n=np.full_like(bed, 0.03),
        bed_elevation=bed,
        track_cumulative_face_volumes=True,
    )
    s.set_water_depth(0.1 - bed)
    s.set_source_rates(rain=rain)
    s.run_device_loop(duration=0.03)
    ledger = s.cumulative_accounting()
    assert abs(compute_diagnostics(s)["mass_balance_residual"]) < 1.0e-13
    np.testing.assert_allclose(ledger["rain"], np.sum(0.03 * AREA * rain), atol=1.0e-14, rtol=0.0)
    volumes = s.get_cumulative_face_volumes()
    defect = AREA * (s.get_water_depth() + bed - 0.1 - 0.03 * rain)
    defect += np.diff(volumes["cumulative_net_qx_volume_m3"], axis=1)
    defect += np.diff(volumes["cumulative_net_qy_volume_m3"], axis=0)
    np.testing.assert_allclose(defect, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(s.initial_volume, np.sum(AREA * (0.1 - bed)), atol=1.0e-14)


def test_cosine_dispersion(device):
    from examples.refined_flow import dispersion_error

    coarse, middle, fine = [dispersion_error(n, device) for n in (12, 24, 48)]
    assert coarse > 3.5 * middle and middle > 3.5 * fine
    assert fine < 3.2e-7
