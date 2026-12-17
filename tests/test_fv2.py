"""Second-order shallow water stages, rejection, restart and moving flow regimes."""

import numpy as np
import pytest
import warp as wp
from floodwarp.fv2_reference import reference_step
from floodwarp.fv2_solver import FV2Solver
from floodwarp.solver_factory import create_overland_solver
from validation.fv2_jump_review import trial
from validation.fv2_macdonald_manning import exact_fields


@pytest.mark.parametrize(
    "method, integration",
    (
        ("fv2", "rk2"),
        ("fv1_hancock", "hancock"),
        ("fv1_hancock", "hancock_low_froude"),
        ("fv1_muscl_euler", "euler"),
    ),
)
def test_fv2_oracle_and_restart(device, tmp_path, method, integration):
    limiter = 'adaptive'
    rng = np.random.default_rng(seed=4312)
    shape = (8, 15)
    z = rng.uniform(-0.2, 0.2, shape)
    h = rng.uniform(0.1, 1.1, shape)
    h[3:5, 4:8] = 0.0
    q = np.stack((h, 0.5 * h, -0.3 * h), axis=-1)
    rain = rng.uniform(0.0, 0.02, shape)
    n = rng.uniform(0.01, 0.04, shape)
    args = dict(
        solver_method=method,
        flux_scheme="low_froude_hll" if integration == "hancock_low_froude" else "contact_hll",
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=2.0,
        bed_elevation=z,
        manning_n=n,
        active_mask=np.ones(shape, bool),
        limiter=limiter,
        explicit_minimum_dt=0.0,
        explicit_maximum_dt=0.01,
        device=device,
    )
    if method == "fv1_hancock":
        args["manning_precision"] = "fp64"
    s = create_overland_solver(**args)
    s.set_water_depth(depth=h)
    s.set_momentum(hu=q[..., 1], hv=q[..., 2])
    s.set_source_rates(rain=rain, infil=0.004)
    s.set_exponential_infiltration(f0=0.02, fd=0.05, conductivity=0.001)
    s.run_device_loop(duration=0.01)
    oracle, soil = reference_step(
        q=q,
        z=z,
        integration="hancock" if method == "fv1_hancock" else integration,
        flux_scheme=args["flux_scheme"],
        soil=np.zeros(shape),
        rain_start=rain,
        rain_end=rain,
        infil=0.004,
        f0=0.02,
        fd=0.05,
        conductivity=0.001,
        manning=n,
        dt=0.01,
        dx=1.0,
        dy=2.0,
        gravity=9.81,
        dry=0.0001,
        limiter=limiter,
    )
    np.testing.assert_allclose(s.get_conservative_state(), oracle, rtol=2.0e-13, atol=2.0e-14)
    np.testing.assert_allclose(s.cumulative_infiltration_m(), soil, rtol=2.0e-13, atol=2.0e-14)
    p = tmp_path / "fv2.npz"
    s.save_checkpoint(path=p)
    other = create_overland_solver(execution_mode="sparse", **args)
    other.load_checkpoint(path=p)
    diag = other.track_reconstruction(depth_edges=(0.001, 0.01, 0.1, 1.0)) if method == "fv2" else None
    for solver in (s, other):
        solver.run_device_loop(duration=0.2)
        assert solver.get_water_depth().min() >= 0.0
        assert abs(solver.cumulative_accounting()["residual"]) < 2.0e-12
    np.testing.assert_array_equal(s.get_conservative_state(), other.get_conservative_state())
    np.testing.assert_array_equal(s.get_max_water_depth(), other.get_max_water_depth())
    if diag is not None:
        assert np.asarray(diag.summary()["bands"])[:, :, 1].sum() > 0.0
    for a in ("qx", "qy"):
        np.testing.assert_array_equal(
            s.get_cumulative_face_volumes()[a], other.get_cumulative_face_volumes()[a]
        )
    other.track_reconstruction(depth_edges=None)
    assert other._end is other._stage
    for solver in (s, other):
        solver.run_device_loop(duration=0.03)
    np.testing.assert_array_equal(s.get_conservative_state(), other.get_conservative_state())
    with pytest.raises(ValueError, match="configuration"):
        create_overland_solver(**dict(args, limiter=('minmod'))).load_checkpoint(path=p)


def test_fv2_varying_stage_uses_both_stage_times_and_checks_identity(tmp_path):
    opts = dict(
        ny=3,
        nx=10,
        dy=4.0,
        dx=4.0,
        bed_elevation=0.0,
        active_mask=np.ones((3, 10), bool),
        manning_n=0.0,
        device="cpu",
        maximum_dt=0.04,
    )

    def create(*, varying, cap):
        s = FV2Solver(**dict(opts, maximum_dt=cap))
        s.set_water_depth(depth=1.0)
        types = np.zeros((3, 11), np.int32)
        types[:, 0] = 3
        s.set_boundary_type_qx(boundary_type=types)
        s.set_boundary_stage_qx(stage=np.ones_like(types, float))
        if varying:
            s.set_stage_series(axis="x", series=([0.0, 0.07, 0.2], [1.0, 1.03, 1.1]))
        return s

    fine = create(varying=True, cap=0.000625)
    fine.run_device_loop(duration=0.2)
    errors = []
    for cap in (0.04, 0.02, 0.01):
        s = create(varying=True, cap=cap)
        s.run_device_loop(duration=0.2)
        errors.append(np.linalg.norm(s.get_conservative_state() - fine.get_conservative_state()))
        assert abs(s.cumulative_accounting()["residual"]) < 1.0e-12
    assert errors[-1] < 0.14 * errors[0]
    path = tmp_path / "stage.npz"
    s.save_checkpoint(path=path)
    with pytest.raises(ValueError, match="configuration"):
        create(varying=False, cap=0.01).load_checkpoint(path=path)


def test_failed_fv2_trial_keeps_last_accepted_physical_state():
    s = FV2Solver(
        ny=4,
        nx=4,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.03,
        active_mask=np.ones((4, 4), bool),
        device="cpu",
        minimum_dt=0.2,
        maximum_dt=1.0,
    )
    s.set_water_depth(depth=3.0)
    before = s.get_conservative_state()
    with pytest.raises(ArithmeticError):
        s.run_device_loop(duration=0.5)
    np.testing.assert_array_equal(s.get_conservative_state(), before)
    assert s.time == s.steps == 0


def test_fv2_retry_has_one_accepted_step_on_host_and_device():
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    options = dict(
        ny=4,
        nx=5,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((4, 5), dtype=bool),
        maximum_dt=1.0,
        device=device,
    )
    # The first trial exceeds reconstructed CFL. Observe the accepted dt and run
    # to that exact time on a fresh host-stepped solver with a single-step budget.
    baseline = FV2Solver(**options)
    baseline.set_water_depth(depth=2.0)
    dt = baseline.step(fixed_dt=1.0)
    assert 0.0 < dt < 1.0
    host = FV2Solver(**options)
    host.set_water_depth(depth=2.0)
    stats = host.run_device_loop(duration=dt, max_steps=1, use_cuda_graph=False)
    assert stats["steps"] == stats["host_state_syncs"] == 1
    np.testing.assert_array_equal(host.get_conservative_state(), baseline.get_conservative_state())

    rejected = FV2Solver(**options)
    rejected.set_water_depth(depth=2.0)
    with pytest.raises(ArithmeticError, match="step budget"):
        rejected.run_device_loop(duration=1.0, max_steps=1, use_cuda_graph=False)
    assert rejected.steps == 1 and rejected.time == dt


def test_macdonald_steady_momentum_balance():
    x = np.linspace(-250.0, 250.0, 2001)
    q = 0.5
    n = 0.025
    g = 9.81
    h0 = 0.5
    decay = 0.001
    z, h, _ = exact_fields(x=x, depth_at_zero=h0, decay=decay, discharge=q, manning=n, gravity=g)
    lhs = np.gradient(q * q / h + 0.5 * g * h * h, x, edge_order=2)
    rhs = -g * h * np.gradient(z, x, edge_order=2) - g * n * n * q * abs(q) / h ** (7.0 / 3.0)
    np.testing.assert_allclose(lhs[5:-5], rhs[5:-5], rtol=0.002, atol=2.0e-7)


def test_transcritical_discharge_refines():
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    common = dict(
        method="adaptive",
        axis="x",
        case="transcritical_jump",
        jump=22.5,
        cap_ratio=1 / 160,
        duration=20.0,
        interval=1.0,
        device="cuda:0",
    )
    coarse = trial(dx=5.0, **common)
    fine = trial(dx=2.5, **common)
    assert fine["q_rmse"] < coarse["q_rmse"] < 0.01
    assert abs(fine["balance"]["residual"]) < 1e-7
