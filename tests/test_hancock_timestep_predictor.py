"""Geometric Hancock proposals must not change the trial acceptance rules."""

import numpy as np
import pytest
import warp as wp

from floodwarp import fv2_kernels
from floodwarp.solver_factory import create_overland_solver
from validation.hancock_channel import fingerprint


DEVICES = ("cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable",
)))


@pytest.mark.parametrize("device", DEVICES)
def test_proposal_damps_large_swings_and_retries_without_advancing(device):
    # A geometric retry can exceed the rejected trial's bound. It must
    # still re-run the entire predictor and face calculation before acceptance.
    cases = (
        (4., 0.25, 1, 0.90),
        (0.25, 4., 1, 0.95),
        (1., 1.125, 1, 0.95 * 1.125),
        (1., 1., 1, 0.95),
        (4., 0.25, 0, 0.95 * 0.25),
    )
    for dt, bound, geometric, expected in cases:
        initial = np.zeros(fv2_kernels.LEGACY_CONTROL_SIZE)
        initial[0:5] = [2., 12., dt, 7., np.inf]
        initial[13] = 100.
        initial[17] = bound
        ctrl = wp.array(initial, dtype=wp.float64, device=device, copy=True)
        proposal = wp.zeros(1, dtype=wp.float64, device=device)
        condition = wp.zeros(1, dtype=wp.int32, device=device)
        histogram = wp.zeros(64, dtype=wp.int64, device=device)
        wp.launch(fv2_kernels.finish, dim=1, device=device,
                  inputs=[ctrl, proposal, condition, histogram, geometric])
        accepted = int(dt <= bound)
        result = ctrl.numpy()
        assert proposal.numpy()[0] == pytest.approx(expected, rel=1.e-14, abs=0.)
        assert result[0] == 2. + accepted * dt
        assert result[3] == 7. + accepted
        assert result[16] == 1 - accepted
        assert histogram.numpy().sum() == accepted
        assert condition.numpy()[0] == 1


def make_solver(*, device, mode, **options):
    y, x = np.indices((13, 97))
    solver = create_overland_solver(
        solver_method="hancock", nx=97, ny=13, dx=1.25, dy=2.5,
        bed_elevation=50. - 0.002 * x, active_mask=(y != 7) | (x < 40),
        manning_n=0.035, device=device, execution_mode=mode, **options,
    )
    solver.set_water_depth(depth=np.where(x < 14, 1.2, 0.))
    solver.set_rainfall_hyetograph(times_s=[0., 0.53, 0.96], rates_m_s=[0., 8.e-5, 0.])
    solver.set_exponential_infiltration(f0=3.e-6, fd=0.01, conductivity=5.e-7)
    return solver


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ("legacy", "directional"))
def test_geometric_dense_and_hybrid_match_through_rain_retries_and_restart(device, policy):
    options = dict(device=device, timestep_predictor="geometric", cfl_policy=policy)
    dense = make_solver(mode="dense", **options)
    hybrid = make_solver(mode="hybrid", **options)
    for end in (0.69, 1.2, 1.8):
        left = dense.run_device_loop(duration=end - dense.time)
        right = hybrid.run_device_loop(duration=end - hybrid.time)
        assert dense.time == hybrid.time == end
        assert left["rejected_cfl_trials"] == right["rejected_cfl_trials"]
        assert fingerprint(dense) == fingerprint(hybrid)
        if end == 0.69:
            assert left["rejected_cfl_trials"] > 0
            assert dense.numerical_configuration()["timestep_predictor"] == "geometric"
            hybrid = make_solver(mode="hybrid", **options)
            hybrid.restore_state(state=dense.capture_state())
    budget = dense.cumulative_accounting()
    assert budget["rain"] == pytest.approx(0.5 * 0.96 * 8.e-5 * (97 * 12 + 40) * 1.25 * 2.5)
    assert abs(budget["residual"]) < 1.e-9


def test_historical_checkpoints_keep_legacy_prediction():
    settings = dict(mode="dense", device="cpu")
    default = make_solver(**settings)
    legacy = make_solver(**settings, timestep_predictor="legacy")
    geometric = make_solver(**settings, timestep_predictor="geometric")
    assert "timestep_predictor" not in default.numerical_configuration()
    default.run_device_loop(duration=0.69)
    legacy.restore_state(state=default.capture_state())
    for solver in (default, legacy):
        solver.run_device_loop(duration=0.51)
    assert fingerprint(default) == fingerprint(legacy)
    with pytest.raises(ValueError, match="configuration"):
        geometric.restore_state(state=default.capture_state())
    with pytest.raises(ValueError, match="configuration"):
        default.restore_state(state=geometric.capture_state())
    with pytest.raises(ValueError, match="timestep_predictor"):
        make_solver(**settings, timestep_predictor="unknown")
