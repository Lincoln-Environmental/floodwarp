"""The captured CPU loop must make exactly the same hydraulic decisions."""

import numpy as np
import pytest

from floodwarp.solver_factory import create_overland_solver
from validation.hancock_channel import channel, fingerprint


def _model(method, mode):
    y, x = np.indices((13, 99))
    solver = create_overland_solver(
        solver_method=method, device="cpu", nx=99, ny=13, dx=1.25, dy=2.5,
        active_mask=(y != 7) | (x < 40), bed_elevation=50.0 - 0.002 * x,
        manning_n=0.035, explicit_maximum_dt=1.0, execution_mode=mode,
    )
    solver.set_water_depth(depth=np.where(x < 14, 1.2, 0.0))
    solver.set_momentum(hu=np.where(x < 14, 0.2, 0.0), hv=0.0)
    solver.set_rainfall_hyetograph(times_s=[0.0, 0.53, 0.96], rates_m_s=[0.0, 8e-5, 0.0])
    solver.set_rainfall_spatial_multiplier(multiplier=np.where(x > 72, 1.0, 0.0))
    solver.set_exponential_infiltration(f0=3e-6, fd=0.01, conductivity=5e-7)
    return solver


@pytest.mark.parametrize("method,mode", [
    ("fv1", "dense"), ("fv1", "sparse"), ("fv2", "dense"), ("fv1_muscl_euler", "dense"),
    ("hancock", "dense"), ("hancock", "tiles"), ("hancock", "hybrid"),
])
def test_cpu_replay_rain_retry_and_restart(method, mode):
    host = _model(method, "dense")
    replay = _model(method, mode)
    for end in (0.69, 1.2, 1.8):
        a = host.run_device_loop(duration=end - host.time)
        b = replay.run_device_loop(duration=end - replay.time, use_cpu_graph=True)
        assert b["cpu_graph"] and not b["cuda_graph"] and b["host_state_syncs"] == 1
        for key in ("steps", "time_s", "dt_min_s", "dt_max_s", "dt_rms_s", "rejected_cfl_trials"):
            assert a.get(key) == b.get(key)
        if end == 0.69 and method == "hancock":
            assert b["rejected_cfl_trials"] > 0
        expected, actual = host.capture_state(), replay.capture_state()
        np.testing.assert_array_equal(actual["control"], expected["control"])
        for name in expected["arrays"]:
            np.testing.assert_array_equal(actual["arrays"][name], expected["arrays"][name], err_msg=name)
        if method == "hancock":
            np.testing.assert_array_equal(replay.predictor_fallback_cells(), host.predictor_fallback_cells())
        if end == 0.69:
            replay = _model(method, mode)
            replay.restore_state(state=actual)


@pytest.mark.parametrize("compact", [True, False])
def test_cpu_raster_order_padding_and_return_to_tiles(compact):
    # Leave the final partial tile column dry. The first and last trials use
    # different schedules, including the mandatory sweep of released tiles.
    options = dict(nx=353, ny=19, device="cpu", compact_step=compact)
    host, tiled = (channel(mode=mode, **options)[0] for mode in ("dense", "tiles"))
    y, x = np.indices((19, 353))
    for solver in (host, tiled):
        solver.set_source_rates(infil=np.where(abs(y - 9) < 2, 0.0, 1e-4))
        solver.set_rainfall_spatial_multiplier(multiplier=(x < 325).astype(float))
    for rain in (1e-5, 0.0):
        for solver in (host, tiled):
            solver.set_uniform_rainfall_rate(rainfall_rate=rain)
        host.run_device_loop(duration=4.0)
        tiled.run_device_loop(duration=4.0, use_cpu_graph=True)
        assert fingerprint(host) == fingerprint(tiled)
        assert (tiled._tiles.count.numpy()[0] < 0) == bool(rain)


def test_cpu_replay_rejects_callbacks_and_honours_step_budget():
    solver = _model("hancock", "tiles")
    with pytest.raises(ValueError, match="callbacks"):
        solver.run_device_loop(duration=2.0, use_cpu_graph=True, on_accepted_step=lambda *args: None)
    with pytest.raises(ValueError, match="CPU graph"):
        solver.run_device_loop(duration=2.0, use_cpu_graph=True, use_cuda_graph=True)
    assert solver.time == 0.0
    with pytest.raises(ArithmeticError, match="budget"):
        solver.run_device_loop(duration=2.0, use_cpu_graph=True, max_steps=1)
    assert solver.steps == 1 and 0.0 < solver.time < 2.0


def test_single_graph_through_three_rain_pulses_and_recovery():
    # Exercise wetting and tile release without a host intervention or restart.
    expected = None
    for mode in ("dense", "tiles", "hybrid"):
        solver, _ = channel(nx=129, ny=51, mode=mode, device="cpu", period_s=60.)
        stats = solver.run_device_loop(duration=240., use_cpu_graph=mode != "dense")
        budget = solver.cumulative_accounting()
        assert abs(budget["residual"]) < 1e-8
        assert budget["rain"] == pytest.approx(849.7875, rel=1e-12)
        state = (stats["steps"], stats["rejected_cfl_trials"], fingerprint(solver))
        if expected is None:
            expected = state
        assert state == expected
