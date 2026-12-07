"""Complete replay remains exact while compatible graph allocations survive."""
import os

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver


def configured_surface(*, device, execution):
    if device.startswith('cuda'):
        if os.environ.get('OVERLANDER_TEST_FULL_SWE_CUDA') != '1' or not wp.get_cuda_devices():
            pytest.skip('explicit CUDA qualification is disabled or unavailable')
    shape = (33, 35)
    bed = np.zeros(shape=shape)
    active = np.ones(shape=shape, dtype=bool)
    active[15:18, 15:18] = False
    depth = np.zeros(shape=shape)
    depth[2:8, 3:9] = .02
    rain = np.zeros(shape=shape)
    rain[24:27, 25:28] = .001
    solver = FullSWESolver(ny=shape[0], nx=shape[1], dx=1., dy=1., bed_elevation=bed,
        manning_n=.03, active_mask=active, maximum_dt=.01, device=device, execution_mode=execution)
    solver.set_water_depth(depth=depth)
    solver.set_momentum(hu=.1*depth, hv=-.05*depth)
    solver.set_source_rates(rain=rain, infil=.0002)
    solver.set_rainfall_hyetograph(times_s=np.array([0., .02, .05, 1.]),
        rates_m_s=np.array([0., .0001, 0., 0.]))
    return solver


def assert_same_snapshot(*, actual, expected):
    for name in ('time', 'steps', 'initial_volume', 'configuration'):
        assert actual[name] == expected[name]
    for name in ('rain_times', 'rain_rates', 'control'):
        np.testing.assert_array_equal(actual=actual[name], desired=expected[name])
    assert actual['arrays'].keys() == expected['arrays'].keys()
    for name in expected['arrays']:
        np.testing.assert_array_equal(actual=actual['arrays'][name], desired=expected['arrays'][name], err_msg=name)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_compatible_replay_keeps_graph_and_all_physical_arrays_exact(device, execution):
    solver = configured_surface(device=device, execution=execution)
    solver.run_device_loop(duration=.01)
    checkpoint = solver.capture_state()
    graph = solver._graph
    solver.run_device_loop(duration=.05)
    expected = solver.capture_state()
    solver.restore_state(state=checkpoint, reuse_graph_if_compatible=True)
    assert solver._graph is graph
    assert_same_snapshot(actual=solver.capture_state(), expected=checkpoint)
    result = solver.run_device_loop(duration=.05)
    assert result['graph_capture_seconds'] == 0.
    assert_same_snapshot(actual=solver.capture_state(), expected=expected)
    assert abs(solver.cumulative_accounting()['residual']) < 1.e-12


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_changed_hyetograph_falls_back_and_default_restore_still_invalidates(device, execution):
    solver = configured_surface(device=device, execution=execution)
    solver.run_device_loop(duration=.01)
    checkpoint = solver.capture_state()
    solver.run_device_loop(duration=.05)
    expected = solver.capture_state()
    solver.set_rainfall_hyetograph(times_s=np.array([0., 1.]), rates_m_s=np.array([.001, .001]))
    solver.run_device_loop(duration=.01)
    solver.restore_state(state=checkpoint, reuse_graph_if_compatible=True)
    assert solver._graph is None
    solver.run_device_loop(duration=.05)
    assert_same_snapshot(actual=solver.capture_state(), expected=expected)
    solver.restore_state(state=checkpoint)
    assert solver._graph is None


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_physical_identity_guard_remains_mandatory(device):
    solver = configured_surface(device=device, execution='sparse')
    solver.run_device_loop(duration=.01)
    checkpoint = solver.capture_state()
    checkpoint['arrays']['bed'][0] += 1.
    with pytest.raises(ValueError, match='physical input mismatch'):
        solver.restore_state(state=checkpoint, reuse_graph_if_compatible=True)


def test_interval_replay_restores_device_arrays_and_keeps_hyetograph():
    solver = configured_surface(device='cpu', execution='dense')
    solver.enable_compensated_water()
    solver.run_device_loop(duration=.01)
    checkpoint = solver.capture_state()
    workspace, forcing = solver.capture_interval_state()
    np.testing.assert_array_equal(forcing['rain_times'], solver.rainfall_event_times_s)
    solver.set_source_rates(rain=.002, infil=.0001)
    solver.run_device_loop(duration=.05)
    trial = solver.capture_state()
    solver.restore_interval_state(workspace=workspace)
    assert_same_snapshot(actual=solver.capture_state(), expected=checkpoint)
    solver.set_source_rates(rain=.002, infil=.0001)
    solver.run_device_loop(duration=.05)
    assert_same_snapshot(actual=solver.capture_state(), expected=trial)
