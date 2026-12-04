"""Analytical source accounting and full FV1 replay for optional evaporation."""
import os

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv1_evaporation import evaporate


def surface(*, device, execution, enabled=True, shape=(3, 4), align_step_clock=False):
    if device.startswith('cuda'):
        if os.environ.get('OVERLANDER_TEST_FULL_SWE_CUDA') != '1' or not wp.get_cuda_devices():
            pytest.skip('explicit CUDA qualification disabled or unavailable')
    return FullSWESolver(ny=shape[0], nx=shape[1], dx=100., dy=100.,
        bed_elevation=np.zeros(shape=shape), manning_n=0.,
        active_mask=np.ones(shape=shape, dtype=bool), maximum_dt=.01,
        device=device, execution_mode=execution, surface_evaporation=enabled, align_step_clock=align_step_clock)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
@pytest.mark.parametrize('duration', [.2, 1.2])
def test_closed_reservoir_exact_decline_and_finite_supply(device, execution, duration):
    model = surface(device=device, execution=execution)
    model.set_water_depth(depth=.01)
    model.set_evaporation_rate(rate_m_s=.01)
    model.run_device_loop(duration=duration)
    expected = max(.01-.01*duration, 0.)
    np.testing.assert_allclose(actual=model.get_water_depth(), desired=expected, atol=2.e-16, rtol=0.)
    np.testing.assert_allclose(actual=model.cumulative_evaporation_m(), desired=.01-expected, atol=2.e-16, rtol=0.)
    account = model.cumulative_accounting()
    assert account['infiltration'] == 0.
    assert account['rain'] == 0.
    assert abs(account['residual']) < 1.e-9


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_competing_sources_have_separate_exact_ledgers(device, execution):
    model = surface(device=device, execution=execution)
    model.set_source_rates(rain=.003, infil=.001)
    model.set_evaporation_rate(rate_m_s=.004)
    model.run_device_loop(duration=.1)
    np.testing.assert_allclose(actual=model.get_water_depth(), desired=0., atol=1.e-18)
    np.testing.assert_allclose(actual=model.cumulative_infiltration_m(), desired=.0001, atol=1.e-18)
    np.testing.assert_allclose(actual=model.cumulative_evaporation_m(), desired=.0002, atol=1.e-18)
    assert abs(model.cumulative_accounting()['residual']) < 1.e-11


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_source_momentum_and_inactive_mask_match_analytical_fraction(device):
    model = surface(device=device, execution='dense')
    original = np.array([[.1, .2, -.3], [.001, -.002, .003], [0., 0., 0.], [.2, .1, .4]])
    state = wp.array(data=original, dtype=wp.vec3d, device=model.device)
    active = wp.array(data=np.array([1, 1, 1, 0]), dtype=wp.int32, device=model.device)
    demand = wp.array(data=np.full(4, .02), dtype=wp.float64, device=model.device)
    loss = wp.zeros(shape=4, dtype=wp.float64, device=model.device)
    control = np.zeros(15)
    control[2] = 1.
    model.ctrl.assign(src=control)
    wp.launch(kernel=evaporate, dim=4, inputs=[state, active, demand, loss, model.ctrl], device=model.device)
    expected = original.copy()
    expected[0] *= .8
    expected[1:3] = 0.
    np.testing.assert_allclose(actual=state.numpy(), desired=expected, atol=1.e-16, rtol=0.)
    np.testing.assert_allclose(actual=loss.numpy(), desired=[.02, .001, 0., 0.], atol=1.e-18)
    state.assign(src=original)
    loss.zero_()
    control[7] = -1.
    model.ctrl.assign(src=control)
    wp.launch(kernel=evaporate, dim=4, inputs=[state, active, demand, loss, model.ctrl], device=model.device)
    np.testing.assert_array_equal(actual=state.numpy(), desired=original)
    np.testing.assert_array_equal(actual=loss.numpy(), desired=0.)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_enabled_checkpoint_and_graph_replay_are_exact(device, execution):
    model = surface(device=device, execution=execution, shape=(19, 20))
    depth = np.zeros(shape=(19, 20))
    depth[2:6, 3:7] = .01
    model.set_water_depth(depth=depth)
    model.set_evaporation_rate(rate_m_s=.001)
    model.run_device_loop(duration=.02)
    checkpoint = model.capture_state()
    model.run_device_loop(duration=.03)
    expected = model.capture_state()
    model.set_evaporation_rate(rate_m_s=.1)
    model.run_device_loop(duration=.01)
    model.restore_state(state=checkpoint, reuse_graph_if_compatible=True)
    model.run_device_loop(duration=.03)
    actual = model.capture_state()
    assert actual['configuration'] == expected['configuration']
    for name in expected['arrays']:
        np.testing.assert_array_equal(actual=actual['arrays'][name], desired=expected['arrays'][name], err_msg=name)
    np.testing.assert_array_equal(actual=actual['control'], desired=expected['control'])
    assert actual['time'] == expected['time']
    assert actual['steps'] == expected['steps']


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_zero_demand_retains_default_physical_trajectory(device, execution):
    baseline = surface(device=device, execution=execution, enabled=False)
    enabled = surface(device=device, execution=execution)
    for model in (baseline, enabled):
        model.set_water_depth(depth=.01)
        model.set_source_rates(rain=.001, infil=.002)
        model.run_device_loop(duration=.1)
    old, new = baseline.capture_state(), enabled.capture_state()
    assert 'surface_evaporation' not in old['configuration']
    assert 'evaporation' not in old['arrays']
    for name in old['arrays']:
        np.testing.assert_array_equal(actual=new['arrays'][name], desired=old['arrays'][name], err_msg=name)
    with pytest.raises(ValueError, match='configuration'):
        baseline.restore_state(state=new)


def test_demand_validation():
    model = surface(device='cpu', execution='dense')
    for invalid in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match='finite'):
            model.set_evaporation_rate(rate_m_s=invalid)
    disabled = surface(device='cpu', execution='dense', enabled=False)
    with pytest.raises(ValueError, match='surface_evaporation=True'):
        disabled.set_evaporation_rate(rate_m_s=0.)


@pytest.mark.parametrize('options', [dict(flux_scheme='star_hll'), dict(stage_boundary_momentum='characteristic')])
def test_unqualified_source_sensitive_boundary_closures_are_explicitly_excluded(options):
    with pytest.raises(ValueError, match='currently qualifies'):
        FullSWESolver(ny=1, nx=1, dx=1., dy=1., bed_elevation=0., manning_n=0.,
            active_mask=np.ones(shape=(1, 1), dtype=bool), surface_evaporation=True, **options)


def test_disk_restart_preserves_evaporation_and_rejects_negative_ledger(tmp_path):
    model = surface(device='cpu', execution='dense')
    model.set_water_depth(depth=.01)
    model.set_evaporation_rate(rate_m_s=.001)
    model.run_device_loop(duration=.1)
    path = tmp_path/'evaporation.npz'
    model.save_checkpoint(path=path)
    restarted = surface(device='cpu', execution='dense')
    restarted.load_checkpoint(path=path)
    for solver in (model, restarted):
        solver.run_device_loop(duration=.1)
    expected, actual = model.capture_state(), restarted.capture_state()
    for name in expected['arrays']:
        np.testing.assert_array_equal(actual=actual['arrays'][name], desired=expected['arrays'][name], err_msg=name)
    bad = restarted.capture_state()
    bad['arrays']['evaporation_sum'][0] = -.1
    with pytest.raises(ValueError, match='evaporation'):
        restarted.restore_state(state=bad)
    np.testing.assert_array_equal(actual=restarted.q.numpy(), desired=actual['arrays']['q'])


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_late_absolute_clock_integrates_exact_elapsed_evaporation(device):
    model = surface(device=device, execution='dense', align_step_clock=True)
    model.time = 33.*86400.
    model.maximum_dt = .037123
    model.set_water_depth(depth=.01)
    rate = 1.e-6
    duration = 10.
    model.set_evaporation_rate(rate_m_s=rate)
    report = model.run_device_loop(duration=duration)
    expected = duration*rate
    # The sum of positive per-step increments accumulates at most n roundoffs.
    bound = (report['steps']+2)*np.finfo(float).eps*expected
    np.testing.assert_allclose(actual=model.cumulative_evaporation_m(), desired=expected, rtol=0., atol=bound)
    assert model.time == 33.*86400.+duration


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('execution', ['dense', 'sparse'])
def test_subulp_rain_updates_pond_and_all_ledgers_across_restart(device, execution):
    """Sub-ulp timestep increments sum to an exactly representable analytical change."""
    if device.startswith('cuda') and (os.environ.get('OVERLANDER_TEST_FULL_SWE_CUDA') != '1' or not wp.get_cuda_devices()):
        pytest.skip('explicit CUDA qualification disabled or unavailable')
    grid = dict(ny=1, nx=1, dx=250., dy=250., bed_elevation=0., manning_n=0., active_mask=np.ones((1,1), bool),
                device=device, execution_mode=execution, cfl=.4, maximum_dt=1., align_step_clock=True,
                surface_evaporation=True, compensated_water=True)
    model = FullSWESolver(**grid)
    model.set_water_depth(depth=8.)
    unit = 2.**-54
    model.set_source_rates(rain=7.*unit, infil=2.*unit)
    model.set_evaporation_rate(rate_m_s=unit)
    model.run_device_loop(duration=3.)
    entry = model.capture_state()
    assert np.any(entry['arrays']['water_remainder'])
    model.run_device_loop(duration=61.)
    resumed = FullSWESolver(**grid)
    resumed.restore_state(state=entry)
    resumed.run_device_loop(duration=61.)
    for key, values in model.capture_state()['arrays'].items():
        np.testing.assert_array_equal(actual=resumed.capture_state()['arrays'][key], desired=values)
    assert model.get_water_depth().item() == 8.+64.*4.*unit
    assert model.cumulative_infiltration_m().item() == 64.*2.*unit
    assert model.cumulative_evaporation_m().item() == 64.*unit
