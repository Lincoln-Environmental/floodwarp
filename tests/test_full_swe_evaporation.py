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
    model.restore_state(state=checkpoint)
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


@pytest.mark.parametrize("execution", ["dense", "sparse"])
def test_evaporation_gradient_and_replay(execution):
    from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

    shape = 5, 8
    cells = np.arange(np.prod(shape))
    rng = np.random.default_rng(632)
    bed = rng.uniform(.002, .005, shape)
    depth = rng.uniform(.1, .18, shape)
    rate = rng.uniform(.01, .03, shape)
    rain = rng.uniform(.001, .004, shape)
    rate[2, 3] = 24.
    momentum = rng.normal(0., .012, (*shape, 2))
    dq = rng.normal(0., .012, (*shape, 3))
    drate = rng.normal(0., .005, shape)
    drain = rng.normal(0., .001, shape)

    def build(delta):
        solver = FullSWESolver(ny=shape[0], nx=shape[1], dx=1.2, dy=1.4, maximum_dt=.018,
                               bed_elevation=bed, manning_n=.03, active_mask=np.ones(shape),
                               device="cpu", surface_evaporation=True, execution_mode=execution,
                               align_step_clock=(execution == "dense"))
        solver.set_water_depth(depth=depth+delta*dq[:, :, 0])
        velocity = momentum+delta*dq[:, :, 1:]
        solver.set_momentum(hu=velocity[:, :, 0], hv=velocity[:, :, 1])
        solver.set_source_rates(rain=rain+delta*drain, infil=.0001)
        solver.set_evaporation_rate(rate_m_s=rate+delta*drate)
        return solver

    def forward(delta):
        solver = build(delta)
        solver.run_device_loop(duration=.06)
        loss = solver.cumulative_evaporation_m().ravel()
        solver.run_device_loop(duration=.055)
        assert abs(solver.cumulative_accounting()["residual"]) < 2.e-14
        return np.concatenate([loss, solver.cumulative_evaporation_m().ravel(),
                               solver.get_water_depth().ravel(), solver.get_momentum()[0].ravel()])

    rows = [Observation(.06, cells, "evaporation_sum"), Observation(.115, cells, "evaporation_sum"),
            Observation(.115, cells), Observation(.115, cells, component=1)]
    path = HydraulicLinearization(build(0.), rows, device_loop=True, checkpoint_budget=2)
    np.testing.assert_allclose(path.predictions, forward(0.), rtol=0., atol=1.e-15)
    np.testing.assert_array_equal(path.replay(), path.predictions)
    v = dict(q=dq.reshape(-1, 3), rain=drain.ravel(), evaporation=drate.ravel())
    tangent = path.jvp(v)
    w = rng.normal(size=tangent.size)
    g = path.vjp(w, fields=v)
    np.testing.assert_allclose(tangent @ w, sum(np.vdot(v[k], g[k]) for k in v), rtol=1.e-11, atol=1.e-13)
    for eps in (1.e-4, 2.e-5):
        reference = (forward(eps)-forward(-eps))/(2.*eps)
        error = np.linalg.norm(reference-tangent)/np.linalg.norm(reference)
        print(execution, eps, error)
        assert error < 1.e-7


def test_physical_balance_and_device_rollback():
    from floodwarp.inputs import terrain_from_array
    from floodwarp.model import advance, create_model, diagnostics

    terrain = terrain_from_array(elevation=np.zeros((3, 4)), dx=3., dy=4.,
                                 row_order="south_to_north", vertical_datum="test")
    model = create_model(terrain=terrain, solver_method="fv1", device="cpu",
                         initial_depth=.008, surface_evaporation=True, explicit_maximum_dt=.02)
    solver = model.solver
    solver.set_evaporation_rate(rate_m_s=.02)
    checkpoint = solver.capture_device_state()
    advance(model=model, end_time=.3)
    report = diagnostics(model=model)
    np.testing.assert_allclose(report["evaporation"], .3*.02*144., rtol=1.e-14)
    assert abs(report["residual_m3"]) < 1.e-14
    solver.restore_device_state(state=checkpoint)
    np.testing.assert_array_equal(solver.cumulative_evaporation_m(), 0.)
    advance(model=model, end_time=.3)
    assert diagnostics(model=model)["residual_m3"] == report["residual_m3"]
    with pytest.raises(ValueError, match="evaporation"):
        solver.transport_state_device()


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
