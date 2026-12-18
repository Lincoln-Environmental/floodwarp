"""Surface abstractions must preserve velocity and carry their own ledger."""
import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver


def model(cells=((0, 0), (1, 1)), device="cpu"):
    return FullSWESolver(ny=2, nx=2, dx=[2., 3.], dy=[1., 2.], bed_elevation=0., manning_n=.03,
                         active_mask=np.array([[1, 0], [1, 1]], bool), device=device, intake_cells=cells)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_intake_debit_momentum_ledger_and_replay(device, tmp_path):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    solver = model(device=device)
    solver.set_water_depth(depth=[[1., 0.], [.1, .25]])
    solver.set_momentum(hu=2., hv=-1.)
    entry = solver.capture_device_state()
    for _ in range(2):
        solver.restore_device_state(state=entry)
        receipt = solver.withdraw_surface_water(requested_m3=[5., 1.5], min_depth_m=[.25, 0.])
        np.testing.assert_array_equal(receipt["withdrawn_m3"], [1.5, 1.5])
        np.testing.assert_array_equal(receipt["remaining_depth_m"], [.25, 0.])
        q = solver.get_conservative_state()
        np.testing.assert_array_equal(q[0, 0], [.25, .5, -.25])
        np.testing.assert_array_equal(q[1, 1], [0., 0., 0.])
        np.testing.assert_array_equal(q[1, 0], [.1, 2., -1.])
        assert solver.cumulative_accounting()["residual"] == pytest.approx(0., abs=1.e-15)
    path = tmp_path/"intakes.npz"
    solver.save_checkpoint(path=path)
    restored = model(device=device)
    restored.load_checkpoint(path=path)
    assert restored.cumulative_accounting()["abstraction"] == 3.
    assert restored.cumulative_accounting()["infiltration"] == 0.
    with pytest.raises(ValueError, match="checkpoint"):
        restored.set_water_depth(depth=0.)
    with pytest.raises(ValueError, match="Transport"):
        restored.step_with_receipt(remaining_time=1.)
    with pytest.raises(ValueError, match="configuration"):
        model(cells=((1, 1), (0, 0))).load_checkpoint(path=path)


def test_sub_ulp_request_and_dry_intake_cannot_supply_water():
    solver = model()
    solver.set_water_depth(depth=[[100., 0.], [0., 0.]])
    receipt = solver.withdraw_surface_water(requested_m3=[1.e-18, 3.], min_depth_m=[0., .25])
    np.testing.assert_array_equal(receipt["withdrawn_m3"], [0., 0.])
    np.testing.assert_array_equal(receipt["initial_depth_m"], receipt["remaining_depth_m"])
    assert solver.cumulative_accounting()["abstraction"] == 0.


def test_intakes_never_overdraw_or_create_a_depth_below_the_reserve():
    rng = np.random.default_rng(156)
    h = 10.**rng.uniform(-6., 4., 512)
    minimum = h*rng.uniform(0., 1.3, h.size)
    request = h*10.**rng.uniform(-18., 2., h.size)
    solver = FullSWESolver(ny=1, nx=h.size, dx=3.1, dy=1.7, bed_elevation=0., manning_n=.01,
                           active_mask=np.ones((1, h.size), bool), intake_cells=[[0, i] for i in range(h.size)])
    solver.set_water_depth(depth=h)
    actual = solver.withdraw_surface_water(requested_m3=request, min_depth_m=minimum)["withdrawn_m3"]
    after = solver.get_water_depth().ravel()
    assert np.all(after >= np.minimum(h, minimum))
    assert np.all((actual >= 0.) & (actual <= request))
    np.testing.assert_array_equal(actual, (h-after)*(3.1*1.7))
    expected = np.minimum(request, np.maximum(h-minimum, 0.)*(3.1*1.7))
    assert np.all(np.abs(actual-expected) <= 16.*np.spacing(h)*(3.1*1.7))


@pytest.mark.parametrize("bad", [[], [[0, 1]], [[-1, 0]], [[0, 0], [0, 0]], [[1.2, 0]], [[True, 0]]])
def test_invalid_cells(bad):
    with pytest.raises(ValueError, match="intake"):
        model(bad)


@pytest.mark.parametrize("bad", [[np.nan, 0.], [-1., 0.], [0.], [False, True]])
def test_bad_request_is_atomic(bad):
    solver = model()
    solver.set_water_depth(depth=1.)
    for req, floor in ((bad, [0., 0.]), ([.5, .5], bad)):
        with pytest.raises(ValueError):
            solver.withdraw_surface_water(requested_m3=req, min_depth_m=floor)
    assert solver.cumulative_accounting()["abstraction"] == 0.


def metered(*, device="cpu", outlet=2, cap=.05):
    s = FullSWESolver(ny=1, nx=3, dx=1., dy=1., bed_elevation=0., manning_n=.03, device=device,
                      active_mask=np.array([[1, 0, 1]], bool), intake_cells=[(0, 0)], maximum_dt=cap)
    meter = s.configure_intake_distribution(intake_groups=[0], delivery_cells=[[0, outlet]], delivery_groups=[0])
    return s, meter


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_metered_reserve_supplement_and_restart(device, tmp_path):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    s, m = metered(device=device)
    s.set_water_depth(depth=[[1., 0., 0.]])
    m.stage(rate_m3_s=[.05], min_depth_m=[.75], demand_m3_s=[.1], supplement_m3_s=[.04], shares=[.8])
    s.run_device_loop(duration=3.)
    before = s.capture_device_state()
    path = tmp_path/"meter.npz"
    s.save_checkpoint(path=path)
    resumed, receipt = metered(device=device)
    resumed.load_checkpoint(path=path)
    for solver, meter in ((s, m), (resumed, receipt)):
        solver.run_device_loop(duration=7.)
        np.testing.assert_allclose(solver.get_water_depth(), [[.75, 0., .52]], atol=1.e-13, rtol=0.)
        for key, expected in dict(withdrawn_m3=.25, removed_depth_m=.25, minimum_depth_m=.75,
                                  peak_m3_s=.05, supplement_m3=.4).items():
            assert meter.receipt()[key][0] == pytest.approx(expected, abs=1.e-13)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-13
        assert solver.cumulative_accounting()["rain"] == pytest.approx(.52)
    s.restore_device_state(state=before)
    assert m.receipt()["withdrawn_m3"][0] == pytest.approx(.15)
    m.stage(rate_m3_s=[0.], min_depth_m=[0.], demand_m3_s=[.1], supplement_m3_s=[0.], shares=[1.])
    s.run_device_loop(duration=1.)
    assert m.receipt()["withdrawn_m3"][0] == 0.
    assert s.cumulative_accounting()["abstraction"] == pytest.approx(.15)
    with pytest.raises(ValueError, match="configuration"):
        metered(device=device, outlet=0)[0].load_checkpoint(path=path)


def test_intake_can_use_later_rain_and_cannot_prefund_itself():
    s, m = metered()
    s.set_source_rates(rain=[[.02, 0., 0.]])
    m.stage(rate_m3_s=[.04], min_depth_m=[0.], demand_m3_s=[.04], supplement_m3_s=[0.], shares=[1.])
    s.run_device_loop(duration=10.)
    np.testing.assert_allclose(s.get_water_depth(), [[0., 0., .2]], atol=1.e-13)
    assert m.receipt()["withdrawn_m3"][0] == pytest.approx(.2)
    s, m = metered(outlet=0)
    m.stage(rate_m3_s=[.04], min_depth_m=[0.], demand_m3_s=[.04], supplement_m3_s=[.04], shares=[1.])
    s.run_device_loop(duration=.05)
    assert m.receipt()["withdrawn_m3"][0] == 0.
    assert m.receipt()["supplement_m3"][0] == pytest.approx(.002)
    s.run_device_loop(duration=.05)
    assert m.receipt()["withdrawn_m3"][0] == pytest.approx(.002)


def test_dry_grid_resolves_first_delivery_before_end_of_long_step():
    s, m = metered(cap=60.)
    m.stage(rate_m3_s=[0.], min_depth_m=[0.], demand_m3_s=[.01], supplement_m3_s=[.01], shares=[1.])
    steps = []
    s.run_device_loop(duration=10., on_accepted_step=lambda t, dt, end: steps.append(dt))
    assert len(steps) > 1
    assert max(steps) <= np.cbrt((s.cfl/2.)**2/(s.gravity*.01))*(1.+1.e-14)
    assert s.get_water_depth()[0, 2] == pytest.approx(.1)


def test_shuffled_intakes_respect_wet_capacity_and_independent_group_limits():
    active = np.array([[True, False]*4+[True]])
    s = FullSWESolver(ny=1, nx=9, dx=1., dy=1., bed_elevation=0., manning_n=.03,
                      active_mask=active, intake_cells=[(0, 0), (0, 2), (0, 4)], maximum_dt=.01)
    s.set_water_depth(depth=[[1., 0., 0., 0., 1., 0., 0., 0., 0.]])
    m = s.configure_intake_distribution(intake_groups=[1, 0, 1], delivery_cells=[[0, 6], [0, 8]],
                                        delivery_groups=[1, 0])
    args = dict(rate_m3_s=[.3, .1, .1], min_depth_m=[.2, 0., .2], demand_m3_s=[.2, .2],
                supplement_m3_s=[.05, 0.], shares=[.8, 1.])
    m.stage(**args)
    with pytest.raises(ValueError, match="shares"):
        m.stage(**dict(args, shares=[1.1, .5]))
    with pytest.raises(ValueError, match="instantaneous"):
        s.withdraw_surface_water(requested_m3=[1.]*3, min_depth_m=[0.]*3)
    s.run_device_loop(duration=1.)
    np.testing.assert_allclose(m.receipt()["withdrawn_m3"], [.15, 0., .05])
    np.testing.assert_allclose(m.receipt()["supplement_m3"], [.05, 0.])
    np.testing.assert_allclose(s.get_water_depth()[0, [6, 8]], [.16, .05])
    assert abs(s.cumulative_accounting()["residual"]) < 1.e-13
    state = s.capture_state()
    state["arrays"]["intake_records"][0, 0] *= .5
    with pytest.raises(ValueError, match="metered"):
        s.restore_state(state=state)
