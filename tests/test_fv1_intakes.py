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
