"""Two isolated pools give closed-form pump solutions independent of the hydraulic grid clock."""
import math

import numpy as np
import pytest
import warp as wp

from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, diagnostics, load_checkpoint, save_checkpoint
from floodwarp.solver_factory import create_overland_solver


METHODS = ("fv1", "fv1_hancock")


def pump(**changes):
    row = dict(type="pump", id="lift", inlet_row=0, inlet_col=0, outlet_row=0, outlet_col=2,
               on_depth_m=.5, off_depth_m=.2, capacity_m3_s=.1, max_head_m=4.)
    if "head_flow_curve" in changes:
        del row["max_head_m"]
    if "head_flow_curve" in changes or changes.get("type") == "screw_pump":
        del row["capacity_m3_s"]
    if "outlet_stage_m" in changes:
        del row["outlet_row"], row["outlet_col"]
    return dict(row, **changes)


def screw(**changes):
    return pump(**dict(dict(type="screw_pump", displacement_m3_rev=.25, speed_rpm=60.,
                           volumetric_efficiency=.8, full_depth_m=1.), **changes))


def test_tiled_hancock_remote_pump_wakes_receiver_on_next_step(device):
    mask = np.zeros((1, 132), dtype=bool)
    mask[0, 0] = True
    mask[0, -4:] = True
    depths = []
    for mode in ("dense", "tiles"):
        model = create_overland_solver(
            solver_method="fv1_hancock", nx=132, ny=1, dx=1., dy=1., active_mask=mask,
            bed_elevation=np.zeros(mask.shape), explicit_maximum_dt=.1, device=device,
            execution_mode=mode, structures=[pump(outlet_col=128)],
        )
        model.set_water_depth(depth=np.where(np.arange(132)[None, :] == 0, 1., 0.))
        model.run_device_loop(duration=1.)
        depths.append(model.get_water_depth().copy())
    np.testing.assert_array_equal(*depths)
    assert depths[1][0, 129] > 0.


def solver(record, method="fv1", *, cap=.1, source=1., tail=2., dx=1., device="cpu"):
    model = create_overland_solver(solver_method=method, nx=3, ny=1, dx=dx, dy=1.,
        active_mask=np.array([[1, 0, 1]], bool), bed_elevation=[[0., 0., tail]],
        explicit_maximum_dt=cap, explicit_minimum_dt=0., structures=[record], device=device)
    model.set_water_depth(depth=[[source, 0., 0.]])
    return model


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_constant_lift_unequal_area_conservation_and_momentum(method, device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    s = solver(pump(), method, dx=[2., 1., 4.], device=device)
    s.run_device_loop(duration=3.)
    np.testing.assert_allclose(s.get_water_depth(), [[.85, 0., .075]], rtol=1.e-12)
    row, = s.get_structure_diagnostics()
    assert row["net_volume_m3"] == pytest.approx(.3)
    assert row["starts"] == 1 and row["running"] and not row["external"]
    assert row["reverse_volume_m3"] == 0.
    assert abs(s.cumulative_accounting()["residual"]) < 1.e-13
    assert s.cumulative_accounting()["pump_outflow"] == 0.
    assert s.get_max_water_depth()[0, 2] == pytest.approx(.075)
    np.testing.assert_array_equal(s.get_conservative_state()[..., 1:], 0.)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cap", [.002, 3.])
def test_curve_crosses_flat_and_sloped_segments_at_the_correct_time(method, cap):
    # Raw lift starts at -0.2 m and increases by 2 m per m³. The first
    # 0.2 m³ takes 0.4 s at 0.5 m³/s. Subsequent dQ/dV is -1 per second.
    s = solver(pump(head_flow_curve=[[0., .5], [.2, .5], [.7, .25], [1.2, 0.]]),
               method, cap=cap, tail=.8)
    s.run_device_loop(duration=1.6)
    expected = .2+.5*(1.-math.exp(-1.2))
    assert s.get_water_depth()[0, 2] == pytest.approx(expected, abs=2.e-13)
    assert s.get_structure_diagnostics()[0]["net_volume_m3"] == pytest.approx(expected, abs=2.e-13)
    assert abs(s.cumulative_accounting()["residual"]) < 2.e-13


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cap", [.01, 2.])
def test_screw_filling_crosses_from_full_buckets_to_exponential_drawdown(method, cap):
    s = solver(screw(), method, cap=cap, source=1.2)
    s.run_device_loop(duration=3.)
    # One second at 0.2 m³/s, then two seconds with 4 s decay time.
    expected = .2+.8*math.exp(-.5)
    np.testing.assert_allclose(s.get_water_depth(), [[expected, 0., 1.2-expected]], atol=1.e-13, rtol=0.)
    assert abs(s.cumulative_accounting()["residual"]) < 2.e-13


@pytest.mark.parametrize("method", METHODS)
def test_hysteresis_power_switch_and_checkpoint(method, tmp_path):
    item = pump(on_depth_m=.9, off_depth_m=.5)
    s = solver(item, method)
    s.run_device_loop(duration=2.)
    assert .5 < s.get_water_depth()[0, 0] < .9
    path = tmp_path/"pump.npz"
    s.save_checkpoint(path=path)
    resumed = solver(item, method)
    resumed.load_checkpoint(path=path)
    for model in (s, resumed):
        model.run_device_loop(duration=4.)
        assert model.get_water_depth()[0, 0] == pytest.approx(.5, abs=1.e-14)
        assert not model.get_structure_diagnostics()[0]["running"]
    assert resumed.get_structure_diagnostics() == s.get_structure_diagnostics()
    with pytest.raises(ValueError, match="configuration"):
        solver(dict(item, max_head_m=8.), method).load_checkpoint(path=path)
    resumed.load_checkpoint(path=path)
    resumed.set_pump_enabled(enabled={"lift": False})
    before = resumed.get_water_depth()
    resumed.run_device_loop(duration=.1)
    resumed.set_pump_enabled(enabled={"lift": True})
    resumed.run_device_loop(duration=.5)
    np.testing.assert_array_equal(before, resumed.get_water_depth())
    # Crossing the start threshold re-arms the unit.
    resumed.set_source_rates(rain=[[.3, 0., 0.]])
    resumed.run_device_loop(duration=.5)
    assert resumed.get_structure_diagnostics()[0]["starts"] == 2
    with pytest.raises(ValueError, match="pump"):
        resumed.set_pump_enabled(enabled={"unknown": True})


@pytest.mark.parametrize("method", METHODS)
def test_offsite_discharge_and_direct_model_balance(method, tmp_path):
    grid = terrain_from_array(elevation=np.zeros((1, 2)), active=np.array([[1, 0]], bool),
        dx=1., dy=1., row_order="south_to_north", vertical_datum="local")
    options = dict(terrain=grid, initial_depth=1., solver_method=method, explicit_minimum_dt=0.,
                   structures=[pump(outlet_stage_m=2., max_head_m=1.3, capacity_m3_s=2.)])
    model = create_model(**options)
    advance(model=model, end_time=.8)
    report = diagnostics(model=model)
    assert report["pump_outflow"] == pytest.approx(.3)
    assert report["boundary_outflow"] == 0.
    assert abs(report["residual_m3"]) < 1.e-14
    assert report["structure_transfers"][0]["external"]
    path = tmp_path/"external.npz"
    save_checkpoint(model=model, path=path)
    restored = create_model(**options)
    load_checkpoint(model=restored, path=path)
    assert diagnostics(model=restored)["pump_outflow"] == report["pump_outflow"]


def test_head_limit_and_rejected_hancock_trial_are_transactional():
    s = solver(pump(max_head_m=1.2, capacity_m3_s=5.), "fv1_hancock", cap=3.)
    initial = s.capture_device_state()
    s.ctrl.assign(np.r_[0., 3., 0., 0., np.inf, 0., 0., 0., 3., 0., 0., 0., 0., 10., 3., 0., 0., 0.])
    s._enqueue_step()
    assert s.ctrl.numpy()[16] == 1.
    assert s.get_structure_diagnostics()[0]["starts"] == 0
    np.testing.assert_array_equal(s.get_water_depth(), [[1., 0., 0.]])
    s.restore_device_state(state=initial)
    s.run_device_loop(duration=.5)
    # Lift starts at 1 m and rises on both sides of an internal transfer.
    np.testing.assert_allclose(s.get_water_depth(), [[.9, 0., .1]], atol=1.e-15)
    assert s.get_structure_diagnostics()[0]["net_volume_m3"] == pytest.approx(.1)
    s.restore_device_state(state=initial)
    assert s.get_structure_diagnostics()[0]["net_volume_m3"] == 0.


def test_reject_transport_and_bad_controls_before_mutation():
    s = solver(pump())
    with pytest.raises(ValueError, match="transport"):
        s.step_with_receipt(remaining_time=.1)
    bad = s.capture_state()
    bad["arrays"]["pump_records"][0, 1] = -1.
    with pytest.raises(ValueError, match="pump"):
        s.restore_state(state=bad)
    np.testing.assert_array_equal(s.get_water_depth(), [[1., 0., 0.]])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("limit", [1.02, 1.3])
def test_head_roundoff_does_not_restart_a_stopped_pump(method, limit):
    s = solver(pump(max_head_m=limit, capacity_m3_s=5.), method, cap=.01)
    s.run_device_loop(duration=.5)
    row, = s.get_structure_diagnostics()
    assert row["starts"] == 1 and not row["running"]
    assert row["net_volume_m3"] == pytest.approx((limit-1.)/2., abs=1.e-14)


@pytest.mark.parametrize("method", METHODS)
def test_pump_withdraws_proportional_momentum_and_supplies_no_jet(method):
    on, off = [solver(pump(), method) for _ in range(2)]
    off.set_pump_enabled(enabled={"lift": False})
    for s in (on, off):
        s.set_momentum(hu=[[.2, 0., 0.]], hv=[[-.1, 0., 0.]])
        s.run_device_loop(duration=.01)
        assert s.steps == 1
    a, b = on.get_conservative_state()[0], off.get_conservative_state()[0]
    np.testing.assert_allclose(a[0], b[0]*(a[0, 0]/b[0, 0]), rtol=1.e-13)
    assert a[0, 0] < b[0, 0] and b[0, 1] > 0.
    np.testing.assert_allclose(a[2], [.001, 0., 0.], atol=1.e-15)


@pytest.mark.parametrize("method", METHODS)
def test_pump_and_culvert_ownership(method):
    link = dict(type="culvert", shape="circular", id="pipe", inlet_row=0, inlet_col=4, outlet_row=0, outlet_col=6,
                diameter_m=.8, inlet_invert_m=0., outlet_invert_m=0., length_m=5., manning_n=.02,
                entrance_loss_coefficient=.5, exit_loss_coefficient=1., one_way=1., max_discharge_m3_s=.2)
    options = dict(solver_method=method, nx=7, ny=1, dx=1., dy=1., active_mask=np.array([[1, 0, 1, 0, 1, 0, 1]], bool),
                   bed_elevation=0., explicit_maximum_dt=.01, explicit_minimum_dt=0.)
    with pytest.raises(ValueError, match="distinct"):
        create_overland_solver(**options, structures=[link, pump(outlet_col=4)])
    with pytest.raises(ValueError, match="unique"):
        create_overland_solver(**options, structures=[link, pump(id="pipe")])
    model = create_overland_solver(**options, structures=[pump(), link])
    model.set_water_depth(depth=[[1., 0., 0., 0., 1., 0., 0.]])
    model.run_device_loop(duration=.1)
    rows = {r["id"]: r for r in model.get_structure_diagnostics()}
    assert rows["lift"]["net_volume_m3"] == pytest.approx(.01)
    assert rows["pipe"]["net_volume_m3"] > 0.
    assert abs(model.cumulative_accounting()["residual"]) < 1.e-13


@pytest.mark.parametrize("bad", [
    pump(inlet_col=1), pump(outlet_col=0), pump(outlet_col=True), pump(id=" "),
    pump(off_depth_m=.6), pump(off_depth_m=-.1), pump(capacity_m3_s=np.nan), pump(max_head_m=0.),
    pump(head_flow_curve=[[0., .3], [1., .4], [3., 0.]]), pump(head_flow_curve=[[0., .5], [2., .3]]),
    pump(head_flow_curve=[[0., .5], [0., 0.]]), dict(pump(), outlet_stage_m=8.),
    pump(head_flow_curve=[[0., True], [2., 0.]]),
    screw(full_depth_m=.2), screw(volumetric_efficiency=1.1), screw(speed_rpm=False),
    screw(displacement_m3_rev=-1.), screw(unrecognized=1),
])
def test_invalid_station_parameters(bad):
    with pytest.raises(ValueError):
        solver(bad)
