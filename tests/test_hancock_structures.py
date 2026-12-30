"""Independent discharge checks and transactional Hancock link integration."""

import os

import numpy as np
import pytest
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, load_checkpoint, save_checkpoint


def link(*, kind, end=96, **extra):
    base = dict(id=kind, inlet_row=0, inlet_col=0, outlet_row=0, outlet_col=end)
    if kind in ("sharp_crested", "broad_crested"):
        base.update(
            type="weir", weir_type=kind, crest_length_m=1.0, crest_elevation_m=0.5, discharge_coefficient=0.62
        )
    elif kind == "bridge":
        base.update(type=kind, opening_invert_m=0.0, opening_width_m=1.0, opening_height_m=0.8)
    else:
        base.update(
            type="culvert",
            shape=kind,
            inlet_invert_m=0.0,
            outlet_invert_m=0.0,
            width_m=1.0,
            height_m=0.8,
            diameter_m=0.8,
        )
    base.update(extra)
    return base


def model(*, links, device="cpu", mode="tiles", cap=0.01, a=1.5, b=0.0, rain=0.0):
    z = np.zeros((1, 160))
    h = np.zeros_like(z)
    h[0, 0], h[0, 96] = a, b
    mask = np.zeros_like(z, dtype=bool)
    mask[0, [0, 96, 159]] = True
    terrain = terrain_from_array(
        elevation=z, active=mask, dx=1.0, dy=1.0, row_order="south_to_north", vertical_datum="local"
    )
    return create_model(
        terrain=terrain,
        structures=links,
        device=device,
        explicit_maximum_dt=cap,
        rainfall=rain,
        initial_depth=h,
        execution_mode=mode,
    )


def test_structure_retry_shared_donor_and_restart(device, tmp_path):
    links = [
        link(kind="box", inlet_invert_m=0.4, width_m=80.0, height_m=5.0),
        link(kind="sharp_crested", end=159, crest_elevation_m=0.8, crest_length_m=80.0),
    ]
    dense = model(links=links, mode="dense", device=device, cap=3.0, rain=1.0e-6)
    tiled = model(links=links, mode="tiles", device=device, cap=3.0, rain=1.0e-6)
    # A single excessive trial uses no link volume and changes no physical ledger.
    tiled.solver.ctrl.assign(
        np.r_[0.0, 3.0, 0.0, 0.0, np.inf, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 10.0, 3.0, 0.0, 0.0, 0.0]
    )
    tiled.solver._enqueue_step()
    assert tiled.solver.ctrl.numpy()[16] == 1.0
    assert all(v["forward_volume_m3"] == 0.0 for v in tiled.solver.get_structure_diagnostics())
    assert tiled.solver.cumulative_accounting()["rain"] == 0.0
    # Restore the identical trial predictor before comparing accepted histories.
    tiled.solver.restore_state(state=dense.solver.capture_state())
    for m in (dense, tiled):
        stats = advance(model=m, end_time=3.0)
        assert stats["rejected_cfl_trials"] > 0
        assert abs(m.solver.cumulative_accounting()["residual"]) < 1.0e-12
        assert (m.solver.get_water_depth() >= 0.0).all()
    np.testing.assert_array_equal(
        tiled.solver.get_conservative_state(), dense.solver.get_conservative_state()
    )
    assert tiled.solver.get_structure_diagnostics() == dense.solver.get_structure_diagnostics()
    ledger = tiled.solver.get_structure_diagnostics()
    assert all(d["forward_volume_m3"] > 0 for d in ledger)
    assert ledger[0]["limited_steps"] > 0
    assert tiled.solver.get_water_depth()[0, 0] >= 0.4
    file = tmp_path / "links.npz"
    save_checkpoint(model=tiled, path=file)
    restarted = model(links=links, mode="dense", device=device, cap=3.0, rain=1.0e-6)
    load_checkpoint(model=restarted, path=file)
    for m in (tiled, restarted):
        advance(model=m, end_time=4.0)
    for name, arr in tiled.solver.capture_state()["arrays"].items():
        np.testing.assert_array_equal(arr, restarted.solver._fields[name].numpy(), err_msg=name)
    with pytest.raises(ValueError, match="match"):
        load_checkpoint(model=model(links=[links[0]], device=device, cap=3.0, rain=1.0e-6), path=file)


def test_no_reverse_flow_below_sill_or_through_check_valve():
    for record in (link(kind="box", one_way=True), link(kind="box", outlet_invert_m=2.0)):
        m = model(links=[record], a=0.0, b=1.0)
        advance(model=m, end_time=0.1)
        assert m.solver.get_structure_diagnostics()[0]["net_volume_m3"] == 0.0


vulkan = pytest.mark.skipif(os.environ.get("FLOODWARP_VULKAN") != "1", reason="requires FP64 Vulkan")


@vulkan
def test_vulkan_structure_shared_donor_and_restart(tmp_path):
    links = [link(kind="box", inlet_invert_m=.4, width_m=80., height_m=5.),
             link(kind="sharp_crested", end=159, crest_elevation_m=.8, crest_length_m=80.)]
    actual = model(links=links, device="vulkan:0", mode="tiles", cap=3., rain=1.e-6)
    expected = model(links=links, mode="dense", cap=3., rain=1.e-6)
    restart = tmp_path / "accepted.npz"
    with actual.solver as worker:
        info = advance(model=actual, end_time=3.)
        ref = advance(model=expected, end_time=3.)
        assert info["rejected_cfl_trials"] == ref["rejected_cfl_trials"] > 0
        assert worker.get_structure_diagnostics()[0]["limited_steps"] > 0
        save_checkpoint(model=actual, path=restart)
        assert abs(worker.cumulative_accounting()["residual"]) < 1.e-12
    resumed = model(links=links, device="vulkan:0", mode="dense", cap=3., rain=1.e-6)
    with resumed.solver as worker:
        load_checkpoint(model=resumed, path=restart)
        advance(model=resumed, end_time=4.)
        advance(model=expected, end_time=4.)
        fields = worker.capture_state()["arrays"]
        for key in ("q", "maximum", "structure_records", "rain_sum"):
            np.testing.assert_allclose(fields[key],
                                       expected.solver._fields[key].numpy(), rtol=1.e-10, atol=1.e-12)


def gravity_pool(device):
    """Submerged weir, partial pipe, reverse flow and a closed check valve."""
    from floodwarp import create_overland_solver

    links = [link(kind="broad_crested", end=13, crest_length_m=.012),
             link(kind="circular", end=12, diameter_m=1.6, length_m=3., manning_n=.035,
                  inlet_col=1, inlet_invert_m=.98, outlet_invert_m=.98),
             link(kind="bridge", inlet_col=11, end=2, maximum_discharge_m3s=.0004),
             link(kind="box", inlet_col=10, end=3, one_way=True)]
    shape = (7, 14)
    y, x = np.indices(shape)

    solver = create_overland_solver(
        device=device, nx=shape[1], ny=shape[0], dx=1., dy=1., structures=links,
        active_mask=np.ones(shape, bool), bed_elevation=np.zeros(shape),
        implicit_gravity=True, local_switching=False, manning_precision="fp64",
        explicit_maximum_dt=.39,
    )
    solver.set_water_depth(depth=1.+.001*np.cos(x/5.))
    return solver

@vulkan
def test_vulkan_structure_gravity_and_restore():
    native = gravity_pool("cpu")
    with gravity_pool("vulkan:0") as worker:
        assert worker.prepare()["surface_links"] == 4
        saved = worker.capture_device_state()
        info = worker.run_device_loop(duration=.78, record_clock=True)
        ref = native.run_device_loop(duration=.78)
        assert info["pressure_steps"] == ref["pressure_steps"] == 2
        assert info["pressure_retries"] == 0
        ledger = worker.get_structure_diagnostics()
        assert ledger[0]["forward_volume_m3"] > 0.
        assert ledger[1]["forward_volume_m3"] > 0.
        assert ledger[2]["reverse_volume_m3"] > 0.
        assert ledger[3]["net_volume_m3"] == 0.
        state = worker.capture_state()["arrays"]
        for key in ("q", "maximum", "structure_records", "volume_x", "volume_y"):
            np.testing.assert_allclose(state[key], native._fields[key].numpy(), atol=1.e-10, rtol=1.e-9)
        assert abs(worker.cumulative_accounting()["residual"]) < 1.e-11
        worker.restore_device_state(state=saved)
        saved["checkpoint"].release()
        assert all(v["net_volume_m3"] == 0. for v in worker.get_structure_diagnostics())
        worker._advance(.78, info["steps"], False, schedule=info["schedule"])
        np.testing.assert_allclose(worker.capture_state()["arrays"]["structure_records"],
                                   state["structure_records"], atol=1.e-12)


@vulkan
@pytest.mark.parametrize("projected", [False, True])
def test_vulkan_structure_sensitivity(projected):
    """Check a shared donor prefix and link feedback through a later pressure solve."""
    from floodwarp.hydraulic_adjoint import Observation

    if projected:
        worker = gravity_pool("vulkan:0")
        # Break the exact transverse limiter ties of the 1-D forward pool.
        # A central perturbation must stay on the recorded branch.
        y, x = np.indices((7, 14))
        worker.set_water_depth(depth=1.+.001*np.cos(x/5.)+2.e-6*np.cos(1.3*y+.6*x))
        cells = [0, 13, 1, 12, 2, 11]
        times = (.39, .78)
        depth = .0001
    else:
        links = [link(kind="box", inlet_invert_m=.4, width_m=80., height_m=5.),
                 link(kind="sharp_crested", end=159, crest_elevation_m=.8, crest_length_m=80.)]
        worker = model(links=links, mode="dense", device="vulkan:0", a=1.5, b=.05, cap=.02).solver
        cells = [0, 96, 159]
        times = (.02, .04)
        depth = .02
    with worker:
        start = worker.get_conservative_state().reshape(-1, 3).copy()
        direction = np.zeros_like(start)
        direction[cells[:-1], 0] = np.linspace(depth, 2.*depth, len(cells)-1)
        rows = []
        for time in times:
            rows.extend([Observation(time, cells), Observation(time, [0, 1], "structure_volume")])
        with worker.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
            if projected:
                assert op.diagnostics["pressure_steps"] == 2
            else:
                assert worker.get_structure_diagnostics()[0]["limited_steps"] > 0
            ledger = worker._structures.records.numpy().copy()
            result = op.jvp(dict(q=direction))
            weights = np.random.default_rng(976).normal(size=result.size)
            adjoint = op.vjp(weights, fields=["q"])
            eps = 1.e-4
            plus = op.replay(controls=dict(q=start+eps*direction))
            minus = op.replay(controls=dict(q=start-eps*direction))
            np.testing.assert_allclose(weights @ result, np.vdot(direction, adjoint["q"]),
                                       atol=1.e-10, rtol=1.e-8)
            np.testing.assert_allclose(result, (plus-minus)/(2*eps), atol=1.e-9, rtol=1.e-6)
            np.testing.assert_array_equal(ledger, worker._structures.records.numpy())
            np.testing.assert_allclose(op.replay(), op.predictions, atol=1.e-11)
            if not projected:
                # A forward trial may reverse sill priority. The original
                # sorted graph must return with the live checkpoint.
                replacement = np.array([1.16, .8])
                changed = op.replay(controls={"structure_invert_a": replacement})
                trial = [dict(links[0], inlet_invert_m=1.16), links[1]]
                other = model(links=trial, mode="dense", device="cpu", a=1.5, b=.05, cap=.02)
                expected = []
                for time in times:
                    advance(model=other, end_time=time)
                    expected.extend(other.solver.q.numpy()[cells, 0])
                    expected.extend(other.solver._structures.actual.numpy())
                np.testing.assert_allclose(changed, expected, atol=1.e-11)
                np.testing.assert_allclose(op.replay(), op.predictions, atol=1.e-11)
