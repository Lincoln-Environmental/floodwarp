"""Default Hancock accepted-water coupling, using native Warp CPU kernels."""

import numpy as np
import pytest

from floodwarp.solver_factory import create_overland_solver


def _hydraulics(
    *, nx=3, ny=1, dx=1.0, dy=1.0, active_mask=None,
    execution_mode="dense", manning_n=0.0, maximum_dt=0.1,
):
    if active_mask is None:
        active_mask = np.ones((ny, nx), dtype=bool)
    solver = create_overland_solver(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        bed_elevation=0.0,
        manning_n=manning_n,
        active_mask=active_mask,
        explicit_maximum_dt=maximum_dt,
        execution_mode=execution_mode,
        device="cpu",
    )
    solver.set_water_depth(depth=0.2)
    return solver


def _assert_native_states_equal(first, second):
    assert first["configuration"] == second["configuration"]
    for name in ("time", "steps", "initial_volume"):
        assert first[name] == second[name]
    for name in ("control", "rain_times", "rain_rates"):
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)
    assert first["arrays"].keys() == second["arrays"].keys()
    for name, values in first["arrays"].items():
        np.testing.assert_array_equal(values, second["arrays"][name], err_msg=name)


def _assert_water_balance(solver, receipt):
    if getattr(receipt, "device_resident", False):
        receipt = receipt.to_host()
    area = solver.dx * solver.dy
    residual = area * (receipt.water_depth_end - receipt.water_depth_start)
    residual += np.diff(receipt.qx_volume, axis=1)
    residual += np.diff(receipt.qy_volume, axis=0)
    residual -= area * (receipt.injection_depth - receipt.extraction_depth)
    np.testing.assert_allclose(residual, 0.0, rtol=0.0, atol=5.0e-16)


@pytest.mark.parametrize("execution_mode", ["dense", "tiles", "hybrid"])
def test_default_hancock_receipt_preserves_native_state_and_midpoint_weight(execution_mode):
    # Several completely dry tiles can be omitted after the initial ordinary
    # steps. Receipt-only stage buffers must still contain defined dry depths.
    shape = (2, 97)
    mask = np.ones(shape, dtype=bool)
    mask[-1, -1] = False
    ordinary = _hydraulics(
        nx=shape[1], ny=shape[0], dx=2.0, dy=3.0, active_mask=mask,
        execution_mode=execution_mode, manning_n=0.025,
    )
    recorded = _hydraulics(
        nx=shape[1], ny=shape[0], dx=2.0, dy=3.0, active_mask=mask,
        execution_mode=execution_mode, manning_n=0.025,
    )
    depth = np.zeros(shape)
    depth[:, :4] = [[0.2], [0.15]]
    rain = np.zeros(shape)
    rain[:, :3] = 0.002
    infiltration = np.zeros(shape)
    infiltration[:, :4] = 0.001
    for solver in (ordinary, recorded):
        solver.set_water_depth(depth=depth)
        solver.set_source_rates(rain=rain, infil=infiltration)
        for _ in range(2):
            solver.step(fixed_dt=0.02)
    assert recorded.method_name == "fv1_hancock"
    assert recorded.limiter == "adaptive"
    assert recorded.manning_precision == "fp32_power"
    for _ in range(3):
        previous_volumes = recorded.get_cumulative_face_volumes()
        native_dt = ordinary.step(fixed_dt=0.02)
        receipt = recorded.step_with_receipt(fixed_dt=0.02)
        _assert_native_states_equal(ordinary.capture_state(), recorded.capture_state())
        _assert_water_balance(recorded, receipt)
        assert receipt.method == "fv1_hancock"
        assert len(receipt.stages) == 1
        assert len(receipt.sources) == 2
        stage = receipt.stages[0]
        assert stage.evaluation_time == receipt.start_time + 0.5 * native_dt
        assert stage.quadrature_weight == 1.0
        assert [source.phase for source in receipt.sources] == ["before_fluxes", "after_fluxes"]
        for source in receipt.sources:
            assert source.duration == 0.5 * native_dt
        np.testing.assert_allclose(
            stage.water_depth_start,
            receipt.water_depth_start + receipt.sources[0].injection_depth
            - receipt.sources[0].extraction_depth,
            rtol=0.0, atol=5.0e-17,
        )
        np.testing.assert_allclose(
            receipt.water_depth_end,
            stage.water_depth_end + receipt.sources[1].injection_depth
            - receipt.sources[1].extraction_depth,
            rtol=0.0, atol=5.0e-17,
        )
        final_volumes = recorded.get_cumulative_face_volumes()
        for axis in ("x", "y"):
            name = "q" + axis
            volumes = getattr(receipt, name + "_volume")
            np.testing.assert_allclose(
                volumes, final_volumes[name] - previous_volumes[name],
                rtol=0.0, atol=1.0e-17,
            )
            np.testing.assert_array_equal(volumes, getattr(stage, name + "_volume"))
        np.testing.assert_allclose(
            receipt.injection_depth, rain * native_dt, rtol=0.0, atol=1.0e-18,
        )
        np.testing.assert_allclose(
            receipt.extraction_depth, infiltration * native_dt, rtol=0.0, atol=1.0e-18,
        )
        np.testing.assert_array_equal(stage.water_depth_start[:, 65:], 0.0)
        np.testing.assert_array_equal(stage.water_depth_end[:, 65:], 0.0)
        assert not stage.water_depth_end.flags.writeable
        assert not stage.qx_volume.flags.writeable
        assert not receipt.has_stage_reversal()


def test_hancock_uniform_tracer_sources_and_availability_limited_drain():
    hydraulics = _hydraulics(nx=1)
    hydraulics.set_source_rates(rain=0.002, infil=0.001)
    solute = hydraulics.create_solute_transport(2.0, backend="warp", device="cpu")
    accepted = hydraulics.advance_transport(
        solute, fixed_dt=0.1, injection_concentration=2.0,
    )
    _assert_water_balance(hydraulics, accepted.receipt)
    exported = accepted.receipt.to_host()
    np.testing.assert_allclose(exported.injection_depth, 0.0002, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(exported.extraction_depth, 0.0001, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(solute.snapshot()["concentration"], 2.0, atol=1.0e-12)
    assert abs(accepted.transport.budget.mass_error) < 1.0e-14

    available = hydraulics.get_water_depth()
    hydraulics.set_source_rates(rain=0.0, infil=100.0)
    drained = hydraulics.advance_transport(solute, fixed_dt=0.01)
    exported = drained.receipt.to_host()
    np.testing.assert_array_equal(exported.extraction_depth, available)
    np.testing.assert_array_equal(exported.water_depth_end, 0.0)
    np.testing.assert_array_equal(solute.snapshot()["solute_mass"], 0.0)
    assert drained.transport.dry_event_steps == 1
    assert abs(drained.transport.budget.mass_error) < 1.0e-14

    hydraulics.set_source_rates(rain=0.01, infil=0.0)
    rewetted = hydraulics.advance_transport(
        solute, fixed_dt=0.02, injection_concentration=2.0,
    )
    np.testing.assert_allclose(solute.snapshot()["concentration"], 2.0, atol=1.0e-12)
    assert abs(rewetted.transport.budget.mass_error) < 1.0e-14
    assert hydraulics.time == solute.current_time == rewetted.receipt.end_time


def test_hancock_boundary_reversal_keeps_receipts_in_physical_order():
    hydraulics = _hydraulics()
    hydraulics.set_boundary_type_qx(boundary_type=np.array([[3, 0, 0, 3]], dtype=np.int32))
    solute = hydraulics.create_solute_transport(0.0, backend="warp", device="cpu")
    receipts = []
    for west, east in ((0.3, 0.1), (0.1, 0.3)):
        stages = np.zeros((1, 4))
        stages[0, 0], stages[0, -1] = west, east
        hydraulics.set_boundary_stage_qx(stage=stages)
        for _ in range(2):
            accepted = hydraulics.advance_transport(
                solute, fixed_dt=0.02,
                inflow_concentrations={"xmin": 1.0, "xmax": 0.5},
            )
            receipts.append(accepted.receipt.to_host())
            assert abs(accepted.transport.budget.mass_error) < 1.0e-12
    assert receipts[0].qx_volume[0, 0] > 0.0
    assert receipts[-1].qx_volume[0, -1] < 0.0
    for index in range(1, len(receipts)):
        earlier, later = receipts[index - 1], receipts[index]
        assert earlier.end_time == later.start_time
        np.testing.assert_array_equal(earlier.water_depth_end, later.water_depth_start)
    assert np.any(solute.snapshot()["solute_mass"] > 0.0)


@pytest.mark.parametrize("kind", ["solute", "ordinary", "random_walk", "sediment"])
def test_hancock_public_consumers_use_the_actual_limited_discharge(kind):
    hydraulics = _hydraulics()
    hydraulics.set_momentum(hu=0.02, hv=0.0)
    hydraulics.set_boundary_type_qx(boundary_type=np.array([[3, 0, 0, 3]], dtype=np.int32))
    hydraulics.set_boundary_stage_qx(stage=np.full((1, 4), 0.2))
    if kind == "solute":
        consumer = hydraulics.create_solute_transport(2.0, backend="warp", device="cpu")
        accepted = hydraulics.advance_transport(
            consumer, fixed_dt=0.02, inflow_concentrations={"xmin": 2.0, "xmax": 2.0},
        )
        np.testing.assert_allclose(consumer.snapshot()["concentration"], 2.0, atol=1.0e-12)
    elif kind == "ordinary":
        consumer = hydraulics.create_particle_tracker([[0.5, 0.5]], backend="warp", device="cpu")
        accepted = hydraulics.advance_particles(consumer, fixed_dt=0.02)
    elif kind == "random_walk":
        consumer = hydraulics.create_random_walk(
            [[0.5, 0.5]], [0.4], backend="warp", device="cpu", seed=82,
        )
        accepted = hydraulics.advance_random_walk(
            consumer, fixed_dt=0.02, inflow_concentrations={"xmin": 0.0, "xmax": 0.0},
        )
        np.testing.assert_allclose(consumer.snapshot().masses, [0.4], atol=1.0e-15)
    else:
        consumer = hydraulics.create_sediment_transport(
            2.0, settling_velocity=0.0, backend="warp", device="cpu",
        )
        accepted = hydraulics.advance_sediment(
            consumer, fixed_dt=0.02, bed_shear_stress=0.0,
            inflow_concentrations={"xmin": 2.0, "xmax": 2.0},
        )
        np.testing.assert_allclose(consumer.snapshot()["concentration"], 2.0, atol=1.0e-12)
    np.testing.assert_allclose(accepted.receipt.qx_volume, 0.02 * 0.02, rtol=0.0, atol=1.0e-17)
    assert accepted.receipt.method == "fv1_hancock"
    if kind in ("ordinary", "random_walk"):
        np.testing.assert_allclose(consumer.snapshot().positions, [[0.502, 0.5, 0.5]], atol=1.0e-14)
        assert consumer.snapshot().time == hydraulics.time
    else:
        assert consumer.current_time == hydraulics.time
    if kind != "ordinary":
        assert abs(accepted.transport.budget.mass_error) < 1.0e-14


def test_hancock_receipt_failure_restores_native_histories_and_replays(monkeypatch):
    hydraulics = _hydraulics(execution_mode="tiles", manning_n=0.025)
    reference = _hydraulics(execution_mode="tiles", manning_n=0.025)
    for solver in (hydraulics, reference):
        solver.set_water_depth(depth=[[0.3, 0.1, 0.0]])
        solver.set_source_rates(rain=0.002, infil=0.001)
    before = hydraulics.capture_state()
    original = hydraulics._transport_stage_receipts

    def fail_after_receipt(**options):
        original(**options)
        raise RuntimeError("Hancock receipt rollback probe")

    monkeypatch.setattr(hydraulics, "_transport_stage_receipts", fail_after_receipt)
    with pytest.raises(RuntimeError, match="receipt rollback probe"):
        hydraulics.step_with_receipt(fixed_dt=0.02)
    _assert_native_states_equal(before, hydraulics.capture_state())
    assert not hydraulics._transport_recording
    monkeypatch.setattr(hydraulics, "_transport_stage_receipts", original)
    hydraulics.step_with_receipt(fixed_dt=0.02)
    reference.step(fixed_dt=0.02)
    _assert_native_states_equal(reference.capture_state(), hydraulics.capture_state())
