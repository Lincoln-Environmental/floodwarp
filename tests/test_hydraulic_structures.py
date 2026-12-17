"""Weirs, bridges and culvert capacity, direction and shared donors."""

import numpy as np
import pytest
import warp as wp
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.local_inertial_solver import LocalInertialSolver


def culvert(**changes):
    record = {
        "id": "culvert_test",
        "type": "culvert",
        "inlet_row": 0,
        "inlet_col": 0,
        "outlet_row": 0,
        "outlet_col": 1,
        "shape": "box",
        "width_m": 1.0,
        "height_m": 1.0,
        "length_m": 1.0,
        "inlet_invert_m": 0.0,
        "outlet_invert_m": 0.0,
        "manning_n": 0.02,
        "entrance_loss_coefficient": 0.5,
        "exit_loss_coefficient": 1.0,
        "one_way": False,
    }
    record.update(changes)
    return record


def weir(**changes):
    record = {
        "id": "weir_test",
        "type": "weir",
        "inlet_row": 0,
        "inlet_col": 0,
        "outlet_row": 0,
        "outlet_col": 1,
        "crest_elevation_m": 0.5,
        "crest_length_m": 1.0,
        "discharge_coefficient": 0.62,
        "weir_type": "sharp_crested",
        "one_way": False,
    }
    record.update(changes)
    return record


def make_solver(records, *, depth, dx=10.0, device="cpu"):
    solver = LocalInertialSolver(
        ny=1,
        nx=np.asarray(depth).shape[1],
        dx=dx,
        dy=dx,
        bed_elevation=np.zeros_like(depth, dtype=np.float64),
        manning_n=np.full_like(depth, 0.035, dtype=np.float64),
        active_mask=np.ones_like(depth, dtype=np.int32),
        device=device,
        structures=tuple(records),
    )
    solver.set_water_depth(np.asarray(depth, dtype=np.float64))
    return solver


def transfer(solver, dt=1.0):
    before = float(solver.get_water_depth().sum() * float(solver.dx) ** 2)
    solver._apply_structure_transfers(dt=dt)
    after = float(solver.get_water_depth().sum() * float(solver.dx) ** 2)
    return before, after


def test_donor_limiter_and_shared_donor_conserve_without_negative_depth():
    first = culvert(id="c1", outlet_col=1, maximum_discharge_m3s=100.0)
    second = culvert(id="c2", outlet_col=2, maximum_discharge_m3s=100.0)
    solver = make_solver([first, second], depth=np.array([[0.01, 0.0, 0.0]]), dx=1.0)
    before, after = transfer(solver, dt=100.0)
    result = solver.get_water_depth()
    assert np.all(result >= 0.0)
    assert float(result.sum()) == pytest.approx(0.01, abs=1e-12)
    assert after == pytest.approx(before, abs=1e-12)
    diagnostics = solver.get_structure_diagnostics()
    assert all(item["limiter_activations"] == 1 for item in diagnostics)
    assert diagnostics[0]["net_transferred_volume_m3"] == pytest.approx(
        diagnostics[1]["net_transferred_volume_m3"]
    )


def test_weir_below_crest_free_flow_tailwater_and_reverse():
    closed = make_solver([weir()], depth=np.array([[0.4, 0.0]]))
    transfer(closed)
    assert closed.get_structure_diagnostics()[0]["instantaneous_q_m3s"] == 0.0

    open_weir = make_solver([weir()], depth=np.array([[1.5, 0.0]]))
    transfer(open_weir)
    q = open_weir.get_structure_diagnostics()[0]["instantaneous_q_m3s"]
    expected = 0.62 * (2.0 / 3.0) * np.sqrt(2.0 * 9.80665) * (1.0**1.5)
    assert q == pytest.approx(expected)

    submerged = make_solver([weir()], depth=np.array([[1.5, 0.8]]))
    transfer(submerged)
    assert submerged.get_structure_diagnostics()[0]["instantaneous_q_m3s"] < q

    reverse = make_solver([weir()], depth=np.array([[0.0, 1.5]]))
    transfer(reverse)
    assert reverse.get_structure_diagnostics()[0]["flow_direction"] == "B_to_A"


def test_bridge_opening_is_internal_and_surface_overtopping_remains_separate():
    record = {
        "id": "bridge_test",
        "type": "bridge",
        "inlet_row": 0,
        "inlet_col": 0,
        "outlet_row": 0,
        "outlet_col": 2,
        "opening_width_m": 1.0,
        "opening_height_m": 1.0,
        "opening_invert_m": 0.0,
        "deck_elevation_m": 0.5,
        "length_m": 2.0,
        "manning_n": 0.03,
        "entrance_loss_coefficient": 0.5,
        "exit_loss_coefficient": 1.0,
    }
    bed = np.array([[0.0, 10.0, 0.0]])
    low_stage = make_solver([record], depth=np.array([[1.0, 0.0, 0.0]]))
    low_stage.bed_elevation = wp.array(bed, dtype=low_stage.bed_elevation.dtype, device=low_stage.device)
    low_stage.step(fixed_dt=0.001)
    assert low_stage.get_structure_diagnostics()[0]["instantaneous_q_m3s"] > 0.0
    assert low_stage.get_qx()[0, 1] == pytest.approx(0.0)  # below deck: no surface overtopping

    solver = make_solver([record], depth=np.array([[11.0, 0.0, 0.0]]))
    solver.bed_elevation = wp.array(bed, dtype=solver.bed_elevation.dtype, device=solver.device)
    initial_volume = float(solver.get_water_depth().sum() * 100.0)
    solver.step(fixed_dt=0.001)
    final_volume = float(solver.get_water_depth().sum() * 100.0)
    assert solver.get_structure_diagnostics()[0]["instantaneous_q_m3s"] > 0.0
    assert solver.get_qx()[0, 1] > 0.0  # road overtopping remains ordinary surface flow
    assert final_volume == pytest.approx(initial_volume, abs=1.0e-8)
    # The elevated road/deck terrain remains in the 2D domain.
    np.testing.assert_array_equal(solver.bed_elevation.numpy(), bed)


def definition(*, diameter=1.0, inlet=0.0, outlet=0.0):
    return dict(
        id='pipe',
        type='culvert',
        shape='circular',
        inlet_row=0,
        inlet_col=0,
        outlet_row=0,
        outlet_col=2,
        diameter_m=diameter,
        inlet_invert_m=inlet,
        outlet_invert_m=outlet,
        length_m=10.0,
        manning_n=0.013,
        entrance_loss_coefficient=0.5,
        exit_loss_coefficient=1.0,
        one_way=False,
        max_discharge_m3_s=1.0e30,
    )


def culvert_solver(*, device='cpu', structure=None, depth=(1.0, 0.0, 0.0), bed=(0.0, 0.0, 0.0), mode='dense'):
    solver = FullSWESolver(
        ny=1,
        nx=3,
        dx=5.0,
        dy=5.0,
        gravity=9.80665,
        bed_elevation=np.array([bed]),
        active_mask=np.array([[True, False, True]]),
        manning_n=0.0,
        device=device,
        maximum_dt=0.1,
        execution_mode=mode,
        structures=[definition() if structure is None else structure],
    )
    solver.set_water_depth(depth=np.array([depth]))
    return solver


def test_full_pipe_analytical_capacity_and_internal_conservation():
    solver = culvert_solver()
    solver.step(fixed_dt=0.01)
    area = np.pi / 4.0
    loss = 2.5 + 2 * 9.80665 * 0.013**2 * 10.0 / (0.25 ** (4 / 3))
    expected = area * np.sqrt(2 * 9.80665 / loss)
    diagnostic = solver.get_structure_diagnostics()[0]
    assert diagnostic['discharge_m3_s'] == pytest.approx(expected, rel=1.0e-13)
    budget = solver.cumulative_accounting()
    assert abs(budget['residual']) < 1.0e-13
    assert budget['boundary_outflow'] == budget['boundary_inflow'] == 0.0
    np.testing.assert_array_equal(
        solver.get_max_water_depth(), np.array([[1.0, 0.0, expected * 0.01 / 25.0]])
    )


def test_partially_full_circular_capacity():
    solver = culvert_solver(depth=(0.25, 0.0, 0.0))
    solver.step(fixed_dt=0.01)
    radius = 0.5
    angle = np.arccos((radius - 0.25) / radius)
    area = radius**2 * angle - (radius - 0.25) * np.sqrt(2 * radius * 0.25 - 0.25**2)
    hydraulic_radius = area / (2 * radius * angle)
    loss = 2.5 + 2 * 9.80665 * 0.013**2 * 10 / hydraulic_radius ** (4 / 3)
    expected = area * np.sqrt(2 * 9.80665 * 0.25 / loss)
    assert solver.get_structure_diagnostics()[0]['discharge_m3_s'] == pytest.approx(expected, rel=1.0e-13)


def test_coupled_surface_and_culvert_timestep_convergence():
    states = []
    for cap in (0.08, 0.04, 0.02, 0.01):
        solver = FullSWESolver(
            ny=1,
            nx=3,
            dx=5.0,
            dy=5.0,
            gravity=9.80665,
            bed_elevation=np.array([[0.0, 2.0, 0.0]]),
            active_mask=np.ones((1, 3), bool),
            manning_n=0.03,
            maximum_dt=cap,
            structures=[definition()],
        )
        solver.set_water_depth(depth=np.array([[1.0, 0.0, 0.1]]))
        solver.set_uniform_rainfall_rate(rainfall_rate=1.0e-4)
        solver.run_device_loop(duration=2.0, use_cuda_graph=False)
        states.append(solver.get_conservative_state())
        assert abs(solver.cumulative_accounting()['residual']) < 1.0e-11
    errors = [np.linalg.norm(state - states[-1]) for state in states[:-1]]
    assert errors[0] > errors[1] > errors[2]
    assert errors[1] < 0.65 * errors[0]
