"""Analytical Manning relaxation and the coupled three-cell momentum balance."""

import numpy as np
import warp as wp
from floodwarp.enhanced_momentum import frozen_discharge
from scipy.integrate import solve_ivp
from tests.test_enhanced_production_state import STATE_ATOL, STATE_RTOL, VOLUME_ATOL, create


@wp.kernel
def evaluate(inputs: wp.array2d(dtype=wp.float64), result: wp.array(dtype=wp.float64)):
    i = wp.tid()
    result[i] = frozen_discharge(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3])


def compute(*, values, device):
    data = wp.array(np.asarray(values), dtype=wp.float64, device=device)
    result = wp.zeros(len(values), dtype=wp.float64, device=device)
    wp.launch(kernel=evaluate, dim=len(values), inputs=[data, result], device=device)
    return result.numpy()


def test_independent_continuous_ode_reference(device):
    # One launch covers the distinct regimes of dq/dt = a - b q |q|.
    # Each row is (initial discharge, forcing, drag, duration).
    values = [
        (0.0, 0.0, 0.0, 2.0),  # still water
        (-0.1, 2.0, 0.0, 0.3),  # frictionless reversal
        (3.0, 0.0, 2.0, 2.0),  # pure drag
        (0.0, -2.0, 0.1, 0.3),  # acceleration from rest
        (1.0, 2.0, 2.0, 2.0),  # equilibrium
        (-3.0, -2.0, 2.0, 0.3),  # relaxation from above equilibrium speed
        (0.1, 2.0, 0.1, 0.05),  # acceleration below equilibrium
        (-3.0, 2.0, 2.0, 0.05),  # opposing force before reversal
        (3.0, -2.0, 2.0, 2.0),  # opposing force after reversal
    ]

    def equation(time, state, forcing, drag):
        return forcing - drag * state * abs(state)

    expected = []
    for q, a, b, dt in values:
        ref = solve_ivp(equation, (0.0, dt), [q], args=(a, b), method="DOP853", rtol=3e-13, atol=2e-14)
        assert ref.success
        expected.append(ref.y[0, -1])
    np.testing.assert_allclose(compute(values=values, device=device), expected, rtol=2e-11, atol=2e-12)


def test_production_frozen_pressure_from_rest_and_donor_conservation(device):
    model = create(
        bed=np.zeros((5, 10)), factor=5, device=device, method='none', momentum_integration='analytic'
    )
    model.set_water_depth(depth=np.array([[0.002, 0.001]]))
    model._component_coefficients()
    d = model._ec_d.numpy()
    r = model._ec_r.numpy()
    head = model._ec_forcing.numpy()
    dt = 0.1
    a = float(model.gravity) * head / d
    b = float(model.gravity) * r / d
    expected = np.sqrt(abs(a) / b) * np.tanh(np.sqrt(abs(a) * b) * dt) * np.sign(a)
    model.step(fixed_dt=dt)
    np.testing.assert_allclose(model._ec_proposed.numpy(), expected, rtol=STATE_RTOL, atol=STATE_ATOL)
    state = model.get_component_state()
    assert state['volume_m3'].min() >= 0.0
    assert abs(state['volume_m3'].sum(dtype=np.float64) - model.initial_volume) < VOLUME_ATOL
    # Exact frozen integration bounds acceleration by the Manning equilibrium.
    assert np.all(abs(model._ec_proposed.numpy()) <= np.sqrt(abs(a) / b) * (1 + STATE_RTOL))


def test_tolerance_refinement_resolves_momentum_from_rest(device):
    # Three flat 2 m squares with two shared faces. For width and length
    # both 2 m the pressure term is g*h*delta_h and the Manning drag is
    # g*n²*Q*abs(Q)/(2*h**(7/3)), using the deeper adjacent water column.
    initial = np.array([0.10, 0.05, 0.02])
    duration = 2.0
    gravity, roughness = 9.80665, 0.03

    def rates(time, state):
        h, q = state[:3], state[3:]
        depth = np.maximum(h[:-1], h[1:])
        dh = np.array([-q[0], q[0] - q[1], q[1]]) / 4.0
        drag = roughness**2 * q * np.abs(q) / (2.0 * depth ** (7.0 / 3.0))
        dq = gravity * (depth * (h[:-1] - h[1:]) - drag)
        return np.concatenate((dh, dq))

    reference = solve_ivp(
        rates, (0.0, duration), np.r_[initial, 0.0, 0.0], method="DOP853", rtol=1.0e-12, atol=1.0e-14
    )
    assert reference.success
    exact_volume = 4.0 * reference.y[:3, -1]
    exact_q = reference.y[3:, -1]
    errors = []
    updates = []
    for tolerance in (1.0e-3, 1.0e-6, 1.0e-8):
        solver = create(
            bed=np.zeros((2, 6)),
            factor=2,
            device=device,
            method="none",
            maximum_dt=0.2,
            momentum_integration="analytic",
        )
        solver.configure_temporal_accuracy(
            stage_atol_m=tolerance,
            discharge_atol_m3_s=tolerance,
            relative_tolerance=tolerance,
            coefficient_relative_tolerance=0.05,
            max_attempts=64,
            estimator="embedded",
            defect_evaluation="analytic",
            wave_proposal_fraction=0.8,
        )
        solver.set_water_depth(depth=initial[None, :])
        solver.run_device_loop(duration=duration, use_cuda_graph=device != "cpu")
        state = solver.get_component_state()
        volume = state["volume_m3"]
        discharge = state["discharge_m3_per_s"]
        assert abs(volume.sum() - 4.0 * initial.sum()) < 1.0e-12
        errors.append((np.max(abs(discharge - exact_q)), np.max(abs(volume - exact_volume))))
        updates.append(solver.temporal_accuracy_statistics()["accepted_hydraulic_updates"])
    assert np.all(np.diff(errors, axis=0) < 0.0)
    assert errors[-1][0] < 3.0e-6  # m³/s
    assert errors[-1][1] < 3.0e-5  # m³
    assert updates[2] > updates[1] > updates[0]
