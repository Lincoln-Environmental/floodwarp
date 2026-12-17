"""Independent fixed-schedule native FV1 plus transport forward runs."""

import numpy as np
import pytest
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.sediment import advance_floodwarp_sediment_step, create_sediment_transport
from floodwarp.transport import advance_floodwarp_step, create_solute_transport
from floodwarp.transport_adjoint import FV1TransportStep, FV1TransportTrajectory


def physical(
    sediment,
    eps=0.0,
    nx=8,
    ny=4,
    implicit=False,
    trajectory=0,
    device="cpu",
    raw=False,
    method=FullSWESolver,
    mode="sparse",
    graded=False,
):
    rng = np.random.default_rng(320)
    shape = (ny, nx)
    n = nx * ny
    dx, dy = (np.linspace(0.9, 1.5, nx), np.linspace(0.8, 1.0, ny)) if graded else (1.2, 0.9)
    area = np.outer(dy, dx).ravel() if graded else 1.20 * 0.90
    bed = rng.uniform(-0.01, 0.01, shape)
    q = np.column_stack(
        [rng.uniform(0.10, 0.22, n), rng.uniform(-0.03, 0.03, n), rng.uniform(-0.02, 0.02, n)]
    )
    fields = {
        "q": rng.normal(size=q.shape) * 0.04,
        "rain_rates": rng.normal(size=3) * 0.01,
        "manning": rng.normal(size=n) * 0.015,
        "multiplier": rng.normal(size=n) * 0.3,
        "infil": rng.normal(size=n) * 0.002,
        "concentration": rng.normal(size=n) * 0.2,
        "mass_loading_rate": rng.normal(size=n) * 0.002,
        "injection_concentration": rng.normal(size=n) * 0.15,
    }
    manning = 0.04 + eps * fields["manning"].reshape(shape)
    h = method(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        active_mask=np.ones(shape),
        bed_elevation=bed,
        manning_n=manning,
        maximum_dt=0.02,
        device=device,
        execution_mode=mode,
    )
    h.q.assign(q + eps * fields["q"])
    h.set_rainfall_hyetograph(
        times_s=[0.0, 0.08, 1.0], rates_m_s=np.array([0.003, 0.008, 0.004]) + eps * fields["rain_rates"]
    )
    h.set_rainfall_spatial_multiplier(multiplier=1.0 + eps * fields["multiplier"].reshape(shape))
    h.set_source_rates(infil=0.002 + eps * fields["infil"].reshape(shape))
    c = (rng.uniform(0.1, 0.7, n) + eps * fields["concentration"]).reshape(1, ny, nx)
    args = dict(
        remaining_time=0.012,
        injection_concentration=0.4 + eps * fields["injection_concentration"].reshape(shape),
        mass_loading_rate=0.005 + eps * fields["mass_loading_rate"].reshape(shape),
    )
    options = (
        dict(
            method="backward_euler",
            advection="upwind",
            linear_absolute_tolerance=1e-14,
            linear_relative_tolerance=1e-13,
        )
        if implicit
        else {}
    )
    if sediment:
        fields["infiltration_transmission"] = np.full(n, 0.2)
        fields["settling_volume_rate"] = rng.normal(size=n) * 0.02 * area
        fields["erosion_coefficient"] = rng.normal(size=n) * 0.01
        fields["critical_shear_stress"] = rng.normal(size=n) * 0.01
        fields["bed_mass"] = rng.normal(size=n) * area * 0.05
        args["infiltration_transmission"] = 0.4 + eps * 0.2
        s = create_sediment_transport(
            h,
            c,
            **options,
            bed_inventory=0.2
            + eps * fields["bed_mass"].reshape(shape) / (area.reshape(shape) if graded else area),
            settling_velocity=0.02
            + eps * fields["settling_volume_rate"].reshape(shape) / (area.reshape(shape) if graded else area),
            erosion_coefficient=0.03 + eps * fields["erosion_coefficient"].reshape(shape),
            critical_shear_stress=0.1 + eps * fields["critical_shear_stress"].reshape(shape),
        )
    else:
        s = create_solute_transport(h, c, **options)
    if raw:
        args.pop("remaining_time")
        fields["mass"] = area * (fields.pop("concentration") * q[:, 0] + c.ravel() * fields["q"][:, 0])
        return h, s, args, fields
    target_time = 0.073 if trajectory else args["remaining_time"]
    if eps:
        while h.time < target_time:
            args["remaining_time"] = target_time - h.time
            if sediment:
                advance_floodwarp_sediment_step(h, s, manning_n=manning, device_resident=True, **args)
            else:
                advance_floodwarp_step(h, s, device_resident=True, **args)
        assert s.accepted_steps == h.steps == (4 if trajectory else 1)
        return s.snapshot()
    if trajectory:
        args.pop("remaining_time")
        op = FV1TransportTrajectory(h, s, end_time=target_time, checkpoint_budget=trajectory, **args)
        fields["mass"] = area * (fields.pop("concentration") * q[:, 0] + c.ravel() * fields["q"][:, 0])
    else:
        op = FV1TransportStep(h, s, **args)
    assert h.time == 0.0 and s.current_time == 0.0
    return op, fields


def test_live_fv1_transport_derivative():
    sediment, implicit = (True, True)
    graded = True
    op, fields = physical(sediment, implicit=implicit, graded=graded)
    rng = np.random.default_rng(55)
    weights = {k: rng.normal(size=v.shape) for k, v in op.values.items()}
    grad = op.vjp(weights)
    tangent = op.jvp(fields)
    np.testing.assert_allclose(
        sum(v.numpy() @ weights[k] for k, v in tangent.items()),
        sum(np.sum(grad[k].numpy() * d) for k, d in fields.items()),
        atol=2e-12,
        rtol=2e-12,
    )
    names = {
        "mass": "solute_mass",
        "bed_mass": "bed_mass",
        "concentration": "concentration",
        "erosion": "eroded_mass",
        "deposition": "deposited_mass",
    }
    target = {"concentration": rng.normal(size=op.n)}
    scale = {"concentration": weights["concentration"]}
    objective, gradient = op.objective_gradient(target, scale)
    slope = sum(np.sum(gradient[k].numpy() * d) for k, d in fields.items())
    errors = []
    for h in (2e-5, 2e-6):
        plus = physical(sediment, h, implicit=implicit, graded=graded)
        minus = physical(sediment, -h, implicit=implicit, graded=graded)
        residual = (plus["concentration"].ravel() - target["concentration"]) * scale["concentration"]
        errors.append(abs(0.5 * (residual @ residual) - objective - h * slope))
        for key in tangent:
            field = names[key]
            reference = (plus[field] - minus[field]).ravel() / (2 * h)
            np.testing.assert_allclose(tangent[key].numpy(), reference, atol=1e-9, rtol=5e-7)
    assert errors[-1] < 0.03 * errors[0] + 2e-14


def test_trajectory_checks_live_terminal_state_once_and_restores_on_error():
    initial, directions = physical(True, trajectory=2)
    h, tracer = initial.h, initial.tracer
    entry_q = h.q.numpy().copy()
    entry_mass = tracer.backend.mass.numpy().copy()
    endpoint = 0.073
    checked = []

    def check_output(time):
        assert time == h.time == tracer.current_time == endpoint
        np.testing.assert_array_equal(tracer.backend.mass.numpy(), initial.values["mass"].numpy())
        checked.append(time)

    def reject_output(time):
        check_output(time)
        raise ValueError("Failed terminal check")

    op = FV1TransportTrajectory(h, tracer, end_time=endpoint, check_output=check_output, **initial.options)
    op.replay()
    op.jvp(directions)
    op.vjp({"mass": np.ones(op.n)})
    assert checked == [endpoint]
    with pytest.raises(ValueError, match="Failed terminal check"):
        FV1TransportTrajectory(h, tracer, end_time=endpoint, check_output=reject_output, **initial.options)
    assert checked == [endpoint, endpoint]
    assert h.time == tracer.current_time == 0.0
    np.testing.assert_array_equal(h.q.numpy(), entry_q)
    np.testing.assert_array_equal(tracer.backend.mass.numpy(), entry_mass)
