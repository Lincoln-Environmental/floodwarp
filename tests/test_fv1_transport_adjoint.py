"""Independent fixed-schedule native FV1 plus transport forward runs."""

import numpy as np
import pytest
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, HancockSolver
from floodwarp.sediment import advance_floodwarp_sediment_step, create_sediment_transport
from floodwarp.transport import advance_floodwarp_step, create_solute_transport
from floodwarp.transport_adjoint import FV1TransportStep, FV1TransportTrajectory, Observation, SurfaceTransportTrajectory


def physical(sediment, eps=0.0, nx=8, ny=4, implicit=False, trajectory=0, device="cpu", raw=False,
             method=FullSWESolver, mode="sparse", graded=False):
    rng = np.random.default_rng(320)
    shape = (ny, nx)
    n = nx * ny
    dx, dy = (np.linspace(.9, 1.5, nx), np.linspace(.8, 1., ny)) if graded else (1.2, .9)
    area = np.outer(dy, dx).ravel() if graded else 1.20 * .90
    bed = rng.uniform(-0.01, 0.01, shape)
    q = np.column_stack([rng.uniform(0.10, 0.22, n), rng.uniform(-0.03, 0.03, n),
                         rng.uniform(-0.02, 0.02, n)])
    fields = {
        "q": rng.normal(size=q.shape) * 0.04, "rain_rates": rng.normal(size=3) * 0.01,
        "manning": rng.normal(size=n) * 0.015, "multiplier": rng.normal(size=n) * 0.3,
        "infil": rng.normal(size=n) * 0.002, "concentration": rng.normal(size=n) * 0.2,
        "mass_loading_rate": rng.normal(size=n) * 0.002,
        "injection_concentration": rng.normal(size=n) * 0.15,
    }
    manning = 0.04 + eps * fields["manning"].reshape(shape)
    h = method(nx=nx, ny=ny, dx=dx, dy=dy, active_mask=np.ones(shape),
                      bed_elevation=bed, manning_n=manning, maximum_dt=0.02,
                      device=device, execution_mode=mode)
    h.q.assign(q + eps * fields["q"])
    h.set_rainfall_hyetograph(times_s=[0.0, 0.08, 1.0],
                             rates_m_s=np.array([0.003, 0.008, 0.004]) + eps * fields["rain_rates"])
    h.set_rainfall_spatial_multiplier(multiplier=1.0 + eps * fields["multiplier"].reshape(shape))
    h.set_source_rates(infil=0.002 + eps * fields["infil"].reshape(shape))
    c = (rng.uniform(0.1, 0.7, n) + eps * fields["concentration"]).reshape(1, ny, nx)
    args = dict(remaining_time=0.012,
                injection_concentration=0.4 + eps * fields["injection_concentration"].reshape(shape),
                mass_loading_rate=0.005 + eps * fields["mass_loading_rate"].reshape(shape))
    options = dict(method="backward_euler", advection="upwind",
                   linear_absolute_tolerance=1e-14, linear_relative_tolerance=1e-13) if implicit else {}
    if sediment:
        fields["infiltration_transmission"] = np.full(n, 0.2)
        fields["settling_volume_rate"] = rng.normal(size=n) * 0.02 * area
        fields["erosion_coefficient"] = rng.normal(size=n) * 0.01
        fields["critical_shear_stress"] = rng.normal(size=n) * 0.01
        fields["bed_mass"] = rng.normal(size=n) * area * 0.05
        args["infiltration_transmission"] = 0.4 + eps * 0.2
        s = create_sediment_transport(
            h, c, **options, bed_inventory=0.2 + eps * fields["bed_mass"].reshape(shape) / (area.reshape(shape) if graded else area),
            settling_velocity=0.02 + eps * fields["settling_volume_rate"].reshape(shape) / (area.reshape(shape) if graded else area),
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
        fields["mass"] = area * (
            fields.pop("concentration") * q[:, 0] + c.ravel() * fields["q"][:, 0]
        )
    else:
        op = FV1TransportStep(h, s, **args)
    assert h.time == 0.0 and s.current_time == 0.0
    return op, fields


@pytest.mark.parametrize("sediment,implicit", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("graded", [False, True])
def test_live_fv1_transport_derivative(sediment, implicit, graded):
    op, fields = physical(sediment, implicit=implicit, graded=graded)
    rng = np.random.default_rng(55)
    weights = {k: rng.normal(size=v.shape) for k, v in op.values.items()}
    grad = op.vjp(weights)
    tangent = op.jvp(fields)
    np.testing.assert_allclose(
        sum(v.numpy() @ weights[k] for k, v in tangent.items()),
        sum(np.sum(grad[k].numpy() * d) for k, d in fields.items()), atol=2e-12, rtol=2e-12,
    )
    names = {"mass": "solute_mass", "bed_mass": "bed_mass", "concentration": "concentration",
             "erosion": "eroded_mass", "deposition": "deposited_mass"}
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


@pytest.mark.parametrize("sediment,budget", [(False, 1), (True, 2), (False, 4)])
def test_checkpointed_terminal_inventory(sediment, budget):
    op, d = physical(sediment, trajectory=budget)
    for key, field in op.replay().items():
        np.testing.assert_array_equal(field.numpy(), op.values[key].numpy())
    rng = np.random.default_rng(448)
    weights = {k: rng.normal(size=v.shape) for k, v in op.values.items()}
    tangent = op.jvp(d)
    grad = op.vjp(weights)
    if budget == 2:
        repeated = op.vjp(weights)
        for key in grad:
            np.testing.assert_array_equal(grad[key].numpy(), repeated[key].numpy())
    assert op.h.time == op.tracer.current_time == 0.0
    assert op.diagnostics["linearised_steps"] == 4
    assert op.diagnostics["checkpoints"] == budget
    assert op.diagnostics["checkpoint_device_bytes"] > 0
    assert (op.diagnostics["prefix_replays"] == 0) == (budget == 4)
    np.testing.assert_allclose(
        sum(v.numpy() @ weights[k] for k, v in tangent.items()),
        sum(np.sum(grad[k].numpy() * field) for k, field in d.items()), atol=2e-12, rtol=2e-12,
    )
    h = 2e-6
    plus = physical(sediment, h, trajectory=budget)
    minus = physical(sediment, -h, trajectory=budget)
    for key, value in tangent.items():
        field = "solute_mass" if key == "mass" else key
        reference = (plus[field] - minus[field]).ravel() / (2 * h)
        np.testing.assert_allclose(value.numpy(), reference, atol=2e-9, rtol=1e-6)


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


@pytest.mark.skipif(not wp.is_cuda_available(), reason="Requires CUDA hardware")
def test_fv1_cpu_cuda_parity():
    cpu, direction = physical(True)
    cuda, _ = physical(True, device="cuda:0")
    weights = {"concentration": np.ones(cpu.n)}
    for a, b in ((cpu.values, cuda.values), (cpu.jvp(direction), cuda.jvp(direction)),
                 (cpu.vjp(weights), cuda.vjp(weights))):
        for key in a:
            np.testing.assert_allclose(a[key].numpy(), b[key].numpy(), rtol=1e-8, atol=1e-10)

@pytest.mark.parametrize("sediment", [False, True])
def test_mixed_time_observations(sediment):
    # Two partial steps and an unobserved interior step. Interleave the
    # observations and repeat a cell to exercise the additive transpose.
    first, last = .012, .065
    inventory = "bed_mass" if sediment else "mass"
    rows = [Observation(last, [5], "volume_y"), Observation(first, [8, 8], "concentration"),
            Observation(first, [7], "q", scale=1.08), Observation(last, [13], inventory),
            Observation(first, [12], "volume_x"), Observation(last, [12], "volume_x"),
            Observation(last, [14], "flux_x"), Observation(first, [17], "soil"),
            Observation(last, [9], "q", component=1), Observation(last, [10], "concentration")]
    h, s, options, direction = physical(sediment, raw=True)
    op = FV1TransportTrajectory(h, s, end_time=last, checkpoint_budget=2, observations=rows, **options)
    assert len(op.schedule) == 4
    np.testing.assert_array_equal(op.replay(), op.predictions)
    weights = np.random.default_rng(57).normal(size=op.predictions.size)
    tangent = op.jvp(direction)
    grad = op.vjp(weights)
    np.testing.assert_allclose(tangent @ weights, sum(np.sum(grad[k].numpy()*v) for k, v in direction.items()),
                               rtol=1.e-11, atol=1.e-12)
    grid = op.sample([Observation(first, [8], "concentration"), Observation(last, [9], "q", component=1)])
    np.testing.assert_array_equal(grid.replay(), op.predictions[[1, 9]])
    np.testing.assert_allclose(grid.jvp(direction), tangent[[1, 9]], atol=1.e-12)
    with pytest.raises(ValueError, match="registered"):
        op.sample([Observation(.013, [0])])
    assert h.time == s.current_time == 0.

    def forward(eps):
        water, tracer, kwargs, _ = physical(sediment, eps, raw=True)
        step = advance_floodwarp_step
        if sediment:
            step = advance_floodwarp_sediment_step
            kwargs["manning_n"] = water._fields["manning"]
        states = []
        for time in (first, last):
            while water.time < time:
                step(water, tracer, remaining_time=time-water.time, device_resident=True, **kwargs)
            fields = tracer.snapshot()
            states.append((water.get_water_depth(), *water.get_momentum(), water.get_qx(),
                           water.get_cumulative_face_volumes(), water.cumulative_infiltration_m(), fields))
        a, b = states
        mass = "bed_mass" if sediment else "solute_mass"
        return np.array([b[4]["qy"].flat[5], a[6]["concentration"].flat[8], a[6]["concentration"].flat[8],
                         a[0].flat[7]*1.08, b[6][mass].flat[13], a[4]["qx"].flat[12], b[4]["qx"].flat[12],
                         b[3].flat[14], a[5].flat[17], b[1].flat[9], b[6]["concentration"].flat[10]])

    np.testing.assert_allclose(op.predictions, forward(0.), rtol=1.e-12, atol=1.e-13)
    for eps in (2.e-5, 2.e-6):
        fd = (forward(eps) - forward(-eps))/(2*eps)
        np.testing.assert_allclose(tangent, fd, rtol=1.e-6, atol=2.e-9)


@pytest.mark.parametrize("sediment,implicit", [(False, False), (True, True)])
@pytest.mark.parametrize("subcycle", [False, True])
def test_mixing_tensor_and_filtration(sediment, implicit, subcycle):
    def run(eps):
        h, s, options, fields = physical(sediment, eps=eps, implicit=implicit, raw=True)
        if subcycle:
            s.maximum_time_step = .007
        rng = np.random.default_rng(123)
        shape = (4, 8)
        tensor = np.zeros(shape + (3, 3))
        for axis, value in (("xx", .04), ("yy", .02), ("xy", -.009)):
            i, j = ["xy".index(c) for c in axis]
            direction = rng.normal(size=shape) * .01
            fields["dispersion_" + axis] = direction.ravel()
            tensor[..., i, j] = tensor[..., j, i] = value * rng.uniform(.9, 1.1, shape) + eps * direction
        options["dispersion"] = tensor
        advance = advance_floodwarp_step
        if sediment:
            direction = rng.normal(size=shape) * .1
            options["infiltration_transmission"] = rng.uniform(.2, .8, shape) + eps * direction
            fields["infiltration_transmission"] = direction.ravel()
            advance = advance_floodwarp_sediment_step
        if eps == 0.:
            return FV1TransportTrajectory(h, s, end_time=.038, checkpoint_budget=2, **options), fields
        if sediment:
            options["manning_n"] = h._fields["manning"]
        while h.time < .038:
            advance(h, s, remaining_time=.038 - h.time, device_resident=True, **options)
        return s.snapshot()["concentration"].ravel()

    product, fields = run(0.)
    assert product.diagnostics["transport_steps"] == (6 if subcycle else 2)
    direction = product.jvp(fields)["concentration"].numpy()
    eps = 2.e-5
    total = (run(eps) - run(-eps))/(2*eps)
    np.testing.assert_allclose(direction, total, atol=5.e-10, rtol=2.e-7)
    seed = np.random.default_rng(178).normal(size=total.size)
    gradient = product.vjp({"concentration": seed})
    if subcycle:
        assert product.diagnostics["transport_checkpoints"] == 2
        assert product.diagnostics["transport_checkpoint_device_bytes"] > 0
        assert product.diagnostics["transport_prefix_replays"] > 0
        np.testing.assert_array_equal(product.replay()["concentration"].numpy(),
                                      product.values["concentration"].numpy())
    np.testing.assert_allclose(
        direction @ seed,
        sum(np.sum(gradient[key].numpy() * value) for key, value in fields.items()),
        atol=5.e-12, rtol=5.e-12,
    )


@pytest.mark.parametrize("method,mode,sediment", [
    (FullSWESolver, "sparse", False), (HancockSolver, "sparse", True), (FV2Solver, "dynamic", False),
    (HancockSolver, "hybrid", False),
])
def test_forced_open_channel(method, mode, sediment):
    def model(eps):
        h, s, options, fields = physical(sediment, eps, raw=True, method=method, mode=mode)
        kinds = np.zeros((h.ny, h.nx+1), int)
        kinds[:, 0] = 3
        h.set_boundary_type_qx(boundary_type=kinds)
        times = np.array([0., .012, .05])
        fields["levels_x"] = np.array([.04, -.02, .03])
        stages = np.array([.29, .28, .30]) + eps*fields["levels_x"]
        if method is not FullSWESolver:
            h.set_stage_series(axis="x", series=(times, stages))
        options["inflow_concentrations"] = {"xmin": .86 + .18 * eps}
        offset = (h.nx+1)*h.ny
        fields["inflow"] = np.zeros(offset + h.nx*(h.ny+1) + 2*h.q.size)
        fields["inflow"][:offset:h.nx+1] = .18
        if eps == 0.:
            if method is FullSWESolver:
                options["stage_series"] = {"x": (times, stages)}
            return SurfaceTransportTrajectory(h, s, end_time=.031, checkpoint_budget=1, **options), fields
        advance = advance_floodwarp_step
        if sediment:
            options["manning_n"] = h._fields["manning"]
            advance = advance_floodwarp_sediment_step
        while h.time < .031:
            remaining = .031 - h.time
            if method is FullSWESolver:
                h.set_boundary_stage_qx(stage=np.full(kinds.shape, np.interp(h.time, times, stages)))
                remaining = min(remaining, times[times > h.time][0]-h.time)
            advance(h, s, remaining_time=remaining, device_resident=True, **options)
        return s.snapshot()["concentration"].ravel()

    op, fields = model(0.)
    np.testing.assert_array_equal(op.replay()["concentration"].numpy(), op.values["concentration"].numpy())
    work = op.hydraulic_step
    tangent = op.jvp(fields)["concentration"].numpy().copy()
    w = np.cos(np.arange(tangent.size))
    grad = op.vjp({"concentration": w})
    np.testing.assert_allclose(tangent @ w, sum(np.sum(grad[k].numpy()*v) for k, v in fields.items()),
                               atol=3.e-11, rtol=3.e-11)
    # The native kernels and their scratch are reused across directions,
    # across timesteps, and across tangent and adjoint products.
    assert op.hydraulic_step is work
    np.testing.assert_array_equal(op.jvp({})["concentration"].numpy(), 0.)
    np.testing.assert_array_equal(op.jvp(fields)["concentration"].numpy(), tangent)
    zero = op.vjp({"concentration": np.zeros_like(w)})
    for name in fields:
        np.testing.assert_array_equal(zero[name].numpy(), 0.)
    eps = 2.e-5
    fd = (model(eps) - model(-eps))/(2.*eps)
    np.testing.assert_allclose(tangent, fd, atol=5.e-9, rtol=2.e-6)
