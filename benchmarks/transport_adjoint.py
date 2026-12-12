"""Native full-SWE water receipts with one conservative tracer on a wet slope.

Run from a FloodWarp checkout with its package installed. Construction and
linearisation timings are separate from repeated JVP/VJP timings. Forward
calls use the public transaction on prepared native states. The first
transaction cost, including device geometry preparation, is reported too.
"""
import argparse
import json
import resource
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import FV2Solver, HancockSolver
from floodwarp.sediment import advance_floodwarp_sediment_step, create_sediment_transport
from floodwarp.transport import advance_floodwarp_step, create_solute_transport
from floodwarp.transport_adjoint import SurfaceTransportStep, SurfaceTransportTrajectory


def build(args, shape, step=0.0):
    ny, nx = shape
    y, x = np.indices(shape)
    rng = np.random.default_rng(7219)
    bed = 0.001 * (nx - x) + 0.01 * np.cos(0.1 * y)
    depth = 0.23 + 0.03 * np.sin(0.05 * x) * np.cos(0.03 * y)
    direction = {
        "manning": rng.normal(size=shape) * 0.008,
        "concentration": rng.normal(size=shape) * 0.03,
    }
    manning = 0.037 + step * direction["manning"]
    solver = {"fv1": FullSWESolver, "hancock": HancockSolver, "fv2": FV2Solver}[args.hydraulics]
    hydraulic = solver(
        nx=nx, ny=ny, dx=1.2, dy=0.9, bed_elevation=bed,
        active_mask=np.ones(shape), manning_n=manning, maximum_dt=0.02,
        device=args.device, execution_mode=args.mode,
    )
    hydraulic.set_water_depth(depth=depth)
    hydraulic.set_momentum(hu=0.10 * depth, hv=0.01 * depth)
    hydraulic.set_source_rates(infil=np.full(shape, 0.0001))
    hydraulic.set_rainfall_hyetograph(times_s=[0.0, 1.0, 2.0], rates_m_s=[0.0005, 0.001, 0.0])
    initial = 0.1 + 0.3 * np.exp(-((x - nx / 3)**2 + (y - ny / 2)**2) / nx)
    initial += rng.uniform(0.0, 0.01, shape) + step * direction["concentration"]
    method = {}
    if args.implicit:
        method = dict(method="backward_euler", advection="upwind", linear_relative_tolerance=1e-12)
    if args.tracer_dt:
        method["maximum_time_step"] = args.tracer_dt
    packet = dict(remaining_time=0.01, injection_concentration=0.025, dispersion=args.dispersion)
    if args.sediment:
        tracer = create_sediment_transport(
            hydraulic, initial[None], bed_inventory=0.15, settling_velocity=0.001,
            erosion_coefficient=0.01, critical_shear_stress=0.08, **method,
        )
        packet["infiltration_transmission"] = 0.4
    else:
        tracer = create_solute_transport(hydraulic, initial[None], **method)
    return hydraulic, tracer, packet, direction


def timed(device, callback, *args, **kwargs):
    wp.synchronize_device(device)
    start = perf_counter()
    result = callback(*args, **kwargs)
    wp.synchronize_device(device)
    return result, 1000.0 * (perf_counter() - start)


def advance(args, hydraulic, tracer, packet):
    end = args.end_time or packet["remaining_time"]
    options = dict(packet)
    while hydraulic.time < end:
        options["remaining_time"] = end - hydraulic.time
        if args.sediment:
            advance_floodwarp_sediment_step(
                hydraulic, tracer, manning_n=hydraulic._fields["manning"], device_resident=True, **options,
            )
        else:
            advance_floodwarp_step(hydraulic, tracer, device_resident=True, **options)
        if tracer.accepted_steps != hydraulic.steps and not args.end_time:
            raise AssertionError("The timing case must take one tracer step per water step")


def prepared(args, hydraulic, tracer, packet):
    hs, ts = hydraulic.capture_device_state(), tracer.checkpoint()
    _, first = timed(args.device, advance, args, hydraulic, tracer, packet)
    hydraulic.restore_device_state(state=hs)
    tracer.restore(ts)
    return first


def forward(args, shape, step):
    hydraulic, tracer, packet, _ = build(args, shape, step)
    prepared(args, hydraulic, tracer, packet)
    _, elapsed = timed(args.device, advance, args, hydraulic, tracer, packet)
    return tracer.backend.accepted.numpy().copy(), elapsed


def run(args, shape):
    (hydraulic, tracer, packet, direction), construction = timed(args.device, build, args, shape)
    first = prepared(args, hydraulic, tracer, packet)
    if args.end_time:
        options = dict(packet)
        options.pop("remaining_time")
        op, linearisation = timed(
            args.device, SurfaceTransportTrajectory, hydraulic, tracer,
            end_time=args.end_time, checkpoint_budget=args.checkpoint_budget, **options,
        )
        direction["mass"] = direction.pop("concentration").ravel() * tracer.backend.water.numpy()
    else:
        op, linearisation = timed(args.device, SurfaceTransportStep, hydraulic, tracer, **packet)
    d = {k: wp.array(v.ravel(), dtype=wp.float64, device=args.device) for k, v in direction.items()}
    values = op.values["concentration"].numpy().copy()
    weights = {"concentration": wp.full(values.size, 1.0, dtype=wp.float64, device=args.device)}
    targets = {"concentration": wp.full(values.size, 0.05, dtype=wp.float64, device=args.device)}
    # Benchmark the issued production transaction, independent of the trial.
    baseline, forward_ms = forward(args, shape, 0.0)
    np.testing.assert_allclose(values, baseline, rtol=1e-11, atol=1e-12)
    fields = op.jvp(d)
    tangent = fields["concentration"].numpy().copy()
    op.vjp(weights)
    objective, grad = op.objective_gradient(targets, weights)
    slope = sum(direction[k].ravel() @ grad[k].numpy() for k in d)
    duality = abs(slope - tangent @ (values - 0.05))
    h = args.perturbation
    plus, high_ms = forward(args, shape, h)
    minus, low_ms = forward(args, shape, -h)
    reference = (plus - minus) / (2 * h)
    error = np.linalg.norm(tangent - reference) / np.linalg.norm(reference)
    if error > 1e-5 or duality > 1e-9 * max(abs(slope), 1.0):
        raise ArithmeticError(f"Gradient failed. Directional error {error}, duality error {duality}")
    result = dict(
        device=args.device, sediment=args.sediment, cells=int(np.prod(shape)),
        hydraulics=args.hydraulics, execution_mode=args.mode, dispersion=args.dispersion,
        parameters=2 * int(np.prod(shape)), method=tracer.method, objective=objective,
        construction_ms=construction, linearisation_with_forward_ms=linearisation,
        relative_directional_error=float(error), objective_duality_error=float(duality),
        first_transaction_ms=first, perturbation=h,
        forward_ms=median([forward_ms, high_ms, low_ms]),
        two_fd_forwards_ms=high_ms + low_ms,
    )
    for name, callback, inputs in (
        ("jvp_ms", op.jvp, (d,)), ("vjp_ms", op.vjp, (weights,)),
        ("objective_gradient_ms", op.objective_gradient, (targets, weights)),
    ):
        samples = [timed(args.device, callback, *inputs)[1] for _ in range(args.repeats)]
        result[name] = median(samples)
    if args.end_time:
        result.update(op.diagnostics)
        result["hydraulic_method"] = op.diagnostics["method"]
        result["method"] = tracer.method
    result["objective_with_linearisation_ms"] = linearisation + result["objective_gradient_ms"]
    result["adjoint_over_forward"] = result["vjp_ms"] / result["forward_ms"]
    result["process_peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--perturbation", type=float, default=2e-7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--hydraulics", default="fv1", choices=("fv1", "hancock", "fv2"))
    parser.add_argument("--mode", default="sparse", choices=("sparse", "dense", "hybrid", "dynamic", "tiles"))
    parser.add_argument("--dispersion", type=float, default=0.)
    parser.add_argument("--tracer-dt", type=float, help="Maximum tracer time step with --end-time")
    parser.add_argument("--checkpoint-budget", type=int, default=4)
    parser.add_argument("--sediment", action="store_true")
    parser.add_argument("--implicit", action="store_true")
    arguments = parser.parse_args()
    if arguments.tracer_dt is not None and (arguments.tracer_dt <= 0 or not arguments.end_time):
        parser.error("Use a positive --tracer-dt with --end-time")
    wp.init()
    # Warm up compilation and allocator on the same physical kernels.
    run(arguments, (4, 8))
    run(arguments, (arguments.ny, arguments.nx))
