"""Continuous inflow with daily rainfall on a reduced lowland CPU grid.

Run from the FloodWarp checkout with python -m benchmarks.hancock_month.
The spatial scale, storms and step cap differ from validation.hancock_channel.
"""
from time import perf_counter
import resource

import numpy as np

from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation
from validation.hancock_channel import channel


def model(mode, days, scale, *, device="cpu"):
    s, river = channel(nx=16, ny=12, mode=mode, device=device, spacing=1000.,
                       grade=2.e-5, maximum_dt=60., roughness_scale=scale, manning_precision="fp64")
    times, rates = [0.], [0.]
    for day in range(days):
        start = (day+.5)*86400.
        times.extend([start, start+600., start+1200., start+1800.])
        peak = (48., 90., 48.)[day % 3]
        rates.extend([0., peak, peak, 0.])
    times.append(days*86400.)
    rates.append(0.)
    s.set_rainfall_hyetograph(times_s=np.array(times), rates_m_s=np.array(rates)/3.6e6)
    return s, river


def run(mode, days=30, budget=256, eps=1.e-6):
    start = perf_counter()
    times = [3600., 44100., days*86400.]
    ids = [82, 90, 58]
    rows = [Observation(t, ids) for t in times]
    solver, river = model(mode, days, 1.)
    direction = solver._fields["manning"].numpy().copy()
    build = perf_counter()-start
    start = perf_counter()
    op = HydraulicLinearization(solver, rows, checkpoint_budget=budget, device_loop=True)
    record = perf_counter()-start
    water = solver.cumulative_accounting()
    if (water["boundary_inflow"] <= 0. or water["boundary_outflow"] <= 0.
            or abs(water["residual"]) > 1.e-9 * solver.initial_volume):
        raise ArithmeticError(water)
    print(mode, days, build, record, op.length, water, op.predictions, flush=True)
    start = perf_counter()
    tangent = op.jvp({"manning": direction})
    jvp = perf_counter()-start
    # The tangent propagates primal and derivative states in lockstep.
    np.testing.assert_array_equal(op.step.f["q"].numpy(), solver.q.numpy())
    weights = np.linspace(.5, 1.5, len(tangent))
    start = perf_counter()
    grad = op.vjp(weights, fields=["manning"])["manning"]
    vjp = perf_counter()-start
    np.testing.assert_allclose(tangent @ weights, direction @ grad, atol=1.e-11, rtol=1.e-10)
    print(mode, "jvp", jvp, "vjp", vjp, op.diagnostics, tangent, flush=True)
    data = []
    durations = []
    for factor in (1.+eps, 1.-eps):
        trial, _ = model(mode, days, factor)
        output = []
        start = perf_counter()
        for end in times:
            trial.run_device_loop(duration=end-trial.time, use_cuda_graph=False)
            output.extend(trial.q.numpy()[ids, 0])
        durations.append(perf_counter()-start)
        data.append(np.asarray(output))
    fd = (data[0]-data[1])/(2.*eps)
    error = np.linalg.norm(tangent-fd)/np.linalg.norm(fd)
    print(dict(mode=mode, days=days, shape=river.shape, parameters=direction.size,
               preparation=build, forward=durations, record=record, tangent=jvp,
               reverse=vjp, gradient=record+vjp, ratio=vjp/durations[0],
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               relative_error=error, eps=eps), fd, flush=True)
    return op.predictions, tangent, grad


if __name__ == "__main__":
    dense = run("dense")
    hybrid = run("hybrid")
    for expected, actual in zip(dense, hybrid, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-13)


def weekly_forward(device, weeks=6):
    """Weekly snapshots of continuous baseflow and daily storms on the reduced grid."""
    start = perf_counter()
    solver, _ = model("dense", 7*weeks, 1., device=device)
    report = dict(construct=perf_counter()-start, stats=[], budget=[])
    fields, volumes = [], []
    try:
        if device.startswith("vulkan") or device == "rust:cpu":
            report["settings"] = solver.prepare()
        report["prepare"] = perf_counter()-start-report["construct"]
        for _ in range(weeks):
            stats = solver.run_device_loop(duration=7*86400.)
            report["stats"].append(stats)
            sampling = perf_counter()
            fields.append(solver.get_conservative_state())
            volumes.append(solver.get_cumulative_face_volumes()["qx"])
            report["budget"].append(solver.cumulative_accounting())
            stats["extraction"] = perf_counter()-sampling
        return report, np.array(fields), np.array(volumes), solver.get_max_water_depth()
    finally:
        if device.startswith("vulkan") or device == "rust:cpu":
            solver.close()
