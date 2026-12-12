"""Real Hancock timing and fixed-grid versus adaptive checks. Run from the repository root."""
import json
import resource
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.fv2_solver import HancockSolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation, _Step


def channel(ny, nx, device, mode, perturb=0., maximum_dt=.05, duration=1., channel_rain=False):
    y, x = np.indices((ny, nx))
    offset = np.abs(y - ny//2)
    wet = offset <= ny//8
    bed = .001*(nx-x) + np.where(wet, 0., .7+.02*offset)
    n = .032+.001*np.sin(.19*x+.12*y)
    direction = .005*np.cos(.4*x+.31*y)
    s = HancockSolver(nx=nx, ny=ny, dx=1., dy=1., active_mask=np.ones_like(wet),
                      bed_elevation=bed, manning_n=n+perturb*direction, device=device,
                      maximum_dt=maximum_dt, execution_mode=mode, manning_precision="fp64")
    h = np.where(wet, .4+.005*np.sin(.3*x+.1*y), 0.)
    s.q.assign(np.stack([h, .33*h, .001*h], axis=-1).reshape(-1, 3))
    types = np.zeros((ny, nx+1), int)
    types[wet[:, 0], 0] = 3
    types[wet[:, -1], -1] = 2
    s.set_boundary_type_qx(boundary_type=types)
    s.set_boundary_stage_qx(stage=np.full(types.shape, .46+.001*nx))
    knots = max(11, int(np.ceil(4*duration))+1)
    s.set_rainfall_hyetograph(times_s=np.arange(knots)*.25,
                              rates_m_s=np.resize([0., .00002], knots))
    if channel_rain:
        s.set_rainfall_spatial_multiplier(multiplier=wet.astype(float))
    return s, direction.ravel()


def simulate(s, target):
    while s.time < target:
        s.step(remaining_time=target-s.time)


def elapsed(start, device):
    wp.synchronize_device(device)
    return perf_counter()-start


def measure(ny, nx, mode, *, device="cpu", duration=1., maximum_dt=.05, checkpoints=5,
            perturbation=1.e-4, channel_rain=False):
    node = ny//2*nx+2
    rows = [Observation(duration, [node])]
    t = perf_counter()
    s, d = channel(ny, nx, device, mode, maximum_dt=maximum_dt, duration=duration,
                   channel_rain=channel_rain)
    preparation = elapsed(t, device)
    t = perf_counter()
    simulate(s, duration)
    forward = elapsed(t, device)
    s, d = channel(ny, nx, device, mode, maximum_dt=maximum_dt, duration=duration,
                   channel_rain=channel_rain)
    t = perf_counter()
    m = HydraulicLinearization(s, rows, checkpoint_budget=checkpoints)
    setup = elapsed(t, device)
    t = perf_counter()
    # Time a stand-alone gradient first. A JVP can initialise checkpoints
    # for a subsequent transpose product and would bias this measurement.
    grad = m.vjp([1.], fields=["manning"])["manning"]
    adjoint = elapsed(t, device)
    t = perf_counter()
    jvp = m.jvp({"manning": d})[0]
    tangent = elapsed(t, device)
    np.testing.assert_allclose(grad @ d, jvp, atol=2.e-12)
    results = []
    eps = float(perturbation)
    if not np.isfinite(eps) or eps <= 0.:
        raise ValueError("Use a positive finite perturbation")
    for sign in (-1, 1):
        s, _ = channel(ny, nx, device, mode, sign*eps, maximum_dt, duration, channel_rain)
        frozen = _Step(s, m.schedule)
        for key, field in frozen.state.items():
            wp.copy(field, s._fields[key])
        for i in range(len(m.schedule)):
            frozen.advance(i)
            ctrl = frozen.ctrl.numpy()
            if ctrl[7] or ctrl[2] > ctrl[17]:
                raise ArithmeticError("Perturbed frozen step violates a forward limit")
        simulate(s, duration)
        results.append([s.q.numpy()[node, 0], frozen.f["q"].numpy()[node, 0]])
    adaptive_fd, frozen_fd = (np.array(results[1])-results[0])/(2*eps)
    return dict(device=device, mode=mode, channel_rain=channel_rain, duration=duration, maximum_dt=maximum_dt,
                cells=nx*ny, parameters=nx*ny, prepare_s=preparation, forward_s=forward,
                forward_and_linearise_s=setup, tangent_s=tangent, adjoint_s=adjoint,
                objective_gradient_s=setup+adjoint, adjoint_over_forward=adjoint/forward,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                jvp=float(jvp), perturbation=eps, adaptive_fd=float(adaptive_fd), frozen_fd=float(frozen_fd),
                replay_error=float(np.max(np.abs(m.predictions-m.replay()))), **m.diagnostics)


if __name__ == "__main__":
    # Warm kernel compilation on a different, small problem.
    measure(8, 32, "dense", duration=.1)
    for grid in [(32, 128, "dense"), (64, 256, "tiles")]:
        print(json.dumps(measure(*grid)), flush=True)
    print(json.dumps(measure(32, 128, "sparse", maximum_dt=.5)), flush=True)

