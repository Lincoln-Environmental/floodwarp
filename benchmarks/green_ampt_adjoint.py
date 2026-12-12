"""Local-inertial source kernel benchmark. No hydraulic routing is timed."""

import json
import resource
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.green_ampt_adjoint import GreenAmptSourceLinearization
from floodwarp.local_inertial_solver import LocalInertialSolver


def build(n, delta=0.):
    rng = np.random.default_rng(734223)
    shape = (n, n)
    ks = 10. ** rng.uniform(-8., -3., shape)
    psi = 10. ** rng.uniform(-2., -.05, shape)
    deficit = rng.uniform(.015, .6, shape)
    depth = 10. ** rng.uniform(-6., -.5, shape)
    depth[rng.random(shape) < .5] = 0.
    history = 10. ** rng.uniform(-5., -.05, shape)
    history[rng.random(shape) < .3] = 0.
    fields = dict(water_depth=depth, cumulative_infiltration=history,
                  rainfall_rate=10. ** rng.uniform(-8., -2., shape),
                  additional_source_rate=10. ** rng.uniform(-8., -4., shape),
                  green_ampt_ks=ks, green_ampt_psi=psi, green_ampt_delta_theta=deficit)
    direction = {k: v * rng.uniform(-.2, .2, shape) for k, v in fields.items()}
    values = {k: v + delta * direction[k] for k, v in fields.items()}
    solver = LocalInertialSolver(
        *shape, 3., 4., np.zeros(shape), np.full(shape, .03), np.ones(shape),
        infiltration_method="green_ampt", infiltration_ks_m_per_s=values["green_ampt_ks"],
        infiltration_psi_f_m=values["green_ampt_psi"], infiltration_delta_theta=values["green_ampt_delta_theta"],
        device="cpu",
    )
    solver.set_water_depth(values["water_depth"])
    solver.cumulative_infiltration.assign(values["cumulative_infiltration"])
    solver.set_source_rates(rain=values["rainfall_rate"])
    solver.set_additional_source_rate(values["additional_source_rate"])
    return solver, direction


def measure(n, dt=.7, eps=1.e-4):
    start = perf_counter()
    solver, direction = build(n)
    construction = perf_counter() - start
    start = perf_counter()
    state = GreenAmptSourceLinearization(solver, dt)
    setup = perf_counter() - start
    start = perf_counter()
    tangent = state.jvp(direction)["applied_infil"]
    jvp = perf_counter() - start
    start = perf_counter()
    gradient = state.vjp({"applied_infil": np.ones_like(tangent)})
    vjp = perf_counter() - start
    start = perf_counter()
    solver._apply_sources(wp.float64(dt), False, False)
    forward = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.testing.assert_allclose(tangent.sum(), sum(np.sum(v * gradient[k]) for k, v in direction.items()),
                               rtol=1.e-11, atol=1.e-14)
    checks = []
    for size in (eps, .3 * eps, .1 * eps):
        values = []
        depths = []
        for delta in (-size, size):
            perturbed, _ = build(n, delta)
            perturbed._apply_sources(wp.float64(dt), False, False)
            values.append(perturbed.applied_infil.numpy().copy())
            depths.append(perturbed.water_depth.numpy().copy())
            del perturbed
        fd = (values[1] - values[0]) / (2 * size)
        error = np.linalg.norm(fd - tangent) / np.linalg.norm(fd)
        worst = np.unravel_index(np.argmax(np.abs(fd - tangent)), fd.shape)
        checks.append(dict(perturbation=float(size), directional_error=float(error),
                           worst_cell=tuple(map(int, worst)), depths_m=[float(h[worst]) for h in depths]))
    return dict(cells=n*n, device="cpu", construction_s=construction, source_s=forward,
                source_and_setup_s=setup, jvp_s=jvp, vjp_s=vjp, source_gradient_s=setup+vjp,
                maxrss_kib=peak, checks=checks)


if __name__ == "__main__":
    measure(8)
    for size in (96, 384):
        print(json.dumps(measure(size)), flush=True)
