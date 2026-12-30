# SPDX-License-Identifier: AGPL-3.0-only
"""Short synthetic inverse problem with gravity projection on a smooth pool."""
from time import perf_counter

import numpy as np

from examples.orton_bradley.spatial_adjoint import interpolation, prior_precision
from floodwarp import create_overland_solver
from floodwarp.hydraulic_adjoint import Observation


def fit_pool(device, *, iterations=20, before_run=None, optimizer=None, fixed_clock=False):
    """Estimate spatial log multipliers and withhold the final observation time.

    With fixed_clock, derive the accepted schedule at the neutral prior.
    Recompute all trial states on that clock, rejecting unstable evaluations.
    """
    if optimizer is None:
        from model_optimizer.adjoint import calibrate_adjoint
        optimizer = calibrate_adjoint

    started = perf_counter()
    ny, nx = 24, 48
    shape = ny, nx
    y, x = np.indices(shape)
    u, v = np.pi*(x+.5)/nx, np.pi*(y+.5)/ny
    # Smooth circulation, with zero normal flow at each wall.
    hu = .020*np.sin(u)*np.cos(v)
    hv = -.010*np.cos(u)*np.sin(v)
    rng = np.random.default_rng(7228)
    bed = .001*np.cos(u)*np.cos(v)
    active = np.arange(nx*ny)
    mapping = interpolation(shape, active, 12)
    count = mapping.shape[1]
    nodes = rng.choice(active, size=64, replace=False)
    train, held = nodes[:40], nodes[40:]
    times = (1.56, 3.12, 4.68)
    rows = []
    for t in times:
        sites = train if t < times[-1] else held
        for component in range(3):
            rows.append(Observation(t, sites, "q", component))
    weight = np.zeros(3*(2*len(train)+len(held)))
    weight[:6*len(train)] = 1.e6
    reference = np.array([.075, 8.e-6])[:, None]
    log_truth = np.array([.2*np.cos(u)*np.cos(v), .25*np.sin(2*u+v)]).reshape(2, -1)
    trials = []
    with create_overland_solver(device=device, nx=nx, ny=ny, dx=1., dy=1., bed_elevation=bed,
                                active_mask=x >= 0, implicit_gravity=True, local_switching=False,
                                manning_precision="fp64", explicit_maximum_dt=.39) as model:
        model.set_water_depth(depth=1.-bed+.00001*rng.normal(size=shape))
        model.set_momentum(hu=hu, hv=hv)
        model.set_source_rates(rain=np.full(shape, 1.e-5))
        built = perf_counter()
        settings = model.prepare(linearize=True)
        root = model.capture_device_state()
        prepared = perf_counter()

        def bind(log_values):
            model.restore_device_state(state=root)
            physical = reference*np.exp(log_values)
            model.set_manning(manning_n=physical[0].reshape(shape))
            model.set_source_rates(infil=physical[1].reshape(shape))
            return physical

        def record():
            return model.record_trajectory(rows, checkpoint_budget=1, linearize=True)

        bind(log_truth)
        with record() as truth:
            target = truth.predictions.copy()
            clock = truth.schedule.copy()
            if truth.diagnostics["pressure_steps"] != len(clock):
                raise ArithmeticError("Expected projection on every accepted step")
        generated = perf_counter()
        prior = None
        if fixed_clock:
            bind(np.zeros_like(log_truth))
            prior = record()
            clock = prior.schedule.copy()
        warmed = perf_counter()

        def evaluate(parameters, observed, weights):
            if before_run is not None:
                before_run(len(trials), 0.)
            t0 = perf_counter()
            logs = (mapping @ parameters.reshape(2, count).T).T
            if prior is None:
                factors = bind(logs)
                t1 = perf_counter()
                evaluation = record()
            else:
                factors = reference*np.exp(logs)
                fields = dict(manning=factors[0].reshape(shape), infil=factors[1].reshape(shape))
                t1 = perf_counter()
                evaluation = prior.linearized_trial(fields)
            with evaluation as trajectory:
                if trajectory.diagnostics["pressure_steps"] != len(clock):
                    raise ArithmeticError("Hydraulic method changed during the fit")
                np.testing.assert_array_equal(trajectory.schedule, clock)
                t2 = perf_counter()
                r = trajectory.predictions-observed
                deriv = trajectory.vjp(weights**2*r, fields=["manning", "infil"])
                t3 = perf_counter()
                g = np.stack([deriv["manning"], deriv["infil"]])
                gradient = (mapping.T @ (g*factors).T).T.ravel()
                training = r[:6*len(train)].reshape(2, 3, -1)
                validation = r[6*len(train):].reshape(3, -1)
                binding = trajectory.diagnostics.get("control_seconds", 0.)
                trials.append(dict(bind_s=t1-t0+binding, forward_s=t2-t1-binding, reverse_s=t3-t2,
                                   project_s=perf_counter()-t3,
                                   train_rms=np.sqrt(np.mean(training**2, axis=(0, 2))).tolist(),
                                   held_rms=np.sqrt(np.mean(validation**2, axis=1)).tolist(),
                                   log_rms=np.sqrt(np.mean((logs-log_truth)**2, axis=1)).tolist(),
                                   diagnostics=trajectory.diagnostics.copy()))
                prediction = trajectory.predictions.copy()
                projected = perf_counter()
            trials[-1]["restore_s"] = perf_counter()-projected
            return prediction, gradient

        try:
            result = optimizer(evaluate=evaluate, initial=np.zeros(2*count),
                               lower=np.full(2*count, -.5), upper=np.full(2*count, .5),
                               observed=target, weights=weight, prior_precision=prior_precision,
                               max_iterations=iterations)
        finally:
            if prior is not None:
                prior.close()
            root["checkpoint"].release()
        return dict(settings=settings, device=device, construction_s=built-started, preparation_s=prepared-built,
                    target_s=generated-prepared, fixed_clock=fixed_clock, clock_setup_s=warmed-generated,
                    fit_s=perf_counter()-warmed, parameters=2*count,
                    cells=nx*ny, train_sites=train.tolist(), held_sites=held.tolist(),
                    final=result.parameters.tolist(), iterations=result.iterations, history=result.history,
                    converged=result.converged, message=result.message, evaluations=trials)
