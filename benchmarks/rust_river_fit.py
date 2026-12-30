# SPDX-License-Identifier: AGPL-3.0-only
"""Recover spatial log Manning factors on a short fixed-clock river record."""
import argparse
import json
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from examples.orton_bradley.rust_calibration import scipy_fit
from examples.orton_bradley.spatial_adjoint import prior_precision
from floodwarp.hydraulic_adjoint import Observation
from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE, _forcing
from .rust_local_actions import observation_times


def channel_map(case, wet, spacing=200.):
    """Piecewise linear longitudinal basis on the initially wetted reach."""
    x = case.grid.centres[wet, 0] / spacing
    left = x.astype(np.int32)
    fraction = x-left
    cols = np.column_stack((left, left+1))
    values = np.column_stack((1.-fraction, fraction))
    return csr_matrix((values.ravel(), cols.ravel(), 2*np.arange(len(wet)+1)))


def rms(values):
    return float(np.sqrt(np.mean(values*values)))


def recover(*, optimizer=None, iterations=12, device="rust:cpu", integration="explicit", before_run=None,
            repeats=1, checkpoint_budget=4):
    """Use the Model Optimizers callback contract and analytic reverse actions."""
    if optimizer is None:
        from model_optimizer.adjoint import calibrate_adjoint
        optimizer = calibrate_adjoint

    if device not in ("rust:cpu", "vulkan:0") or integration not in ("explicit", "single-packed", "single-diagonal"):
        raise ValueError("Use a single-rate native river worker")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Use a positive integer number of observation blocks")
    waits = []

    def ready_for(name):
        if before_run is not None:
            begin = perf_counter()
            before_run(name)
            waits.append(perf_counter()-begin)

    start = perf_counter()
    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    wet = np.flatnonzero(case.depth > .01)
    mapping = channel_map(case, wet)
    count = mapping.shape[1]
    axis = np.linspace(0., 1., count)
    truth = .12*np.cos(4.*np.pi*axis)+.05*np.sin(10.*np.pi*axis)
    rng = np.random.default_rng(4213)
    sites = rng.choice(wet, 768, replace=False)
    training = 512
    rows = []
    times = observation_times(integration != "explicit")
    if repeats > 1:
        times = times[0]*np.arange(1, repeats*len(times)+1)
    for t in times:
        rows.extend([Observation(t, sites), Observation(t, sites, "q", 1)])
    weights = np.zeros((len(times), 2, len(sites)))
    weights[:, 0, :training] = 5.e3
    weights[:, 1, :training] = 2.e3
    weights = weights.ravel()
    calls = []

    def physical(x):
        n = case.roughness.copy()
        n[wet] *= np.exp(mapping @ x)
        return n

    with case.solver(device, integration=integration) as solver:
        _forcing(solver, case, table[0])
        built = perf_counter()
        ready_for("record")
        recording = perf_counter()
        with solver.record_trajectory(rows, checkpoint_budget=checkpoint_budget) as op:
            ready = perf_counter()
            if device == "rust:cpu":
                assert op.diagnostics["threads"] == 4
            else:
                assert op.diagnostics["backend"] == "direct_vulkan"
            if integration != "explicit":
                assert op.diagnostics["pressure_solves"] > 0
                assert op.diagnostics["pressure_max_residual_ratio"]**2 <= 1.01
            ready_for("target")
            creating = perf_counter()
            target = op.replay(controls={"manning": physical(truth)})
            generated = perf_counter()

            def evaluate(parameters, observed, weights):
                ready_for("forward")
                before = perf_counter()
                n = physical(parameters)
                bound = perf_counter()
                with op.linearized_trial({"manning": n}) as trial:
                    forward = perf_counter()
                    predicted = trial.predictions.copy()
                    diff = predicted-observed
                    ready_for("reverse")
                    adjoint = perf_counter()
                    gradient = trial.vjp(weights**2*diff, fields=["manning"])["manning"]
                    reverse = perf_counter()
                    projected = mapping.T @ (n[wet]*gradient[wet])
                    done = perf_counter()
                    d = diff.reshape(len(times), 2, -1)
                    train = d[:, :, :training]
                    held = d[:, :, training:]
                    calls.append(dict(bind_s=bound-before, forward_s=forward-bound,
                                      reverse_s=reverse-adjoint, project_s=done-reverse,
                                      train_depth_rms_m=rms(train[:, 0]), held_depth_rms_m=rms(held[:, 0]),
                                      train_hu_rms=rms(train[:, 1]), held_hu_rms=rms(held[:, 1]),
                                      parameter_rms=rms(parameters-truth),
                                      steps=trial.diagnostics["replay"]["replay_steps"],
                                      reverse_steps=trial.diagnostics["reverse"]["replay_steps"]))
                    return predicted, projected

            check_wait = sum(waits)
            initial = np.zeros(count)
            # Check the log transform and spatial interpolation as well as
            # the physical worker, without differencing adaptive simulations.
            prediction, gradient = evaluate(initial, target, weights)
            probe = rng.normal(size=count)
            direction = np.zeros(case.grid.n)
            direction[wet] = case.roughness[wet]*(mapping @ probe)
            ready_for("tangent")
            tangent = op.jvp(dict(manning=direction))
            lhs = (weights**2*(prediction-target)) @ tangent
            rhs = gradient @ probe
            np.testing.assert_allclose(lhs, rhs, atol=1.e-8, rtol=1.e-9)
            calls.clear()
            warmup_wait = sum(waits)
            fitting = perf_counter()
            result = optimizer(evaluate=evaluate, observed=target, weights=weights, initial=initial,
                               lower=np.full(count, -.22), upper=np.full(count, .22),
                               prior_precision=prior_precision, max_iterations=iterations)
            finished = perf_counter()
            fit_wait = sum(waits)-warmup_wait
            # Re-evaluate the returned solution in case a line search ended
            # on a rejected candidate. Exclude this check from fit timings.
            evaluate(result.parameters, target, weights)
            final = calls.pop()
            assert final["held_hu_rms"] < calls[0]["held_hu_rms"]
            assert final["parameter_rms"] < calls[0]["parameter_rms"]
            ready_for("restore")
            np.testing.assert_array_equal(op.predictions, op.replay())
            assert solver.time == 0. and solver.steps == 0
            return dict(device=device, integration=integration, cells=case.grid.n, wet=len(wet),
                        parameters=count, identity=flood.input_id(CASE),
                        times_s=times.tolist(), train_sites=training, held_sites=len(sites)-training,
                        construction_s=built-start, recording_s=ready-recording, target_s=generated-creating,
                        derivative_check_s=fitting-generated-(warmup_wait-check_wait), fit_s=finished-fitting-fit_wait,
                        warmup_wait_s=warmup_wait, fit_wait_s=fit_wait, wall_s=finished-start,
                        dot=[float(lhs), float(rhs)], conditional=True, diagnostics=op.diagnostics,
                        iterations=result.iterations, converged=bool(result.converged), message=str(result.message),
                        history=result.history, truth=truth.tolist(), estimate=result.parameters.tolist(),
                        mean_s={k: float(np.mean([row[k] for row in calls]))
                                for k in ("bind_s", "forward_s", "reverse_s", "project_s")},
                        calls=calls, returned_solution=final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=("model-optimizers", "scipy"), default="model-optimizers")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--device", choices=("rust:cpu", "vulkan:0"), default="rust:cpu")
    parser.add_argument("--integration", choices=("explicit", "single-packed", "single-diagonal"), default="explicit")
    parser.add_argument("--repeats", type=int, default=1, help="Continue the same observation cadence")
    parser.add_argument("--checkpoints", type=int, default=4, help="Include the root in the checkpoint budget")
    args = parser.parse_args()
    report = recover(optimizer=scipy_fit if args.optimizer == "scipy" else None, iterations=args.iterations,
                     device=args.device, integration=args.integration,
                     repeats=args.repeats, checkpoint_budget=args.checkpoints)
    report["optimizer"] = args.optimizer
    print("river fit", json.dumps(report), flush=True)
