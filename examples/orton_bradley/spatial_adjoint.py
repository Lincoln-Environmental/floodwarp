# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic parameter recovery on the published Orton Bradley grid.

This is a conditional short-window inverse problem. The wet initial state
is shared by all evaluations. Targets are simulated, not survey data.
The forward worker and its checkpoints remain open throughout the fit.
"""
from contextlib import ExitStack
from time import perf_counter

import numpy as np

from examples.orton_bradley.run_model import build_model
from floodwarp.hydraulic_adjoint import Observation


def interpolation(shape, active, spacing):
    """Bilinear log multipliers. Remove control nodes with no hydraulic support."""
    from scipy.sparse import csr_matrix

    y, x = np.divmod(active, shape[1])
    width = (shape[1]-1)//spacing + 2
    node = y//spacing*width + x//spacing
    u, v = x % spacing / spacing, y % spacing / spacing
    values = np.column_stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v))
    cols = np.column_stack((node, node+1, node+width, node+width+1))
    matrix = csr_matrix((values.ravel(), cols.ravel(), np.arange(len(active)+1)*4))
    return matrix[:, np.asarray(matrix.sum(axis=0)).ravel() > 0]


def prior_precision(x):
    return .04*x


def rms(error):
    return np.sqrt(np.mean(error**2, axis=-1)).tolist()


def _restore_spinup(solver, path, spinup):
    # load_checkpoint already checks the method, grid, active mask, bed,
    # roughness and checksums. Bind the experiment to the same storm too.
    started = perf_counter()
    times, rates = solver._times.copy(), solver._rates.copy()
    inputs = {key: solver._fields[key].numpy().copy()
              for key in ("f0", "fd", "conductivity", "multiplier", "types_x", "types_y",
                          "stages_x", "stages_y")}
    solver.load_checkpoint(path=path)
    if solver.time != spinup:
        raise ValueError("Expected a checkpoint at the common spinup time")
    if not np.array_equal(times, solver._times) or not np.array_equal(rates, solver._rates):
        raise ValueError("Checkpoint rainfall series differs from the experiment")
    for key, field in inputs.items():
        if not np.array_equal(solver._fields[key].numpy(), field):
            raise ValueError(f"Checkpoint differs from the experiment in {key}")
    return dict(restore_s=perf_counter()-started, steps=solver.steps, time_s=solver.time)


def recover(directory, *, iterations=12, device="vulkan:0", optimizer=None, windows=1, checkpoint_budget=2,
            spinup=30., maximum_dt=.18, interval=.68, fixed_clock=False,
            spinup_checkpoint=None, target_slices=1, timestep_predictor="damped", before_run=None):
    """Fit Manning and initial infiltration capacity using Model Optimizers.

    A saved solver checkpoint may replace the common spinup. Splitting
    only the target intervals tests sensitivity to temporal resolution.
    Derivatives always use the unmodified accepted estimation clock.
    """
    if type(target_slices) is not int or target_slices < 1:
        raise ValueError("Expected a positive target subdivision count")
    waits = []

    def ready_for(phase):
        if before_run is not None:
            start_wait = perf_counter()
            before_run(phase)
            waits.append(perf_counter()-start_wait)

    if type(windows) is not int or windows < 1:
        raise ValueError("Expected a positive number of observation windows")
    if type(checkpoint_budget) is not int or checkpoint_budget < 1:
        raise ValueError("Expected a positive checkpoint budget")
    if optimizer is None:
        from model_optimizer.adjoint import calibrate_adjoint
        optimizer = calibrate_adjoint

    if device not in ("vulkan:0", "rust:cpu"):
        raise ValueError("This benchmark requires a direct Vulkan or Rust CPU trajectory")
    start = perf_counter()
    model = build_model(directory=directory, method="hancock", device=device, maximum_dt=maximum_dt,
                        rainfall_start_s=86250., timestep_predictor=timestep_predictor)
    with model.solver as solver, ExitStack() as stack:
        receipt = dict(fixed_clock=fixed_clock, construction_s=perf_counter()-start)
        if spinup_checkpoint is not None:
            receipt["spinup"] = _restore_spinup(solver, spinup_checkpoint, spinup)
        ready_for("prepare")
        setup = perf_counter()
        receipt["worker"] = solver.prepare(linearize=True)
        receipt["prepare_s"] = perf_counter()-setup
        if spinup_checkpoint is None:
            receipt["spinup"] = solver.run_device_loop(duration=spinup)
        initial = solver.capture_device_state()
        shape = solver.ny, solver.nx
        fields = solver._fields
        active = np.flatnonzero(fields["active"].numpy())
        y, x = np.divmod(active, shape[1])
        mapping = interpolation(shape, active, 32)
        count = mapping.shape[1]
        base = np.stack([fields[name].numpy().copy() for name in ("manning", "f0")])
        fd = fields["fd"].numpy().copy().reshape(shape)
        conductivity = fields["conductivity"].numpy().copy().reshape(shape)
        reference = base[:, active].copy()
        reference[1] -= conductivity.ravel()[active]
        # Independent target surfaces. Do not generate the targets on the
        # fitted control grid. Hold back entire 80 m blocks in both axes.
        truth = np.stack((.2*np.cos(x/79.)*np.sin(y/87.), .25*np.sin((x+y)/63.)))
        held = (x//16 + 3*(y//16)) % 5 == 0
        rng = np.random.default_rng(1395)
        train = rng.choice(active[~held], size=4096, replace=False)
        test = rng.choice(active[held], size=1024, replace=False)
        nodes = np.r_[train, test]
        times = [spinup+interval*(k+1) for k in range(windows)]
        rows = [Observation(t, nodes, "q", component) for t in times for component in range(3)]
        receipt["checkpoint_budget"] = checkpoint_budget
        receipt["observation_times"] = times
        receipt.update(active_cells=len(active), control_nodes=count, training=len(train),
                       withheld=len(test), evaluations=[])
        clock = None

        def fields_for_trial(log_values):
            factors = reference*np.exp(log_values)
            trial = base.copy()
            trial[:, active] = factors
            trial[1, active] += conductivity.ravel()[active]
            return factors, dict(manning=trial[0].reshape(shape), f0=trial[1].reshape(shape),
                                 fd=fd, conductivity=conductivity)

        def bind(controls):
            solver.restore_device_state(state=initial)
            solver.set_manning(manning_n=controls["manning"])
            solver.set_exponential_infiltration(f0=controls["f0"], fd=fd, conductivity=conductivity)

        true_controls = fields_for_trial(truth)[1]
        if target_slices > 1:
            # Extra clock knots apply only to synthetic targets. Append
            # one unused depth per knot to preserve the original data order.
            knots = [Observation(spinup+interval*(i+j/target_slices), nodes[:1])
                     for i in range(windows) for j in range(1, target_slices)]
            ready_for("refined targets")
            bind(true_controls)
            with solver.record_trajectory(rows+knots, checkpoint_budget=1) as fine:
                targets = fine.predictions[:-len(knots)].copy()
                receipt["target_clock"] = fine.schedule.tolist()
                receipt["target_record"] = dict(fine.diagnostics)
        ready_for("design")
        bind(true_controls)
        design = stack.enter_context(solver.record_trajectory(rows, checkpoint_budget=checkpoint_budget, linearize=True))
        clock = design.schedule.copy()
        if target_slices == 1:
            targets = design.predictions.copy()
        else:
            error = (design.predictions-targets).reshape(windows, 3, len(nodes))
            receipt["time_error_rms"] = rms(error.transpose(1, 0, 2).reshape(3, -1))
            receipt["target_slices"] = target_slices
        if not fixed_clock:
            stack.close()
        else:
            receipt["accepted_clock"] = clock.tolist()
        # Scales condition depth and momentum residuals. The held observations
        # have zero weight and are never used for optimisation or stopping.
        weights = np.zeros((3*windows, len(nodes)))
        weights[:, :len(train)] = np.tile([2.e6, 2.e5, 2.e5], windows)[:, None]

        last_parameters = None

        def evaluate(parameters, observed, weights):
            nonlocal last_parameters
            ready_for("forward")
            started = perf_counter()
            solver.take_transfers()
            log_values = (mapping @ parameters.reshape(2, count).T).T
            factors, controls = fields_for_trial(log_values)
            if fixed_clock:
                trial = design.linearized_trial(controls)
                ready = perf_counter()
            else:
                bind(controls)
                ready = perf_counter()
                trial = solver.record_trajectory(rows, checkpoint_budget=checkpoint_budget, linearize=True)
            with trial as op:
                np.testing.assert_array_equal(op.schedule, clock)
                forward = perf_counter()
                ready += op.diagnostics.get("control_seconds", 0.)
                residual = op.predictions-observed
                seed = residual*weights**2
                ready_for("reverse")
                reverse_start = perf_counter()
                grad = op.vjp(seed, fields=["manning", "f0"])
                reverse = perf_counter()
                g = np.stack([grad[key][active] for key in ("manning", "f0")])
                projected = (mapping.T @ (g*factors).T).T.ravel()
                errors = residual.reshape(windows, 3, len(nodes))
                train_errors = errors[:, :, :len(train)].transpose(1, 0, 2).reshape(3, -1)
                test_errors = errors[:, :, len(train):].transpose(1, 0, 2).reshape(3, -1)
                row = dict(binding_s=ready-started, forward_s=forward-ready, reverse_s=reverse-reverse_start,
                           projection_s=perf_counter()-reverse, transfers=solver.take_transfers(),
                           train_rms=rms(train_errors), withheld_rms=rms(test_errors),
                           log_parameter_rms=rms(log_values-truth), diagnostics=op.diagnostics)
                receipt["evaluations"].append(row)
                last_parameters = parameters.copy()
                print(len(receipt["evaluations"]), row["train_rms"], row["reverse_s"], flush=True)
                return op.predictions.copy(), projected

        warmup_wait = sum(waits)
        fit_start = perf_counter()
        fit = optimizer(evaluate=evaluate, observed=targets, weights=weights.ravel(),
                                initial=np.zeros(2*count), lower=np.full(2*count, -.5),
                                upper=np.full(2*count, .5), prior_precision=prior_precision,
                                max_iterations=iterations)
        finished = perf_counter()
        fit_wait = sum(waits)-warmup_wait
        receipt.update(fit_s=finished-fit_start-fit_wait, total_s=finished-start, history=fit.history,
                       iterations=fit.iterations, message=fit.message, converged=fit.converged,
                       warmup_wait_s=warmup_wait, fit_wait_s=fit_wait)
        # A line search can finish after inspecting a rejected trial.
        # Report the returned solution separately from the timed calls.
        if fixed_clock:
            if np.array_equal(last_parameters, fit.parameters):
                receipt["returned_solution"] = receipt["evaluations"][-1]
            else:
                evaluate(fit.parameters, targets, weights.ravel())
                receipt["returned_solution"] = receipt["evaluations"].pop()
            receipt["estimate_rms"] = rms(fit.parameters.reshape(2, count))
        initial["checkpoint"].release()
    return receipt


def check_gradient(directory, *, spinup=30., duration=.36, budget=1, device="vulkan:0", maximum_dt=.18):
    """Profile conditional spatial actions with sparse gauges on the full grid."""
    start = perf_counter()
    model = build_model(directory=directory, method="hancock", device=device, maximum_dt=maximum_dt,
                        rainfall_start_s=86250., timestep_predictor="damped")
    with model.solver as solver:
        report = dict(construct_s=perf_counter()-start)
        setup = perf_counter()
        report["settings"] = solver.prepare(linearize=True)
        report["setup_s"] = perf_counter()-setup
        report["transfer_setup"] = solver.take_transfers()
        if spinup:
            report["spinup"] = solver.run_device_loop(duration=spinup)
        cells = np.flatnonzero(solver._fields["active"].numpy())
        coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
        gauges = cells[np.linspace(0, len(cells)-1, 512, dtype=int)]
        rows = [Observation(spinup+duration, gauges), Observation(spinup+duration, coast, "volume_y")]
        direction = {key: solver._fields[key].numpy().copy()*scale
                     for key, scale in (("manning", .1), ("multiplier", .01), ("f0", .01))}
        begin = perf_counter()
        with solver.record_trajectory(rows, checkpoint_budget=budget, linearize=True) as op:
            report["record_s"] = perf_counter()-begin
            report["record"] = dict(op.diagnostics)
            report["transfer_record"] = solver.take_transfers()
            weights = np.random.default_rng(312).normal(size=op.predictions.shape)
            begin = perf_counter()
            jvp = op.jvp(direction)
            report["jvp_s"] = perf_counter()-begin
            report["transfer_jvp"] = solver.take_transfers()
            begin = perf_counter()
            grad = op.vjp(weights, fields=direction)
            report["vjp_s"] = perf_counter()-begin
            report["transfer_vjp"] = solver.take_transfers()
            report["reverse"] = op.diagnostics
            report["dot"] = float(jvp @ weights)
            report["transpose"] = sum(float(np.sum(direction[k]*grad[k])) for k in direction)
            report["nonzero"] = {k: int(np.count_nonzero(v)) for k, v in grad.items()}
            report["time_s"] = perf_counter()-start
            np.testing.assert_allclose(report["dot"], report["transpose"], atol=1.e-13, rtol=1.e-9)
    return report
