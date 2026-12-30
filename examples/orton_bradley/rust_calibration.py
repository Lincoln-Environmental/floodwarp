# SPDX-License-Identifier: AGPL-3.0-only
"""Four-thread native conditional calibration on the 5 m release grid."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .spatial_adjoint import check_gradient, recover


def scipy_fit(*, evaluate, observed, weights, initial, lower, upper, prior_precision, max_iterations):
    """Use the resident Model Optimizers callback with a standalone SciPy driver."""
    from scipy.optimize import Bounds, minimize

    history = []

    def objective(parameters):
        predicted, gradient = evaluate(parameters, observed, weights)
        residual = weights*(predicted-observed)
        prior = prior_precision(parameters)
        value = float(.5*(residual @ residual + parameters @ prior))
        derivative = gradient + prior
        if not np.isfinite(value) or not np.isfinite(derivative).all():
            raise FloatingPointError("Nonfinite derivative or objective")
        history.append(value)
        return value, derivative

    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=Bounds(lower, upper),
                      options=dict(maxiter=max_iterations, gtol=1.e-6, ftol=1.e-12))
    return SimpleNamespace(iterations=result.nit, converged=bool(result.success), history=history, parameters=result.x,
                           message=str(result.message))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--optimizer", choices=("model-optimizers", "scipy"), default="model-optimizers")
    parser.add_argument("--windows", type=int, default=1, help="Output every 0.68 s after the shared spin-up")
    parser.add_argument("--checkpoints", type=int, default=2, help="Saved states including replay workspace")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("cpu-calibration.json"))
    parser.add_argument("--wet", action="store_true", help="Spin up for 180 s at a 45 ms cap, then sample every 175 ms")
    args = parser.parse_args()
    if min(args.iterations, args.windows, args.checkpoints) < 1:
        parser.error("iterations, windows and checkpoints must be positive")
    optimizer = scipy_fit if args.optimizer == "scipy" else None
    clock = dict(spinup=180., maximum_dt=.045) if args.wet else dict(spinup=30., maximum_dt=.18)
    interval = .175 if args.wet else .68
    gradient = check_gradient(args.directory, device="rust:cpu", budget=args.checkpoints,
                              duration=interval if args.wet else .36, **clock)
    print("gradient clock", clock, flush=True)
    print("gradient", json.dumps(gradient), flush=True)
    fit = recover(args.directory, device="rust:cpu", optimizer=optimizer, iterations=args.iterations,
                  windows=args.windows, checkpoint_budget=args.checkpoints, interval=interval,
                  fixed_clock=args.wet, **clock)
    fit.update(gradient=gradient, optimizer=args.optimizer, interval_s=interval, clock=clock)
    assert fit["active_cells"] == 559985 and fit["control_nodes"] == 674
    assert fit["iterations"] > 0
    if args.windows > args.checkpoints:
        for row in fit["evaluations"]:
            stats = row["diagnostics"]
            assert stats["reverse_intervals"] < args.windows
            assert stats["reverse_replay_steps"] >= stats["steps"]
    args.output.write_text(json.dumps(fit, indent=2)+"\n", encoding="utf-8")
    print("calibration", json.dumps(fit), flush=True)


if __name__ == "__main__":
    main()
