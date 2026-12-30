# SPDX-License-Identifier: AGPL-3.0-only
"""Run the shared pressure calibration with the installed four-thread worker."""
import argparse
import json

import numpy as np

from benchmarks.pressure_calibration import fit_pool
from examples.orton_bradley.rust_calibration import scipy_fit


def pressure(optimizer, iterations=20, *, fixed_clock=False):
    result = fit_pool("rust:cpu", iterations=iterations, optimizer=optimizer, fixed_clock=fixed_clock)
    assert result["settings"]["threads"] == 4
    rows = result["evaluations"]
    assert len(rows) >= 2
    for row in rows:
        d = row["diagnostics"]
        assert d["pressure_steps"] == d["steps"] > 0
        assert d["pressure_iterations"] > 0
        assert d["maximum_balance_error_m3"] < 1.e-8
    result["mean_seconds"] = {key: float(np.mean([row[key] for row in rows]))
                              for key in ("bind_s", "forward_s", "reverse_s", "project_s")}
    assert np.linalg.norm(rows[-1]["train_rms"]) < np.linalg.norm(rows[0]["train_rms"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=("model-optimizers", "scipy"), default="model-optimizers")
    parser.add_argument("--fixed-clock", action="store_true",
                        help="compare the first three updates with adaptive recording")
    args = parser.parse_args()
    driver = scipy_fit if args.optimizer == "scipy" else None
    if args.fixed_clock:
        reference = pressure(driver, 3)
        report = pressure(driver, 3, fixed_clock=True)
        assert report["train_sites"] == reference["train_sites"]
        assert report["held_sites"] == reference["held_sites"]
        np.testing.assert_allclose(report["final"], reference["final"], atol=1.e-9, rtol=1.e-9)
        report["adaptive_fit_s"] = reference["fit_s"]
        report["max_parameter_difference"] = float(np.max(np.abs(
            np.array(report["final"])-reference["final"])))
        report["median_seconds"] = {key: float(np.median([row[key] for row in report["evaluations"]]))
                                    for key in report["mean_seconds"]}
    else:
        report = pressure(driver)
    report["optimizer"] = args.optimizer
    print("pool", json.dumps(report), flush=True)
