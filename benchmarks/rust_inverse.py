# SPDX-License-Identifier: AGPL-3.0-only
"""Run the shared pressure calibration with the installed four-thread worker."""
import argparse
import json

import numpy as np

from benchmarks.pressure_calibration import fit_pool
from examples.orton_bradley.rust_calibration import scipy_fit


def pressure(optimizer, iterations=20):
    result = fit_pool("rust:cpu", iterations=iterations, optimizer=optimizer)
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
    args = parser.parse_args()
    report = pressure(scipy_fit if args.optimizer == "scipy" else None)
    report["optimizer"] = args.optimizer
    print("pool", json.dumps(report), flush=True)
