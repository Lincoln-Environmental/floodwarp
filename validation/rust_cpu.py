# SPDX-License-Identifier: AGPL-3.0-only
"""Run installed CPU backends on existing analytical and production fixtures."""
import argparse
import json
from time import perf_counter

import numpy as np

from validation.fv1_riemann_cases import analytical_domain, cell_averages
from validation.warp_default import raster, setup


def problem(case, device, implicit):
    if case == "lake":
        domain = analytical_domain(name=case, dx=2.5, length=160., width=40., gravity=9.81)
        return raster(depth=domain.initial[..., 0], bed=domain.bed, dx=domain.dx,
                      rough=domain.manning, device=device, implicit_gravity=implicit), domain.duration
    return setup(case, device=device, implicit=implicit, local_switching=implicit)


def measure(case, device, implicit):
    start = perf_counter()
    solver, duration = problem(case, device, implicit)
    ready = perf_counter()
    try:
        if device == "rust:cpu":
            solver.prepare()
        prepared = perf_counter()
        report = solver.run_device_loop(duration=duration)
        finished = perf_counter()
        q = solver.get_conservative_state()
        peak = solver.get_max_water_depth()
        faces = solver.get_cumulative_face_volumes()
        budget = solver.cumulative_accounting()
        result = dict(case=case, device=device, implicit=implicit, duration=duration,
                      construct_s=ready-start, prepare_s=prepared-ready, advance_s=finished-prepared,
                      read_s=perf_counter()-finished, budget=budget, stats=report)
        if device == "rust:cpu":
            result["execution"] = solver.execution_diagnostics()
        assert np.isfinite(q).all() and np.min(q[..., 0]) >= 0.
        assert report["time_s"] == duration and abs(budget["residual"]) < 1.e-7
        if case == "lake":
            exact = analytical_domain(name=case, dx=2.5, length=160., width=40., gravity=9.81)
            np.testing.assert_allclose(q, exact.initial, atol=1.e-10, rtol=0.)
        if case in ("ritter", "stoker", "thacker"):
            x = (np.arange(q.shape[1])+.5)*2.5-320.
            exact = cell_averages(name=case, x=x, dx=2.5, time=duration, gravity=9.81)
            result["analytical_mae"] = np.mean(abs(q-exact), axis=(0, 1)).tolist()
        return result, q, peak, faces
    finally:
        if device == "rust:cpu":
            solver.close()


def compare(case, implicit):
    reference, control, maximum, volumes = measure(case, "cpu", implicit)
    result, q, peak, faces = measure(case, "rust:cpu", implicit)
    result["warp"] = reference
    result["max_error"] = np.max(abs(q-control), axis=(0, 1)).tolist()
    result["max_peak_error"] = float(np.max(abs(peak-maximum)))
    result["max_volume_error"] = {key: float(np.max(abs(value-volumes[key]))) for key, value in faces.items()}
    print("qualification", json.dumps(result), flush=True)
    if "analytical_mae" in result:
        np.testing.assert_allclose(result["analytical_mae"], reference["analytical_mae"],
                                   atol=1.e-8, rtol=1.e-5)
    np.testing.assert_allclose(q, control, atol=1.e-6, rtol=1.e-6)
    np.testing.assert_allclose(peak, maximum, atol=1.e-6, rtol=1.e-6)
    for key, value in faces.items():
        np.testing.assert_allclose(value, volumes[key], atol=1.e-5, rtol=1.e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["lake", "ritter", "stoker", "thacker", "weak", "rain"])
    parser.add_argument("--implicit", action="store_true")
    args = parser.parse_args()
    for name in args.cases:
        compare(name, args.implicit)
