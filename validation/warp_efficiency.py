"""Repeatable same-device controls for Hancock and stationary implicit transport."""

import json
from hashlib import sha256
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp
from scipy.fft import dctn, idctn

from floodwarp.transport import StructuredGrid3D, TransportProblem, TransportSolver
from validation.hancock_channel import channel, fingerprint


def hydraulic(*, case, device, schedule="original"):
    """Time the native loop, with capture and checkpoint hashing outside the clock."""
    nx, ny, duration, mode = {
        "localized": (1024, 512, 40.0, "tiles"),
        "broad_patch": (1024, 512, 40.0, "tiles"),
        "channel": (2048, 512, 12.0, "tiles"),
        "rain": (512, 256, 10.0, "dense"),
        "floodplain": (512, 256, 10.0, "dense"),
    }[case]
    if schedule not in ("original", "default", "tiles"):
        raise ValueError("Use the original study settings, the public default or tiles")
    cap = 1.0
    if schedule != "original":
        # Only the scheduling option differs between the latter two runs.
        mode = None if schedule == "default" else "tiles"
        cap = None
    solver, river = channel(nx=nx, ny=ny, mode=mode, device=device, period_s=500.0, maximum_dt=cap)
    if case in ("localized", "broad_patch"):
        fraction = 0.05 if case == "localized" else 0.25
        multiplier = river.copy()
        multiplier[: int(np.ceil(ny * fraction)), nx // 5 : nx // 5 + int(nx * fraction)] = True
        solver.set_rainfall_spatial_multiplier(multiplier=multiplier.astype(float))
        solver.set_rainfall_hyetograph(
            times_s=[0.0, 8.0, 25.0, 30.0, 50.0], rates_m_s=[0.0, 0.0, 1.0e-5, 0.0, 1.0e-5]
        )
    elif case == "rain":
        solver.set_rainfall_hyetograph(times_s=[0.0, 100.0], rates_m_s=[1.0e-5] * 2)
    elif case == "floodplain":
        solver.set_water_depth(depth=np.where(river, 1.2, 0.18))
    stats = solver.run_device_loop(duration=duration)
    digest = sha256(json.dumps(fingerprint(solver), sort_keys=True).encode()).hexdigest()
    result = {
        key: stats[key]
        for key in (
            "steps",
            "dt_min_s",
            "dt_max_s",
            "dt_rms_s",
            "rejected_cfl_trials",
            "cuda_graph",
        )
    }
    result.update(checkpoint=digest, residual_m3=solver.cumulative_accounting()["residual"])
    return stats["loop_seconds"], result


def diffusion(*, dispersion, preconditioner, device):
    """Time construction of the solver and one solve. Check the exact discrete mode decay."""
    nx = ny = 128
    grid = StructuredGrid3D(nx, ny, 1, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1))
    z, y, x = np.indices(grid.shape)
    initial = 1.0 + 0.2 * np.exp(-((x - nx * 0.42) ** 2 + (y - ny * 0.55) ** 2) / (0.05 * nx) ** 2)
    initial += 0.2 * ((x > nx * 0.62) & (x < nx * 0.72) & (y > ny * 0.29) & (y < ny * 0.5))
    problem = TransportProblem(grid, 1.0, 0.0, 0.0, 0.0, dispersion=dispersion)
    wp.synchronize_device(device)
    start = perf_counter()
    solver = TransportSolver(
        problem,
        backend="warp",
        device=device,
        method="backward_euler",
        advection="upwind",
        maximum_time_step=1.0,
        linear_preconditioner=preconditioner,
        linear_relative_tolerance=1.0e-10,
        linear_restart=30,
        linear_maximum_iterations=1200,
    )
    solution = solver.run(initial, stop_time=1.0)
    wp.synchronize_device(device)
    elapsed = perf_counter() - start
    rate = dispersion * (
        6.0 - 2.0 * np.cos(np.pi * x / nx) - 2.0 * np.cos(np.pi * y / ny) - 2.0 * np.cos(np.pi * z)
    )
    reference = idctn(dctn(initial, norm="ortho") / (1.0 + rate), norm="ortho")
    error = float(np.max(np.abs(solution.final_concentration - reference)))
    if not (error < 1.0e-8 and solution.accepted_steps == 1 and solution.rejected_steps == 0):
        raise RuntimeError("Discrete diffusion or accepted timestep mismatch")
    return elapsed, {
        "iterations": solution.linear_iterations,
        "max_error": error,
        "mass_error": solution.budget.mass_error,
        "concentration": sha256(solution.final_concentration.tobytes()).hexdigest(),
    }


def measure(function, *, repeats, **options):
    """Run one warm-up and require the numerical result to repeat."""
    _, control = function(**options)
    times = []
    for _ in range(repeats):
        seconds, result = function(**options)
        if result != control:
            raise RuntimeError(f"Non-reproducible result for {options}")
        times.append(seconds)
    return dict(**options, **control, median_s=median(times), times_s=times)


def run(*, device, repeats=5, preconditioners=("diagonal", "warp_multigrid")):
    """Return per-run timings and numerical controls. Use the same device on both revisions."""
    records = []
    for case in ("localized", "broad_patch", "channel", "rain", "floodplain"):
        records.append(measure(hydraulic, case=case, device=device, repeats=repeats))
    for dispersion in (0.02, 1.0, 20.0, 100.0):
        for choice in preconditioners:
            records.append(
                measure(
                    diffusion,
                    dispersion=dispersion,
                    preconditioner=choice,
                    device=device,
                    repeats=repeats,
                )
            )
    return records


if __name__ == "__main__":
    wp.init()
    print(json.dumps(run(device="cuda:0" if wp.is_cuda_available() else "cpu"), indent=2))
