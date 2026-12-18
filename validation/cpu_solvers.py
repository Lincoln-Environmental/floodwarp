"""Matched CPU trials for Hancock scheduling, local timesteps and implicit transport.

Run python -m validation.cpu_solvers from the repository root. Edit the cases below.
"""

import json
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from validation.hancock_channel import channel, fingerprint


def _orders(names, repeats):
    # One untimed warmup plus alternating timed runs on fresh states.
    for i in range(repeats + 1):
        yield i, names[::-1] if i % 2 else names


def hancock(*, nx, ny, case, repeats, graph):
    """Also runs against the old package with no graph keyword."""
    timings = []
    reference = None
    for i in range(repeats + 1):
        solver, river = channel(nx=nx, ny=ny, mode="tiles", device="cpu", period_s=500)
        if case == "flood":
            solver.set_water_depth(depth=np.where(river, 1.2, 0.18))
        if case == "rain":
            solver.set_rainfall_hyetograph(times_s=[0., 100.], rates_m_s=[1e-5, 1e-5])
        stats = solver.run_device_loop(duration=20., **({"use_cpu_graph": True} if graph else {}))
        check = {key: stats[key] for key in ("steps", "rejected_cfl_trials", "dt_min_s", "dt_max_s", "dt_rms_s")}
        check.update(hashes=fingerprint(solver), residual=solver.cumulative_accounting()["residual"])
        if i:
            assert check == reference
            timings.append(stats["loop_seconds"] + stats["graph_capture_seconds"])
        else:
            reference = check
        del solver
    return dict(check=reference, seconds=timings, median_s=median(timings), graph=graph)


def local(*, nx, ny, case, repeats):
    from floodwarp.diagnostics import compute_diagnostics
    from floodwarp.local_inertial_solver import LocalInertialSolver

    y, x = np.indices((ny, nx))
    r2 = (y - ny * 0.5)**2 + (x - ny * 0.65)**2
    if case == "release":
        initial = np.where(r2 < (0.08 * ny)**2, 1., 0.)
    else:
        initial = 0.1 + 0.12 * np.exp(-r2 / (0.07 * ny)**2)

    def run(mode, cap=60.):
        solver = LocalInertialSolver(
            ny, nx, 10., 10., np.zeros_like(initial), np.full_like(initial, 0.035),
            np.ones_like(initial, dtype=np.int32), device="cpu",
            adaptive_dt_growth_factor=None, maximum_dt=cap,
        )
        solver.set_water_depth(initial)
        start = perf_counter()
        if mode == "global":
            stats = solver.run_device_loop(duration=90.)
        else:
            stats = solver.run_spatially_adaptive_loop(
                duration=90., max_levels=5, wet_max_level=2, buffer_wetting_front=mode == "buffered",
            )
        elapsed = perf_counter() - start
        depth = solver.get_water_depth()
        mass = compute_diagnostics(solver)["relative_mass_balance_error"]
        assert np.all(np.isfinite(depth)) and depth.min() >= 0. and abs(mass) < 1e-9
        return depth, elapsed, dict(steps=stats.get("base_steps", stats.get("steps")), relative_mass=mass)

    reference = run("global", 0.125)[0]
    names = ("global", "local", "buffered")
    results = {}
    for i, order in _orders(names, repeats):
        for mode in order:
            h, t, check = run(mode)
            if not i:
                if mode == "global":
                    global_depth = h
                results[mode] = dict(
                    **check, seconds=[], peak_depth_m=h.max(), max_vs_global_m=abs(h - global_depth).max(),
                    max_vs_fine_m=abs(h - reference).max(), rms_vs_fine_m=np.sqrt(np.mean((h - reference)**2)),
                )
            else:
                results[mode]["seconds"].append(t)
                results[mode]["median_s"] = median(results[mode]["seconds"])
    return results


def transport(*, nx, ny, repeats, diffusivity, flow):
    from scipy.fft import dctn, idctn
    from floodwarp.transport import StructuredGrid3D, TransportProblem, TransportSolver

    grid = StructuredGrid3D(nx, ny, 1, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1))
    _, y, x = np.indices(grid.shape)
    initial = 1. + 0.2 * np.exp(-((x - nx * 0.42)**2 + (y - ny * 0.55)**2) / (0.05 * nx)**2)
    initial += 0.2 * ((x > nx * 0.62) & (x < nx * 0.72) & (y > ny * 0.29) & (y < ny * 0.5))
    start = perf_counter()
    problem = TransportProblem(grid, 1., flow, 0., 0., dispersion=diffusivity,
                               inflow_concentrations={"xmin": 1.} if flow else None)
    results = dict(preparation_s=perf_counter() - start, diffusivity=diffusivity, flow=flow)
    if flow == 0.:
        eigen = 4. - 2. * np.cos(np.pi * x / nx) - 2. * np.cos(np.pi * y / ny)
        exact = idctn(dctn(initial, norm="ortho") / (1. + diffusivity * eigen), norm="ortho")
    for i, order in _orders(("diagonal", "packed"), repeats):
        for mode in order:
            start = perf_counter()
            solver = TransportSolver(
                problem, backend="warp", device="cpu", method="backward_euler", advection="upwind",
                linear_preconditioner=mode, linear_maximum_iterations=1200,
            )
            ready = perf_counter()
            result = solver.run(initial, stop_time=1.)
            elapsed = perf_counter() - start
            assert result.accepted_steps == 1 and result.rejected_steps == 0
            if flow and not i and mode == "diagonal":
                exact = result.final_concentration
            error = abs(result.final_concentration - exact).max()
            assert error < 1e-8 and result.final_concentration.min() >= 0.
            if not i:
                results[mode] = dict(iterations=result.linear_iterations, mass_error=result.budget.mass_error,
                                     max_error=error, seconds=[], setup_s=[], first_s=elapsed)
            else:
                results[mode]["seconds"].append(elapsed)
                results[mode]["setup_s"].append(ready - start)
                results[mode]["median_s"] = median(results[mode]["seconds"])
            del solver
    return results


if __name__ == "__main__":
    wp.init()
    repeats = 4
    for case, nx, ny in (("channel", 512, 256), ("rain", 512, 256),
                         ("flood", 512, 256), ("channel", 2048, 512)):
        options = dict(nx=nx, ny=ny, case=case, repeats=repeats)
        host = hancock(**options, graph=False)
        graph = hancock(**options, graph=True)
        assert host["check"] == graph["check"]
        print(json.dumps(dict(**options, host=host, graph=graph), allow_nan=False), flush=True)
    for case in ("release", "wet"):
        comparison = local(nx=512, ny=256, case=case, repeats=repeats)
        print(json.dumps(dict(case=case, result=comparison), allow_nan=False), flush=True)
    for diffusivity, flow in ((0., 2.), (0.02, 0.), (1., 0.), (20., 0.), (100., 0.)):
        comparison = transport(nx=256, ny=256, repeats=repeats, diffusivity=diffusivity, flow=flow)
        print(json.dumps(comparison, allow_nan=False), flush=True)
