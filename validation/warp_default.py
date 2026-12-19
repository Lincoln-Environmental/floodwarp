# SPDX-License-Identifier: AGPL-3.0-only
"""Direct comparisons with the full shallow-water solver returned by the public factory."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.solver_factory import create_overland_solver
from validation.fv1_riemann_cases import analytical_domain, stoker_star

# (width, height, multiplier of the initial surface displacement)
BASINS = {"basin": (256, 128, 1.0), "large": (512, 256, 1.0), "strong": (128, 64, 5.0)}
CASES = (*BASINS, "rain", "ritter", "stoker", "thacker", "weak", "outlet")


def weak_dam_depth(x, *, dx, time, jump=0.08, gravity=9.81):
    """Exact Stoker depth averaged over each cell before the waves hit the walls."""
    west, east = x - dx / 2.0, x + dx / 2.0
    if time == 0:
        return 1.0 + jump * np.clip(-west / dx, 0.0, 1.0)
    left = 1.0 + jump
    hs, us, shock = stoker_star(left=left, right=1.0, gravity=gravity)
    c = np.sqrt(gravity * left)
    head = np.clip(-c * time, west, east)
    tail = np.clip((us - np.sqrt(gravity * hs)) * time, west, east)
    edge = np.clip(shock * time, west, east)
    # Integral of (2 c - x/t)^2 / (9 g) across the rarefaction fan.
    fan = (
        time
        * ((2 * c - head / time) ** 3 - (2 * c - tail / time) ** 3)
        / (27 * gravity)
    )
    return ((head - west) * left + fan + (edge - tail) * hs + east - edge) / dx


def basin(nx, ny, *, refine=1, amplitude=1.0, device="cpu"):
    """Same physical domain across refinements, still water plus two surface modes."""
    j, i = np.indices((ny * refine, nx * refine))
    x = np.pi * (i + 0.5) / (nx * refine)
    y = np.pi * (j + 0.5) / (ny * refine)
    bed = 0.2 * np.cos(2 * x) * np.cos(y)
    depth = 1.0 + amplitude * (0.04 * np.cos(x) + 0.02 * np.cos(y)) - bed
    return {
        "depth": depth,
        "bed": bed,
        "dx": 2.0 / refine,
        "rough": 0.03,
        "device": device,
    }


def raster(*, depth, bed, dx, rough, device, **options):
    """Omit solver_method to exercise the production default on each revision."""
    ny, nx = depth.shape
    model = create_overland_solver(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dx,
        bed_elevation=bed,
        manning_n=rough,
        active_mask=np.ones_like(depth, dtype=bool),
        device=device,
        **options,
    )
    model.set_water_depth(depth=depth)
    return model


def setup(case, *, device, implicit=False, refine=1, local_switching=False):
    """Keep the historical whole-grid pressure control explicit in comparisons."""
    options = {"implicit_gravity": True} if implicit else {}
    if implicit and local_switching is not None:
        options["local_switching"] = local_switching
    if case == "outlet":
        if refine != 1:
            raise ValueError(
                "The retained outlet fixture only exists on its native grid"
            )
        path = (
            Path(__file__).parent / "fixtures/fv1_retained_outlet_crop_0.4/inputs.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            ny, nx = data["depth"].shape
            model = create_overland_solver(
                nx=nx,
                ny=ny,
                dx=float(data["dx"]),
                dy=float(data["dy"]),
                bed_elevation=data["bed"],
                manning_n=data["roughness"],
                active_mask=data["mask"].astype(bool),
                device=device,
                **options,
            )
            model.set_water_depth(depth=data["depth"])
            model.set_momentum(hu=data["hu"], hv=data["hv"])
            model.set_boundary_type_qx(boundary_type=data["bx"])
            model.set_boundary_type_qy(boundary_type=data["by"])
            model.set_boundary_stage_qx(stage=data["sx"])
            model.set_boundary_stage_qy(stage=data["sy"])
            return model, float(data["duration"])
    if case in BASINS:
        nx, ny, amplitude = BASINS[case]
        initial = basin(nx, ny, refine=refine, amplitude=amplitude, device=device)
        return raster(**initial, **options), 64.0
    if case == "weak":
        # A small wet-bed dam break decays below a face-jump threshold
        # well before the shock is resolved.
        _, x = np.indices((5 * refine, 128 * refine))
        model = raster(
            depth=1.0 + 0.08 * (x < 64 * refine),
            bed=np.zeros_like(x),
            dx=2.0 / refine,
            rough=0.0,
            device=device,
            **options,
        )
        return model, 20.0
    if case == "rain":
        ny, nx = 96 * refine, 160 * refine
        j, i = np.indices((ny, nx))
        x, y = (2.0 * i + 1.0) / nx - 1.0, (2.0 * j + 1.0) / ny - 1.0
        bed = 0.68 * (x**2 + 1.35 * y**2) + 0.045 * np.sin(4 * x) * np.sin(5 * y)
        model = raster(
            depth=np.maximum(0.55 - bed, 0.0),
            bed=bed,
            dx=5.0 / refine,
            rough=0.04 + 0.015 * x,
            device=device,
            **options,
        )
        model.set_rainfall_hyetograph(
            times_s=[0, 60, 150, 210, 240],
            rates_m_s=np.array([0, 160, 80, 0, 0]) / 3.6e6,
        )
        model.set_rainfall_spatial_multiplier(multiplier=1.0 + 0.5 * x)
        model.set_exponential_infiltration(
            f0=12.0 / 3.6e6, fd=0.002, conductivity=4.0 / 3.6e6
        )
        return model, 240.0
    if case not in ("ritter", "stoker", "thacker"):
        raise ValueError(f"Unknown test case {case}")
    domain = analytical_domain(
        name=case, dx=2.5 / refine, length=640.0, width=40.0, gravity=9.81
    )
    model = raster(
        depth=domain.initial[..., 0],
        bed=domain.bed,
        dx=domain.dx,
        rough=domain.manning,
        device=device,
        **options,
    )
    model.set_momentum(hu=domain.initial[..., 1], hv=domain.initial[..., 2])
    return model, domain.duration


def simulate(case, *, device, implicit=False, refine=1, samples=1):
    """Only the synchronized hydraulic loop is timed. Sampled replays are separate."""
    model, duration = setup(case, device=device, implicit=implicit, refine=refine)
    steps = trials = iterations = projected = failures = sweeps = 0
    seconds = residual_fraction = 0.0
    fields = []
    for _ in range(samples):
        report = model.run_device_loop(duration=duration / samples)
        steps += report["steps"]
        trials += report["rejected_cfl_trials"]
        projected += report.get("pressure_steps", 0)
        iterations += report.get("pressure_iterations", 0)
        sweeps += report.get("pressure_chebyshev_sweeps", 0)
        failures += report.get("pressure_retries", 0)
        residual_fraction = max(
            residual_fraction, report.get("pressure_residual_fraction", 0.0)
        )
        seconds += report["loop_seconds"]
        fields.append(np.stack((model.get_water_depth(), *model.get_momentum())))
    fields = np.stack(fields)
    water = model.cumulative_accounting()
    if (
        not np.isfinite(fields).all()
        or fields[:, 0].min() < 0
        or abs(water["residual"]) > 1e-9 * max(1.0, model.initial_volume)
    ):
        raise ArithmeticError(f"Invalid state or water balance for {case}")
    return fields, {
        "method": model.method_name,
        "integration": model.integration,
        "mode": model.execution_mode,
        "cuda_graph": report["cuda_graph"],
        "gravity": model.gravity,
        "steps": steps,
        "rejected": trials,
        "pressure_steps": projected,
        "iterations": iterations,
        "chebyshev_sweeps": sweeps,
        "pressure_retries": failures,
        "residual_fraction": residual_fraction,
        "wall_s": seconds,
        "water": water,
    }


def errors(state, reference):
    """Depth and both conserved momentum components, compared at common cell averages."""
    count, _, ny, nx = state.shape
    factor = reference.shape[-1] // nx
    target = reference.reshape(count, 3, ny, factor, nx, factor).mean(axis=(3, 5))
    delta = state - target
    return {
        "rmse_h_hu_hv": np.sqrt(np.mean(delta**2, axis=(0, 2, 3))).tolist(),
        "max_depth_error_m": float(np.max(np.abs(delta[:, 0]))),
    }


def compare(case, *, device, repeats=3, refine=1):
    """Alternate the two integrators after warmup and check four common sample times."""
    if repeats < 1 or refine < 1:
        raise ValueError("Use positive repeat and refinement counts")
    times = {False: [], True: []}
    end_to_end = {False: [], True: []}
    results = {}
    for trial in range(repeats + 1):
        for implicit in (False, True) if trial % 2 else (True, False):
            began = perf_counter()
            _, record = simulate(case, device=device, implicit=implicit)
            elapsed = perf_counter() - began
            seconds = record.pop("wall_s")
            if trial:
                times[implicit].append(seconds)
                end_to_end[implicit].append(elapsed)
                if results[implicit] != record:
                    raise ArithmeticError("Non-reproducible solve diagnostics")
            results[implicit] = record
    reference, _ = simulate(case, device=device, refine=refine, samples=4)
    rows = {}
    for implicit, label in ((False, "default"), (True, "semi_implicit")):
        samples, _ = simulate(case, device=device, implicit=implicit, samples=4)
        rows[label] = dict(
            **results[implicit],
            times_s=times[implicit],
            median_s=median(times[implicit]),
            end_to_end_s=end_to_end[implicit],
            end_to_end_median_s=median(end_to_end[implicit]),
            sampled_error=errors(samples, reference),
        )
        if case == "weak":
            x = (np.arange(128) + 0.5 - 64) * 2.0
            exact = weak_dam_depth(x, dx=2.0, time=20.0)
            rows[label]["final_sample_stoker_depth_rmse_m"] = float(
                np.mean((samples[-1, 0] - exact) ** 2) ** 0.5
            )
    return dict(
        case=case,
        reference_refinement=refine,
        **rows,
        speedup=median(times[False]) / median(times[True]),
        end_to_end_speedup=median(end_to_end[False]) / median(end_to_end[True]),
    )


if __name__ == "__main__":
    wp.init()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0" if wp.is_cuda_available() else "cpu"
    )
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--refine",
        type=int,
        default=1,
        help="Reference grid refinement along each axis",
    )
    args = parser.parse_args()
    selected = args.case or CASES
    if args.refine != 1 and "outlet" in selected:
        parser.error(
            "For fine references use --case to select cases other than the fixed outlet raster"
        )
    for name in selected:
        result = compare(
            name, device=args.device, repeats=args.repeats, refine=args.refine
        )
        print(json.dumps(result, indent=2), flush=True)
