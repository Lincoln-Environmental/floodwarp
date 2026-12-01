"""Attribute Purau wet-step cost and timestep count using one saved crest."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import HancockSolver
from validation.final_catchment_qualification import prepare_purau
from validation.fv2_orton_matrix import atomic_json


def create_solver(*, inputs, state, soil, time_s, options, device):
    """Start a specified operator on the same physical state and forcing.

    :param inputs: Archives with terrain, forcing, boundaries and controls.
    :param state: Conservative field from the outlet crest interval.
    :param soil: Cumulative infiltration field at the crest.
    :param time_s: Absolute time of the stored field.
    :param options: Bed, CFL and scheduling controls.
    :param device: Warp device identifier.
    """
    with np.load(inputs, allow_pickle=False) as data:
        settings = json.loads(data["settings"].item())
        cls = HancockSolver if "manning_precision" in options else FullSWESolver
        solver = cls(
            **settings, **options, device=device, bed_elevation=data["bed"],
            manning_n=data["manning"], active_mask=data["active"],
        )
        if "bx" in data:
            solver.set_boundary_type_qx(boundary_type=data["bx"])
            solver.set_boundary_stage_qx(stage=data["sx"])
        solver.set_boundary_type_qy(boundary_type=data["by"])
        solver.set_boundary_stage_qy(stage=data["sy"])
        solver.set_source_rates(rain=data["rain"], infil=data["infil"])
        solver.set_exponential_infiltration(f0=data["f0"], fd=data["fd"], conductivity=data["conductivity"])
        solver.set_rainfall_hyetograph(times_s=data["times"], rates_m_s=data["rates"])
        solver.set_rainfall_spatial_multiplier(multiplier=data["multiplier"])
    solver.q.assign(state.reshape(-1, 3))
    solver._fields["soil"].assign(soil.ravel())
    solver._fields["maximum"].assign(np.ascontiguousarray(state[..., 0]).ravel())
    solver.initial_volume = float(state[..., 0].sum() * solver.dx * solver.dy)
    solver.time = time_s
    return solver


def measure(*, inputs, fields, receipt, device, duration_s, variants):
    """Measure one short matched window per formulation or schedule.

    :param inputs: Original matched event input archive.
    :param fields: Completed run arrays with the crest snapshot.
    :param receipt: Completed run metadata with the snapshot time.
    :param device: Warp device identifier.
    :param duration_s: Shared physical duration of the continuation.
    :param variants: Named solver control dictionaries.
    """
    with np.load(fields, allow_pickle=False) as data:
        if receipt is None:
            time_s = json.loads(data["metadata"].item())["time"]
            with np.load(inputs, allow_pickle=False) as archive:
                shape = archive["active"].shape
            initial = data["q"].reshape(*shape, 3)
            soil = data["soil"]
        else:
            time_s = json.loads(receipt.read_text())["peak_interval_end_s"]
            initial = data["peak_state"]
            soil = np.zeros(initial.shape[:2])
    output = {}
    for name, options in variants.items():
        solver = create_solver(inputs=inputs, state=initial, soil=soil, time_s=time_s,
                               options=options, device=device)
        solver.run_device_loop(duration=1.0, use_cuda_graph=True)
        solver.q.assign(initial.reshape(-1, 3))
        solver._fields["soil"].assign(soil.ravel())
        solver.time = time_s
        wp.synchronize_device(device=device)
        start = perf_counter()
        stats = solver.run_device_loop(duration=duration_s, use_cuda_graph=True)
        elapsed = perf_counter() - start
        output[name] = dict(
            steps=stats["steps"], wall_s=elapsed, hydraulic_s=stats["loop_seconds"],
            ms_per_step=1000 * stats["loop_seconds"] / stats["steps"],
            min_dt_s=stats["dt_min_s"], mean_dt_s=stats["dt_mean_s"],
            execution=solver.execution_diagnostics(), controls=options,
        )
        print(name, output[name], flush=True)
    return dict(time_s=time_s, duration_s=duration_s, variants=output, device=wp.get_device(device).name)


if __name__ == "__main__":
    directory = Path("outputs/final_qualification")
    inputs = directory / "purau5_inputs.npz"
    fields = directory / "purau5_fv1_sparse.npz"
    receipt = directory / "purau5_fv1_sparse.json"
    output = directory / "purau5_cost_probe.json"
    device = "cuda:0"
    duration_s = 300.0
    variants = {
        "constant_sparse": dict(bed_reconstruction="constant", execution_mode="sparse"),
        "limited_doubled_sparse": dict(
            bed_reconstruction="limited_linear", cfl_depth_bound="doubled", execution_mode="sparse",
        ),
        "limited_endpoint_sparse": dict(bed_reconstruction="limited_linear", cfl_trace_revision=1,
                                        execution_mode="sparse"),
        "limited_dry_fan_sparse": dict(bed_reconstruction="limited_linear", execution_mode="sparse"),
        "limited_dry_fan_dense": dict(bed_reconstruction="limited_linear", execution_mode="dense"),
    }
    if sys.argv[1:] == ["matched"]:
        reference = Path("../Overlander/.external/actual_purau_fv1/run_20261101T011449_568400Z")
        inputs = directory / "purau5_matched_inputs.npz"
        fields = reference / "checkpoints/hour_0025.npz"
        receipt = None
        output = directory / "purau5_matched_cost_probe.json"
        if not inputs.exists():
            prepare_purau(archive=reference, output=inputs)
        variants = {
            "constant_sparse": variants["constant_sparse"],
            "limited_dry_fan_sparse": variants["limited_dry_fan_sparse"],
            "hancock_wet_faces": dict(limiter="adaptive", manning_precision="fp32_power",
                                      flux_precision="fp32_wet", execution_mode="dense"),
            "hancock_combined": dict(limiter="adaptive", manning_precision="fp32_power",
                                     flux_precision="fp32_wet", predictor_precision="fp32_advection",
                                     execution_mode="dense"),
        }
    stats = measure(inputs=inputs, fields=fields, receipt=receipt, device=device,
                    duration_s=duration_s, variants=variants)
    atomic_json(path=output, value=stats)
