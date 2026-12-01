"""Run selected complete archived catchment events on a single CUDA device."""

from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.fv2_solver import HancockSolver
from validation.fv2_orton_matrix import atomic_json, dry_initial, forcing_check, geometry


def prepare_orton(*, checkpoint, factor, output):
    """Prepare a dry initial state with the archived Orton Bradley inputs.

    :param checkpoint: Original fine-grid checkpoint with the complete inputs.
    :param factor: Coarsening ratio relative to the 5 m grid.
    :param output: Prepared NPZ for matched runtime measurements.
    """
    state = dry_initial(checkpoint=checkpoint)
    fields, mapping = geometry(state=state, factor=factor)
    spacing = state["configuration"]["dx"] * factor
    forcing = forcing_check(state=state, data=fields, dx=spacing)
    metadata = dict(state["configuration"], nx=fields["active"].shape[1],
                    ny=fields["active"].shape[0], dx=spacing, dy=spacing)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez(output, **fields, times=state["rain_times"], rates=state["rain_rates"],
             settings=json.dumps(metadata),
             provenance=json.dumps(dict(source=str(checkpoint), sha256=digest,
                                        geometry=mapping, forcing=forcing)))


def prepare_purau_surface_only(*, package, stage_line, output, stage_distance_m, stage_m,
                  maximum_dt, minimum_dt, cfl, gravity, dry_depth):
    """Convert the archived Purau surface-only event into ordinary SWE inputs.

    :param package: Prepared 5 m terrain, mapped roughness and 48 h rainfall.
    :param stage_line: Existing north-coast stage line in the terrain CRS.
    :param output: Prepared NPZ for matched measurements.
    :param stage_distance_m: Maximum distance from the line to a north-facing face.
    :param stage_m: Archive's constant exterior sea stage.
    :param maximum_dt: Surface timestep cap in seconds.
    :param minimum_dt: Surface timestep failure threshold in seconds.
    :param cfl: Dimensionless CFL number.
    :param gravity: Gravitational acceleration in metres per second squared.
    :param dry_depth: Surface dry threshold in metres.
    """
    import shapely

    manifest = json.loads(package.with_suffix(".json").read_text())
    grid = manifest["grid"]
    dx, dy = grid["dx"], grid["dy"]
    with np.load(package, allow_pickle=False) as data:
        active = data["active_mask"][::-1]
        bed = np.where(active, data["bed_elevation"][::-1], 0.0)
        manning = np.where(active, data["manning_n"][::-1], 0.0)
        east = data["x_coords"]
        north = data["y_coords"][::-1]
        times, rates = data["rainfall_node_times_s"], data["rainfall_node_rates_m_per_s"]
    shape = active.shape
    interior = np.r_[active[1:], np.zeros_like(active[:1])]
    row, col = np.nonzero(active & ~interior)
    feature = json.loads(stage_line.read_text())["features"][0]
    distances = shapely.distance(
        shapely.points(east[col], north[row] + dy / 2), shapely.geometry.shape(feature["geometry"]),
    )
    selected = distances <= stage_distance_m
    if not selected.any():
        raise ValueError("No Purau north-facing coast faces intersect the stage buffer")
    by = np.zeros((shape[0] + 1, shape[1]), dtype=np.int32)
    by[row[selected] + 1, col[selected]] = 3
    sy = np.where(by == 3, stage_m, 0.0)
    zeros = np.zeros(shape)
    metadata = dict(nx=shape[1], ny=shape[0], dx=dx, dy=dy, maximum_dt=maximum_dt,
                    minimum_dt=minimum_dt, cfl=cfl, gravity=gravity, dry_depth=dry_depth)
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = dict(source=str(package), sha256=digest, model_hash=manifest["model_hash"],
                      bounds=grid["bounds"], stage_faces=int(selected.sum()),
                      stage_line_sha256=hashlib.sha256(stage_line.read_bytes()).hexdigest(),
                      stage_distance_m=stage_distance_m, stage_m=stage_m,
                      infiltration="zero capacity from archived surface-only case",
                      forcing=manifest["rainfall"])
    np.savez(output, active=active, bed=bed, manning=manning, by=by, sy=sy,
             rain=zeros, infil=zeros, f0=zeros, fd=np.ones(shape), conductivity=zeros,
             multiplier=active.astype(float), times=times, rates=rates,
             settings=json.dumps(metadata), provenance=json.dumps(provenance))


def prepare_purau(*, archive, output):
    """Convert the frozen Purau reference inputs without changing physical fields.

    :param archive: Completed reference run containing the inputs and manifest.
    :param output: Standalone FloodWarp input archive.
    """
    manifest = json.loads((archive / "configuration.json").read_text())
    options = manifest["settings"]
    source = archive / "physical_inputs.npz"
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["physical_sha256"]:
        raise ValueError("The archived Purau physical input checksum differs")
    with np.load(source, allow_pickle=False) as data:
        fields = {name: data[name] for name in (
            "bed", "manning", "active", "f0", "fd", "conductivity", "multiplier", "times", "rates",
        )}
        fields.update(bx=data["types_x"], by=data["types_y"], sx=data["stages_x"], sy=data["stages_y"])
    active = fields["active"]
    dx = options["spacing_m"]
    settings = dict(options["numerical"], ny=active.shape[0], nx=active.shape[1], dx=dx, dy=dx)
    provenance = dict(
        source=str(source), sha256=digest, source_commit=manifest["source_commit"],
        model_hash=manifest["model_hash"], bounds=manifest["bounds"],
        stage_faces=manifest["coastal_faces"], stage_m=options["stage_m"],
        rainfall_depth_m=manifest["extended_rainfall_depth_m"],
        expected_event_rain_m3=manifest["expected_event_rain_m3"],
        storm_duration_s=options["storm_duration_s"],
    )
    zero = np.zeros(active.shape)
    np.savez(output, **fields, rain=zero, infil=zero,
             settings=json.dumps(settings), provenance=json.dumps(provenance))


def load_solver(*, source, method, execution, device):
    """Construct a dry solver from matched terrain, boundaries and forcing.

    :param source: Prepared catchment NPZ.
    :param method: FV1, Hancock with FP64 faces, wet faces or combined arithmetic.
    :param execution: Explicit dense, sparse or tiled schedule.
    :param device: Warp device identifier.
    """
    with np.load(source, allow_pickle=False) as data:
        config = json.loads(data["settings"].item())
        cls = HancockSolver
        if method == "fv1":
            cls = FullSWESolver
            config.update(bed_reconstruction="limited_linear", cfl_depth_bound="trace_envelope")
        else:
            config.update(limiter="adaptive", manning_precision="fp32_power")
            if method in ("wet_faces", "combined"):
                config["flux_precision"] = "fp32_wet"
            if method == "combined":
                config["predictor_precision"] = "fp32_advection"
        solver = cls(
            **config, bed_elevation=data["bed"], active_mask=data["active"],
            manning_n=data["manning"], device=device, execution_mode=execution,
        )
        if "bx" in data:
            solver.set_boundary_type_qx(boundary_type=data["bx"])
        if "sx" in data:
            solver.set_boundary_stage_qx(stage=data["sx"])
        solver.set_boundary_type_qy(boundary_type=data["by"])
        solver.set_boundary_stage_qy(stage=data["sy"])
        solver.set_source_rates(rain=data["rain"], infil=data["infil"])
        solver.set_exponential_infiltration(f0=data["f0"], fd=data["fd"],
                                            conductivity=data["conductivity"])
        solver.set_rainfall_hyetograph(times_s=data["times"], rates_m_s=data["rates"])
        solver.set_rainfall_spatial_multiplier(multiplier=data["multiplier"])
        provenance = json.loads(data["provenance"].item())
    return solver, provenance


def boundary_volumes(*, solver):
    """Return the total outward and inward volumes in cubic metres.

    :param solver: Solver whose cumulative boundary ledger will be sampled.
    """
    return [float(solver._fields[key].numpy().sum()) for key in ("outflow", "inflow")]


def measure(*, source, method, execution, device, end_s, sample_s, output):
    """Measure one event from input loading through returned result fields.

    :param source: Matched prepared inputs.
    :param method: Arithmetic and formulation selection.
    :param execution: Scheduling selection.
    :param device: CUDA device.
    :param end_s: Exact simulated event horizon.
    :param sample_s: Matched interval for discharge and peak snapshots.
    :param output: Stem for JSON receipt and NPZ arrays.
    """
    if output.with_suffix(".json").exists():
        raise FileExistsError(f"A complete timing already exists at {output}")
    warm, _ = load_solver(source=source, method=method, execution=execution, device=device)
    warm.run_device_loop(duration=1.0, use_cuda_graph=True)
    del warm
    wp.synchronize_device(device=device)
    start = perf_counter()
    solver, provenance = load_solver(source=source, method=method, execution=execution, device=device)
    wp.synchronize_device(device=device)
    loaded = perf_counter() - start
    times = np.r_[np.arange(float(sample_s), end_s, sample_s), end_s]
    history = []
    previous = np.zeros(2)
    previous_time = 0.0
    peak_discharge = -np.inf
    peak_state = None
    design_state = None
    design_maximum = None
    hydraulic = 0.0
    for target in times:
        stats = solver.run_device_loop(duration=float(target - solver.time), use_cuda_graph=True)
        hydraulic += stats["loop_seconds"]
        volume = np.asarray(boundary_volumes(solver=solver))
        discharge = (volume - previous) / (target - previous_time)
        history.append(discharge)
        if discharge[0] - discharge[1] > peak_discharge:
            peak_discharge = discharge[0] - discharge[1]
            peak_state = solver.get_conservative_state().copy()
        if target == provenance.get("storm_duration_s", solver._times[-1]):
            design_state = solver.get_conservative_state().copy()
            design_maximum = solver.get_max_water_depth().copy()
        previous = volume
        previous_time = target
        if target % 7200 == 0:
            print(output.name, f"{target / 3600:g} h", solver.steps, round(perf_counter() - start, 1), flush=True)
    q = solver.get_conservative_state()
    maximum = solver.get_max_water_depth()
    ledger = solver.cumulative_accounting()
    wp.synchronize_device(device=device)
    elapsed = perf_counter() - start
    active = solver._active
    if not np.isfinite(q).all() or np.any(q[..., 0] < 0) or not np.isfinite(maximum).all():
        raise ArithmeticError("Invalid catchment fields")
    if abs(ledger["residual"]) > 1.0e-8 * max(1.0, ledger["rain"] + ledger["boundary_inflow"]):
        raise ArithmeticError(f"Catchment water balance failed: {ledger}")
    discharge = np.asarray(history)
    net = discharge[:, 0] - discharge[:, 1]
    peak = int(np.argmax(net))
    stats = dict(
        provenance=provenance, method=method, execution=execution, cuda_graph=True,
        device=wp.get_device(device).name, end_s=end_s, sample_s=sample_s,
        loading_s=loaded, hydraulic_s=hydraulic, runtime_s=elapsed,
        configuration=solver.numerical_configuration(), precision=solver.numerical_precision(),
        steps=solver.steps, active_cells=int(active.sum()), raster_cells=active.size,
        peak_pool_bytes=wp.get_mempool_used_mem_high(device=device),
        live_pool_bytes=wp.get_mempool_used_mem_current(device=device),
        peak_net_m3_s=float(net[peak]), peak_interval_end_s=float(times[peak]), ledger=ledger,
        max_depth_quantiles_m=np.percentile(maximum[active], (50, 90, 95, 99, 100)).tolist(),
        extent_m2=[float(np.count_nonzero(active & (maximum >= threshold)) * solver.dx * solver.dy)
                   for threshold in (0.01, 0.05, 0.1)],
    )
    arrays = dict(q=q, maximum=maximum, peak_state=peak_state, times=times, discharge=discharge)
    if design_state is not None:
        arrays.update(design_state=design_state, design_maximum=design_maximum)
    np.savez(output.with_suffix(".npz"), **arrays)
    atomic_json(path=output.with_suffix(".json"), value=stats)
    print(output.name, f"{elapsed:.1f} s", solver.steps, peak_discharge, flush=True)


if __name__ == "__main__":
    directory = Path("outputs/final_qualification")
    directory.mkdir(parents=True, exist_ok=True)
    orton_checkpoint = Path("outputs/sparse_fv1_event_modified_8/checkpoint-259200.npz")
    cases = {
        "orton5": 1, "orton10": 2, "orton20": 4,
        "purau5_matched": None, "purau5_surface_only": None,
    }
    methods = ("fv1", "hancock", "wet_faces", "combined")
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python -m validation.final_catchment_qualification CASE METHOD EXECUTION")
    case, method, execution = sys.argv[1:]
    if case not in cases or method not in methods:
        raise SystemExit(f"Choose a case from {tuple(cases)} and a method from {methods}")
    device = "cuda:0"
    sample_s = 300
    event_horizon_s = 259200
    source = directory / (case + "_inputs.npz")
    if not source.exists() and cases[case] is not None:
        prepare_orton(checkpoint=orton_checkpoint, factor=cases[case], output=source)
    if case == "purau5_matched":
        reference = Path("../Overlander/.external/actual_purau_fv1/run_20261101T011449_568400Z")
        sample_s = 900
        if not source.exists():
            prepare_purau(archive=reference, output=source)
    if case == "purau5_surface_only":
        event_horizon_s = 172800
        if not source.exists():
            package = Path("../floodfm_data/examples/purau_point_1579834_5167991_catchment_model/model_inputs.npz")
            stage_line = directory / "purau_stage_line.geojson"
            prepare_purau_surface_only(package=package, stage_line=stage_line, output=source,
                          stage_distance_m=30.0, stage_m=0.0, maximum_dt=60.0,
                          minimum_dt=1.0e-6, cfl=0.4, gravity=9.81, dry_depth=1.0e-4)
    measure(source=source, method=method, execution=execution, device=device,
            end_s=event_horizon_s, sample_s=sample_s,
            output=directory / f"{case}_{method}_{execution}")
