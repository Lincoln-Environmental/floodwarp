"""Reusable local rainfall-run preparation and execution; no UI framework imports."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import hashlib
import io
import inspect
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from floodwarp import __version__, FullSWESolver, create_overland_solver
from floodwarp.inputs import (boundary_faces, read_active_mask, read_aligned_field,
                             read_terrain, with_active_mask, write_raster)
from floodwarp.model import advance, create_model, diagnostics, model_time, save_checkpoint, series_values
from floodwarp.sampling import sample_targets
from floodwarp.run_metrics import new_run_metrics, accumulate_advance, finish_run_metrics
from floodwarp.solver_defaults import (
    DEFAULT_FV1_BED_RECONSTRUCTION, DEFAULT_HANCOCK_LIMITER, DEFAULT_HANCOCK_MANNING_PRECISION,
    DEFAULT_SOLVER_METHOD, THIN_FILM_FLUX_REVISION,
    canonical_solver_method, full_swe_precision, fv1_cfl_options,
)
from floodwarp.ui_fields import aligned_coefficient, active_range, rate_factor, read_boundary_csv, numerical_options


@dataclass(frozen=True)
class RunConfig:
    dem: str
    rainfall_csv: str
    output_parent: str
    vertical_datum: str
    duration_s: float = 120.
    domain_mode: str = 'all'
    domain: str = ''
    distribution: str = 'uniform'
    multiplier: str = ''
    manning_n: float = .03
    infiltration_mm_h: float = 0.
    device: str = 'auto'
    boundary: str = 'free'
    interval_s: float = 60.
    roughness_mode: str = 'uniform'
    roughness_map: str = ''
    infiltration_mode: str = 'uniform'
    infiltration_map: str = ''
    infiltration_map_units: str = 'mm_h'
    infiltration_f0_map: str = ''
    infiltration_fd_map: str = ''
    infiltration_k_map: str = ''
    boundary_csv: str = ''
    boundary_stage_datum: str = ''
    rainfall_units: str = 'hours_mm_h'
    rainfall_end: str = 'zero_node'
    numerical_profile: str = 'ordinary'
    preset_manifest: str = ''
    checkpoint_interval_s: float = 0.
    solver_method: str = DEFAULT_SOLVER_METHOD
    bed_reconstruction: str | None = None
    cfl_depth_bound: str | None = None
    cfl_trace_revision: int | None = None
    boundary_series_json: str = ''
    record_frames: bool = False
    animation_interval_s: float | None = None
    terrain_source_manifest: str = ''
    culverts_json: str = ''
    pumps_json: str = ''

    @classmethod
    def from_submission(cls, *, options):
        """Resolve browser submissions and methodless historical payloads."""
        if "solver_method" in options:
            return cls(**options)
        return cls.from_saved(options=options)

    @classmethod
    def from_saved(cls, *, options):
        """Supply the recorded-era defaults for requests saved before these controls."""
        replay = {"solver_method": "fv1", **options}
        if canonical_solver_method(method=replay["solver_method"]) == "fv1":
            if "solver_method" not in options and replay.get("bed_reconstruction") is None:
                replay["bed_reconstruction"] = "constant"
            replay.setdefault("cfl_depth_bound", "doubled")
            if replay["cfl_depth_bound"] == "trace_envelope":
                replay.setdefault("cfl_trace_revision", 1)
        return cls(**replay)


@dataclass
class PreparedRun:
    config: RunConfig
    terrain: object
    times_s: np.ndarray
    rates_m_s: np.ndarray
    multiplier: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    summary: dict
    roughness: object
    infiltration: object
    exponential_soil: dict | None
    stage_x: np.ndarray
    stage_y: np.ndarray
    stage_series: dict
    structures: tuple = ()


def file_identity(*, path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter_read(stream=stream):
            digest.update(block)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest.hexdigest())


def iter_read(*, stream):
    while block := stream.read(1024 * 1024):
        yield block


def read_hyetograph(*, path, duration_s, units='hours_mm_h', end_behavior='zero_node'):
    """Linear nodes; a final zero node defines event end, then zero recession."""
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if units not in ('hours_mm_h', 'seconds_m_s'):
            raise ValueError('Choose rainfall hours/mm/h or seconds/m/s units explicitly')
        columns = ['time_h', 'rainfall_mm_h'] if units == 'hours_mm_h' else ['time_s', 'rainfall_m_s']
        if reader.fieldnames != columns:
            raise ValueError(f'Rainfall CSV header must be exactly {columns[0]},{columns[1]}; discharge is not rainfall')
        try:
            rows = []
            for row in reader:
                if set(row) != set(columns):
                    raise ValueError('Unexpected rainfall columns')
                rows.append([float(row[columns[0]]), float(row[columns[1]])])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError('Rainfall CSV must contain two numeric columns without missing values') from error
    values = np.asarray(rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2:
        raise ValueError('Rainfall needs at least two piecewise-linear samples')
    times, rates = (values[:, 0] * 3600., values[:, 1] / 3.6e6) if units == 'hours_mm_h' else (values[:, 0].copy(), values[:, 1].copy())
    if (not np.isfinite(values).all() or times[0] != 0. or
            np.any(np.diff(times) <= 0.) or np.any(rates < 0.)):
        raise ValueError('Rainfall needs finite increasing times starting at 0 and finite non-negative intensities')
    if times[-1] > duration_s:
        raise ValueError('Simulation duration must cover the entire rainfall event; increase duration or edit the CSV')
    if end_behavior == 'finite_support':
        return times, rates
    if end_behavior != 'zero_node':
        raise ValueError('Choose zero_node or finite_support rainfall end convention')
    if rates[-1] != 0.:
        raise ValueError('End the rainfall event with an explicit zero-intensity node; recession then stays dry')
    if times[-1] < duration_s:
        times = np.r_[times, duration_s]
        rates = np.r_[rates, 0.]
    return times, rates


def polygon_mask(*, path, terrain):
    import pyogrio
    from pyogrio.raw import read
    from affine import Affine
    from pyproj import CRS
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    from shapely import from_wkb
    from shapely.geometry import mapping

    if path.suffix.lower() not in ('.gpkg', '.geojson'):
        raise ValueError('Polygon domains support .gpkg (one layer) or .geojson with a declared CRS')
    declared_crs = None
    if path.suffix.lower() == '.geojson':
        declaration = json.loads(path.read_text()).get('crs')
        if not declaration:
            raise ValueError('GeoJSON requires an explicit crs member; use a GeoPackage to preserve declared CRS')
        if declaration.get('type') != 'name' or not declaration.get('properties', {}).get('name'):
            raise ValueError('GeoJSON crs must declare a valid named CRS; export to GeoPackage if needed')
        declared_crs = CRS.from_user_input(declaration['properties']['name'])
    if len(pyogrio.list_layers(path)) != 1:
        raise ValueError('Domain must contain one polygon layer; export the desired layer to a separate file')
    # Pyogrio declares its path argument positional-only.
    metadata, _, geometry_wkb, _ = read(path, columns=[], force_2d=True)
    if not metadata['crs']:
        raise ValueError('Polygon domain has no declared CRS; assign the correct CRS before running')
    source_crs = declared_crs if declared_crs is not None else CRS.from_user_input(metadata['crs'])
    geometries = []
    for wkb in geometry_wkb:
        polygon = from_wkb(geometry=wkb)
        if polygon is None or polygon.geom_type not in ('Polygon', 'MultiPolygon'):
            raise ValueError('Domain features must be nonempty Polygon or MultiPolygon geometries')
        if polygon.is_empty or not polygon.is_valid:
            raise ValueError('Domain contains invalid or empty polygons; repair them explicitly in GIS')
        geometries.append(transform_geom(src_crs=source_crs.to_wkt(),
            dst_crs=terrain.metadata['crs'], geom=mapping(ob=polygon)))
    if not geometries:
        raise ValueError('Polygon domain is empty')
    north_first = rasterize(shapes=geometries, out_shape=terrain.active.shape,
        transform=Affine(*terrain.metadata['transform'][:6]), fill=0, default_value=1,
        all_touched=False, dtype='uint8')
    return north_first[::-1].astype(bool)


def boundary_preset(*, terrain, preset):
    """FREE opens exterior-connected domain edges; enclosed inactive holes stay closed."""
    from scipy.ndimage import binary_fill_holes
    qx, qy = boundary_faces(terrain=terrain)
    if preset == 'closed':
        return qx, qy
    if preset != 'free':
        raise ValueError('Boundary must be free or closed')
    active = terrain.active
    exterior = ~binary_fill_holes(input=active)
    qx[:, 0][active[:, 0]] = 2
    qx[:, -1][active[:, -1]] = 2
    qy[0][active[0]] = 2
    qy[-1][active[-1]] = 2
    qx[:, 1:-1][(active[:, :-1] & exterior[:, 1:]) | (exterior[:, :-1] & active[:, 1:])] = 2
    qy[1:-1][(active[:-1] & exterior[1:]) | (exterior[:-1] & active[1:])] = 2
    return qx, qy


def available_devices():
    import warp as wp
    devices = [str(device) for device in wp.get_devices()]
    try:
        from gpu_execution.finite_volume import executable
    except ImportError:
        return devices
    if executable() is not None:
        devices.append("vulkan:0")
    return devices


def resolve_device(*, requested):
    devices = available_devices()
    if requested == 'auto':
        return next((device for device in devices if device.startswith('cuda:')), 'cpu')
    if requested not in devices:
        raise ValueError(f'Device {requested!r} unavailable; choose auto or one of {devices}')
    return requested


def numerical_defaults(*, profile='ordinary'):
    native = inspect.signature(obj=FullSWESolver).parameters
    factory = inspect.signature(obj=create_overland_solver).parameters
    resolved = dict(cfl=native['cfl'].default, dry_depth_m=native['dry_depth'].default,
        gravity_m_s2=native['gravity'].default,
        minimum_dt_s=factory['explicit_minimum_dt'].default,
        maximum_dt_s=factory['explicit_maximum_dt'].default,
        flux_scheme=native['flux_scheme'].default, thin_film_flux_revision=THIN_FILM_FLUX_REVISION,
        stage_boundary_momentum=native['stage_boundary_momentum'].default)
    overrides = numerical_options(profile=profile)
    for option, key in (('explicit_minimum_dt', 'minimum_dt_s'), ('explicit_maximum_dt', 'maximum_dt_s'),
            ('cfl', 'cfl'), ('dry_depth', 'dry_depth_m'), ('gravity', 'gravity_m_s2'),
            ('stage_boundary_momentum', 'stage_boundary_momentum')):
        if option in overrides:
            resolved[key] = overrides[option]
    return resolved


def fv1_ui_options(*, config, method):
    """Resolve FV1 reconstruction and CFL controls for preview and execution.

    :param config: Current or restored UI request.
    :param method: Canonical solver name.
    """
    overrides = numerical_options(profile=config.numerical_profile)
    if method != "fv1":
        return overrides
    bed = config.bed_reconstruction
    if bed is None:
        bed = overrides.get("bed_reconstruction", DEFAULT_FV1_BED_RECONSTRUCTION)
    if config.numerical_profile == "orton_bradley_matched" and bed != "constant":
        raise ValueError("The matched Orton Bradley profile requires constant-bed FV1")
    if bed not in ("constant", "limited_linear"):
        raise ValueError("FV1 bed_reconstruction requires constant or limited_linear")
    bound, revision = fv1_cfl_options(
        bed_reconstruction=bed, cfl_depth_bound=config.cfl_depth_bound,
        cfl_trace_revision=config.cfl_trace_revision,
    )
    return dict(overrides, bed_reconstruction=bed, cfl_depth_bound=bound, cfl_trace_revision=revision)


def resolved_run_config(*, config, summary):
    """Record the resolved method and FV1 controls in a persisted UI request.

    :param config: Submitted UI configuration.
    :param summary: Resolved preview created from the submitted configuration.
    """
    options = asdict(config)
    options["solver_method"] = summary["solver"]
    options["animation_interval_s"] = summary["animation_interval_s"]
    if summary["solver"] == "fv1":
        settings = summary["numerical_defaults"]
        options.update({name: settings[name] for name in
                        ("bed_reconstruction", "cfl_depth_bound", "cfl_trace_revision")})
    return options


def ui_cuda_graph(*, device):
    """Report whether the default device loop will use a conditional graph.

    :param device: Resolved Warp device name.
    """
    import warp as wp

    if device == "vulkan:0" or not wp.get_device(device).is_cuda:
        return False
    with wp.ScopedDevice(device=device):
        return wp.is_conditional_graph_supported()


def stage_conditions(*, qx, qy, sx, sy, series, identities, datum):
    conditions = []
    for axis, codes, stages in (('qx', qx, sx), ('qy', qy, sy)):
        constant = stages[codes == 3]
        if constant.size == 0:
            continue
        time_varying = axis in series
        levels = np.asarray(series[axis][1]) if time_varying else constant
        source = identities['boundary_series_json' if time_varying else 'boundary_csv']
        conditions.append(dict(axis=axis, faces=int(constant.size), source=source,
            kind='time_varying' if time_varying else 'constant',
            range_m=[float(levels.min()), float(levels.max())], vertical_datum=datum))
    return conditions


def prepared_signature(*, prepared):
    """Bind review to loaded fields as well as the source-file identities."""
    digest = hashlib.sha256()
    summary = prepared.summary
    controls = {key: summary[key] for key in (
        'solver', 'limiter', 'precision', 'execution', 'numerical_defaults', 'device',
        'cuda_graph', 'shape', 'cell_size_m', 'crs', 'transform', 'vertical_datum',
        'duration_s', 'interval_s', 'checkpoint_interval_s', 'record_frames', 'animation_interval_s', 'stage_series',
    )}
    controls['rainfall_end'] = prepared.config.rainfall_end
    if prepared.structures:
        controls['structures'] = prepared.structures
    digest.update(json.dumps(controls, sort_keys=True).encode())
    fields = (prepared.terrain.elevation, prepared.terrain.active, prepared.times_s, prepared.rates_m_s,
        prepared.multiplier, prepared.roughness, prepared.infiltration, prepared.qx, prepared.qy,
        prepared.stage_x, prepared.stage_y)
    if prepared.exponential_soil is not None:
        soil = prepared.exponential_soil
        fields += (soil['f0'], soil['fd'], soil['conductivity'])
    for values in fields:
        array = np.ascontiguousarray(values)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def read_ui_culverts(*, config, method, terrain, identities):
    if not config.culverts_json:
        return ()
    if method != 'fv1':
        raise ValueError('Choose corrected FV1 to run the supplied circular culverts')
    from floodwarp.full_swe_culverts import validate_culvert_definitions

    path = Path(config.culverts_json).expanduser()
    document = json.loads(path.read_text())
    if document.get('vertical_datum') != terrain.metadata['vertical_datum'] or document.get('row_order') != 'south_to_north':
        raise ValueError('Culvert coordinates must use the terrain datum and south-first solver row order')
    structures = document.get('structures')
    if not isinstance(structures, list) or not structures:
        raise ValueError('Supply one or more reviewed circular culvert definitions')
    ny, nx = terrain.active.shape
    canonical, _, _ = validate_culvert_definitions(structures=structures, ny=ny, nx=nx, active=terrain.active)
    identities['culverts_json'] = file_identity(path=path)
    return tuple(canonical)


def read_ui_pumps(*, config, method, terrain, identities, culverts):
    if not config.pumps_json:
        return ()
    if method not in ('fv1', 'fv1_hancock'):
        raise ValueError('Choose FV1 or MUSCL–Hancock for pump stations')
    from floodwarp.full_swe_pumps import prepare_pumps

    def unique_keys(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError('Duplicate key in pump JSON')
        return values

    path = Path(config.pumps_json).expanduser()
    data = path.read_bytes()
    document = json.loads(data, object_pairs_hook=unique_keys)
    if (not isinstance(document, dict) or document.get('vertical_datum') != terrain.metadata['vertical_datum']
            or document.get('row_order') != 'south_to_north'):
        raise ValueError('Pump stations require the terrain datum and south-first solver row order')
    pumps = document.get('structures')
    if not isinstance(pumps, list):
        raise ValueError('Supply pump stations in a structures list')
    prepare_pumps(active=terrain.active, dx=terrain.dx, dy=terrain.dy, pumps=pumps, passive=culverts)
    identities['pumps_json'] = dict(path=str(path.resolve()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return tuple(pumps)


def prepare_run(*, config):
    sample_targets(duration=config.duration_s, interval=config.interval_s)
    if not isinstance(config.record_frames, bool):
        raise ValueError('Choose whether to record 3D frames')
    frame_interval = config.animation_interval_s
    if frame_interval is not None and (not np.isfinite(frame_interval) or frame_interval <= 0.):
        raise ValueError('Animation interval must be finite and positive')
    if config.record_frames and frame_interval is None:
        frame_interval = config.interval_s
    if not np.isfinite(config.checkpoint_interval_s) or config.checkpoint_interval_s < 0.:
        raise ValueError('Checkpoint interval must be finite and non-negative; zero uses every diagnostic')
    if ((config.roughness_mode == 'uniform' and (not np.isfinite(config.manning_n) or config.manning_n <= 0)) or
            (config.infiltration_mode == 'uniform' and (not np.isfinite(config.infiltration_mm_h) or config.infiltration_mm_h < 0))):
        raise ValueError('Manning n must be positive; infiltration must be non-negative and finite')
    if not config.vertical_datum.strip():
        raise ValueError('Supply the DEM vertical datum, or explicitly use local for an unrecorded local datum')
    dem_path, rain_path = Path(config.dem).expanduser(), Path(config.rainfall_csv).expanduser()
    terrain = read_terrain(path=dem_path, vertical_datum=config.vertical_datum)
    identities = dict(dem=file_identity(path=dem_path), rainfall=file_identity(path=rain_path))
    terrain_source = None
    if config.terrain_source_manifest:
        path = Path(config.terrain_source_manifest).expanduser()
        terrain_source = json.loads(path.read_text())
        if terrain_source.get('dem_sha256') != identities['dem']['sha256']:
            raise ValueError('The prepared map terrain changed. Prepare the area again')
        identities['terrain_source_manifest'] = file_identity(path=path)
    if config.domain_mode != 'all':
        domain_path = Path(config.domain).expanduser()
        if config.domain_mode == 'raster':
            # Mask nodata is inactive; active field coverage is checked after intersection.
            terrain = read_active_mask(path=domain_path, terrain=terrain)
        elif config.domain_mode == 'polygon':
            mask = polygon_mask(path=domain_path, terrain=terrain)
            terrain = with_active_mask(terrain=terrain, active=mask & terrain.active)
        else:
            raise ValueError('Choose all valid DEM cells, raster mask or polygon domain')
        identities['domain'] = file_identity(path=domain_path)
    if not terrain.active.any():
        raise ValueError('Domain is empty after intersection with valid DEM cells')
    if config.distribution == 'uniform':
        multiplier = np.where(terrain.active, 1., 0.)
    elif config.distribution == 'map':
        multiplier_path = Path(config.multiplier).expanduser()
        multiplier = read_aligned_field(path=multiplier_path, terrain=terrain)
        if np.any(multiplier[terrain.active] < 0.):
            raise ValueError('Rainfall multipliers must be finite and non-negative over active cells; zero is valid')
        multiplier = np.where(terrain.active, multiplier, 0.)
        identities['multiplier'] = file_identity(path=multiplier_path)
    else:
        raise ValueError('Choose uniform rainfall or a spatial scaling map')
    roughness = config.manning_n
    if config.roughness_mode == 'map':
        path = Path(config.roughness_map).expanduser()
        roughness = aligned_coefficient(path=path, terrain=terrain, name='Manning n', positive=True)
        identities['roughness'] = file_identity(path=path)
    elif config.roughness_mode != 'uniform':
        raise ValueError('Roughness must be uniform or map')
    infiltration = config.infiltration_mm_h / 3.6e6
    exponential = None
    if config.infiltration_mode == 'map':
        path = Path(config.infiltration_map).expanduser()
        infiltration = aligned_coefficient(path=path, terrain=terrain, name='Infiltration capacity') * rate_factor(units=config.infiltration_map_units)
        identities['infiltration'] = file_identity(path=path)
    elif config.infiltration_mode == 'exponential':
        exponential = {}
        for key, filename in (('f0', config.infiltration_f0_map), ('fd', config.infiltration_fd_map), ('conductivity', config.infiltration_k_map)):
            path = Path(filename).expanduser()
            values = aligned_coefficient(path=path, terrain=terrain, name='Exponential infiltration '+key, positive=key=='fd')
            if key != 'fd':
                values = values * rate_factor(units=config.infiltration_map_units)
            else:
                values = np.where(terrain.active, values, 1.)
            exponential[key] = values
            identities['infiltration_'+key] = file_identity(path=path)
        if np.any(exponential['f0'][terrain.active] < exponential['conductivity'][terrain.active]):
            raise ValueError('Exponential infiltration requires initial capacity f0 >= final conductivity k')
        infiltration = 0.
    elif config.infiltration_mode != 'uniform':
        raise ValueError('Infiltration must be uniform, map or exponential')
    times, rates = read_hyetograph(path=rain_path, duration_s=config.duration_s,
        units=config.rainfall_units, end_behavior=config.rainfall_end)
    if config.boundary == 'custom':
        path = Path(config.boundary_csv).expanduser()
        qx, qy, sx, sy = read_boundary_csv(path=path, terrain=terrain, stage_datum=config.boundary_stage_datum)
        identities['boundary_csv'] = file_identity(path=path)
        boundary_rule = 'Explicit CSV faces; unlisted interfaces closed; absolute stage in declared datum'
    else:
        qx, qy = boundary_preset(terrain=terrain, preset=config.boundary)
        sx, sy = np.zeros_like(qx, dtype=float), np.zeros_like(qy, dtype=float)
        boundary_rule = 'FREE opens exterior-connected inactive interfaces and active raster edges; enclosed holes closed'
    if config.preset_manifest:
        identities['preset_manifest'] = file_identity(path=Path(config.preset_manifest).expanduser())
    preview_times, preview_rates = times, rates
    if config.rainfall_end == 'finite_support' and times[-1] < config.duration_s:
        preview_times, preview_rates = np.r_[times, times[-1], config.duration_s], np.r_[rates, 0., 0.]
    parent = Path(config.output_parent).expanduser().resolve()
    if not parent.is_dir():
        raise ValueError('Output parent must be an existing directory; create it or select another directory')
    method = canonical_solver_method(method=config.solver_method)
    if method not in ('fv1', 'fv1_hancock', 'fv2', 'fv1_muscl_euler'):
        raise ValueError("Choose a full-SWE method in the UI. Use create_model(solver_method='li') for local inertia.")
    if config.numerical_profile == 'orton_bradley_matched' and method != 'fv1':
        raise ValueError("The matched Orton Bradley profile requires FV1. Choose FV1 or the ordinary profile.")
    stage_series = {}
    if config.boundary_series_json:
        if method == 'fv1' or config.boundary != 'custom':
            raise ValueError('Time-varying stage in the UI requires explicit faces and a reconstructed solver')
        path = Path(config.boundary_series_json).expanduser()
        document = json.loads(path.read_text())
        if not document or document.keys() - {'qx', 'qy'}:
            raise ValueError('Stage series must identify the qx or qy axis')
        for axis, row in document.items():
            codes = qx if axis == 'qx' else qy
            if not (codes == 3).any():
                raise ValueError(f'{axis} stage series requires prescribed-stage faces')
            if row.get('vertical_datum', config.boundary_stage_datum) != config.boundary_stage_datum:
                raise ValueError(f'{axis} stage series datum differs from the declared boundary datum')
            times_stage, levels = series_values(series=(row['times_s'], row['stages_m']), name=axis + ' stage')
            if times_stage[-1] < config.duration_s:
                raise ValueError('Stage series must cover the full simulation, including recession')
            stage_series[axis] = (times_stage.tolist(), levels.tolist())
        identities['boundary_series_json'] = file_identity(path=path)
    culverts = read_ui_culverts(config=config, method=method, terrain=terrain, identities=identities)
    pumps = read_ui_pumps(config=config, method=method, terrain=terrain, identities=identities, culverts=culverts)
    conditions = stage_conditions(qx=qx, qy=qy, sx=sx, sy=sy, series=stage_series,
                                  identities=identities, datum=config.boundary_stage_datum)
    stage_range = [min(row['range_m'][0] for row in conditions),
                   max(row['range_m'][1] for row in conditions)] if conditions else None
    limiter = DEFAULT_HANCOCK_LIMITER if method == 'fv1_hancock' else None
    if method in ('fv2', 'fv1_muscl_euler'):
        limiter = 'mc'
    precision = full_swe_precision(
        manning_precision=DEFAULT_HANCOCK_MANNING_PRECISION if method == 'fv1_hancock' else 'fp64',
    )
    settings = numerical_defaults(profile=config.numerical_profile)
    if method == "fv1":
        options = fv1_ui_options(config=config, method=method)
        settings.update({name: options[name] for name in
                         ("bed_reconstruction", "cfl_depth_bound", "cfl_trace_revision")})
    device = resolve_device(requested=config.device)
    if device == "vulkan:0" and (method != "fv1_hancock" or culverts or pumps):
        raise ValueError("Direct Vulkan requires explicit Hancock without hydraulic structures")
    summary = dict(inputs=identities, solver=method, limiter=limiter, precision=precision,
        execution='sparse' if method == 'fv1' else 'dense',
        numerical_defaults=settings, numerical_profile=config.numerical_profile,
        device=device, cuda_graph=ui_cuda_graph(device=device), boundary=config.boundary,
        open_faces=int(np.count_nonzero(qx >= 2) + np.count_nonzero(qy >= 2)),
        free_faces=int(np.count_nonzero(qx == 2) + np.count_nonzero(qy == 2)),
        stage_faces=sum(row['faces'] for row in conditions), stage_range_m=stage_range,
        stage_series=stage_series, stage_conditions=conditions,
        boundary_rule=boundary_rule,
        manning_n=config.manning_n, roughness_mode=config.roughness_mode,
        roughness_range=active_range(values=roughness, terrain=terrain),
        infiltration_mm_h=config.infiltration_mm_h, infiltration_mode=config.infiltration_mode,
        infiltration_range_mm_h=active_range(values=np.asarray(infiltration)*3.6e6, terrain=terrain),
        exponential_ranges=None if exponential is None else {key: active_range(values=value, terrain=terrain) for key,value in exponential.items()},
        duration_s=config.duration_s, interval_s=config.interval_s, output_parent=str(parent),
        record_frames=config.record_frames, animation_interval_s=frame_interval if config.record_frames else None,
        checkpoint_interval_s=config.checkpoint_interval_s,
        active_cells=int(terrain.active.sum()), shape=list(terrain.active.shape),
        cell_size_m=[terrain.dx, terrain.dy], crs=terrain.metadata['crs'],
        transform=terrain.metadata['transform'], vertical_datum=config.vertical_datum,
        domain_rule='Cell centre inside polygon; intersect with valid DEM cells; no resampling',
        multiplier_range=[float(multiplier[terrain.active].min()), float(multiplier[terrain.active].max())],
        rainfall=f'{config.rainfall_units}; linear interpolation; {config.rainfall_end}; zero recession',
        rainfall_preview_times_s=preview_times.tolist(), rainfall_preview_rates_m_s=preview_rates.tolist(),
        rainfall_times_s=times.tolist(), rainfall_rates_m_s=rates.tolist())
    if terrain_source is not None:
        summary['terrain_source'] = terrain_source
    prepared = PreparedRun(config=config, terrain=terrain, times_s=times, rates_m_s=rates,
        multiplier=multiplier, qx=qx, qy=qy, summary=summary, roughness=roughness,
        infiltration=infiltration, exponential_soil=exponential, stage_x=sx, stage_y=sy,
        stage_series=stage_series, structures=culverts+pumps)
    if culverts:
        summary['culverts'] = list(culverts)
    if pumps:
        summary['pumps'] = list(pumps)
    summary['prepared_signature'] = prepared_signature(prepared=prepared)
    return prepared


def create_run_model(*, prepared):
    config = prepared.config
    method = prepared.summary['solver']
    solver_options = fv1_ui_options(config=config, method=method)
    if prepared.structures:
        solver_options['structures'] = prepared.structures
    model = create_model(terrain=prepared.terrain, solver_method=method,
        manning_n=prepared.roughness, infiltration=prepared.infiltration,
        rainfall_series=(prepared.times_s, prepared.rates_m_s), boundary_qx=prepared.qx,
        boundary_qy=prepared.qy, stage_qx=prepared.stage_x, stage_qy=prepared.stage_y,
        stage_series_qx=prepared.stage_series.get('qx'), stage_series_qy=prepared.stage_series.get('qy'),
        stage_datum=config.boundary_stage_datum or None, device=prepared.summary['device'],
        rainfall_end_behavior='finite_support' if config.rainfall_end == 'finite_support' else 'require_coverage',
        **solver_options)
    if prepared.exponential_soil is not None:
        model.solver.set_exponential_infiltration(**prepared.exponential_soil)
    model.solver.set_rainfall_spatial_multiplier(multiplier=prepared.multiplier)
    model.identity['fields']['ui_rainfall_multiplier'] = hashlib.sha256(prepared.multiplier.tobytes()).hexdigest()
    return model


def write_json(*, path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def create_run_directory(*, parent):
    return Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('floodwarp-%Y%m%dT%H%M%SZ-'), dir=parent))


def source_identity():
    stamp = Path(__file__).with_name('_build_info.json')
    if stamp.exists():
        return json.loads(stamp.read_text())
    root = Path(__file__).resolve().parents[2]
    if (root/'.git').exists() and (root/'pyproject.toml').exists():
        revision = subprocess.run(args=['git', '-C', str(root), 'rev-parse', 'HEAD'],
            capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(args=['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
            capture_output=True, text=True, check=True).stdout.strip()
        return dict(commit=revision, source='checkout', tracked_changes=bool(dirty))
    return dict(commit=None, source='unidentified source; use a stamped release distribution for revision provenance')


def output_targets(*, summary):
    """Yield each required advance time and the products due at that time."""
    events = {}
    duration = summary['duration_s']
    diagnostic = sample_targets(duration=duration, interval=summary['interval_s'])
    for target in diagnostic:
        events[target] = {'diagnostic'}
    for name, interval in (('checkpoint', summary['checkpoint_interval_s']),
                           ('animation', summary['animation_interval_s'])):
        if interval is None:
            continue
        for target in sample_targets(duration=duration, interval=interval) if interval else diagnostic:
            events.setdefault(target, set()).add(name)
    previous = None
    for target in sorted(events):
        # Coalesce binary rounding differences in nominally identical times.
        if previous is not None:
            if math.isclose(previous, target, rel_tol=8 * np.finfo(float).eps):
                events[target].update(events[previous])
            else:
                yield float(previous), events[previous]
        previous = target
    yield float(previous), events[previous]


def runtime_sample(*, time_s, cumulative, interval):
    return dict(time_s=time_s, accepted_steps=cumulative['accepted_steps'],
        steps_interval=interval['accepted_steps'], hydraulic_seconds_interval=interval['hydraulic_seconds'],
        hydraulic_seconds_cumulative=cumulative['hydraulic_seconds'],
        advance_wall_seconds_interval=interval['advance_wall_seconds'],
        dt_min_s=interval['dt_min_s'], dt_max_s=interval['dt_max_s'],
        dt_mean_s=interval['dt_mean_s'], dt_rms_s=interval['dt_rms_s'],
        compilation_seconds=interval['compilation_seconds'], graph_capture_seconds=interval['graph_capture_seconds'])


def execute_run(*, config, output, expected_inputs=None, expected_signature=None):
    """Headless execution path used by the worker."""
    started = time.monotonic()
    status = dict(state='running', time_s=0., end_time_s=config.duration_s,
        elapsed_s=0., output=str(output), error=None)
    output.mkdir(parents=True, exist_ok=True)
    metrics = None
    write_json(path=output/'status.json', value=status)
    try:
        prepared = prepare_run(config=config)
        if expected_inputs is not None and prepared.summary['inputs'] != expected_inputs:
            raise ValueError('Inputs changed after validation; validate again before running')
        if expected_signature is not None and prepared.summary['prepared_signature'] != expected_signature:
            raise ValueError('Resolved inputs changed after review; review again before running')
        model = create_run_model(prepared=prepared)
        animation = None
        if config.record_frames:
            from floodwarp.ui_animation import AnimationRecorder
            animation = AnimationRecorder(root=output/'viewer', terrain=prepared.terrain,
                duration_s=config.duration_s, title=output.name, solver=prepared.summary['solver'],
                interval_s=prepared.summary['animation_interval_s'])
            animation.append(seconds=0., depth=model.solver.get_water_depth(), ledger=diagnostics(model=model))
        resolved = dict(config=resolved_run_config(config=config, summary=prepared.summary),
            resolved=prepared.summary,
            numerical=model.solver.numerical_configuration(), version=__version__,
            source=source_identity(), checkpoint='checkpoint.npz', use_cuda_graph=prepared.summary['cuda_graph'],
            graph_policy='Enabled when conditional CUDA graphs are supported', actual_final_time_s=None)
        metric_options = dict(version=__version__, source=resolved['source'], duration_s=config.duration_s,
            device=prepared.summary['device'], solver_method=model.solver.numerical_configuration()['solver_method'],
            numerical_profile=config.numerical_profile)
        metrics = new_run_metrics(**metric_options)
        interval_metrics = new_run_metrics(**metric_options)
        metrics['precision'] = model.solver.numerical_precision()
        resolved['resolved']['precision'] = metrics['precision']
        metrics['preparation_seconds'] = time.monotonic()-started
        resolved['metrics_file'] = 'metrics.json'
        write_json(path=output/'run_config.json', value=resolved)
        checkpoint_started = time.monotonic()
        save_checkpoint(model=model, path=output/'checkpoint.npz')
        metrics['checkpoint_seconds'] += time.monotonic()-checkpoint_started
        rows = []
        previous = dict(time_s=0., boundary_outflow=0., boundary_inflow=0.)
        with (output/'water_balance.csv').open('w', newline='') as balance, (output/'boundary_flow.csv').open('w', newline='') as flow, (output/'runtime.csv').open('w', newline='') as runtime:
            columns = ['time_s', 'storage_m3', 'residual_m3', 'rain', 'infiltration', 'boundary_inflow', 'boundary_outflow']
            if 'pumps' in prepared.summary:
                columns.append('pump_outflow')
            balance_writer = csv.DictWriter(balance, fieldnames=columns, extrasaction='ignore')
            flow_writer = csv.DictWriter(flow, fieldnames=['time_s', 'interval_s',
                'aggregate_boundary_outflow_m3_s', 'aggregate_boundary_inflow_m3_s'])
            runtime_writer = csv.DictWriter(runtime, fieldnames=['time_s', 'accepted_steps', 'steps_interval',
                'hydraulic_seconds_interval', 'hydraulic_seconds_cumulative', 'advance_wall_seconds_interval',
                'dt_min_s', 'dt_mean_s', 'dt_max_s', 'dt_rms_s', 'compilation_seconds', 'graph_capture_seconds'])
            runtime_writer.writeheader()
            balance_writer.writeheader()
            flow_writer.writeheader()
            for target, products in output_targets(summary=prepared.summary):
                advance_started = time.monotonic()
                stats = advance(model=model, end_time=float(target))
                advance_wall = time.monotonic()-advance_started
                accumulate_advance(metrics=metrics, stats=stats, wall_seconds=advance_wall)
                accumulate_advance(metrics=interval_metrics, stats=stats, wall_seconds=advance_wall)
                if 'checkpoint' in products:
                    checkpoint_started = time.monotonic()
                    save_checkpoint(model=model, path=output/'checkpoint.npz')
                    metrics['checkpoint_seconds'] += time.monotonic()-checkpoint_started
                if products == {'checkpoint'}:
                    continue
                diagnostic_started = time.monotonic()
                row = diagnostics(model=model)
                if 'animation' in products:
                    animation.append(seconds=row['time_s'], depth=model.solver.get_water_depth(), ledger=row)
                if 'diagnostic' not in products:
                    metrics['output_seconds'] += time.monotonic()-diagnostic_started
                    continue
                row['accepted_steps'] = metrics['accepted_steps']
                dt = row['time_s'] - previous['time_s']
                runtime_row = runtime_sample(time_s=row['time_s'], cumulative=metrics, interval=interval_metrics)
                runtime_row['dt_mean_s'] = dt / interval_metrics['accepted_steps']
                interval_metrics = new_run_metrics(**metric_options)
                runtime_writer.writerow(runtime_row)
                runtime.flush()
                balance_writer.writerow(row)
                flow_writer.writerow(dict(time_s=row['time_s'], interval_s=dt,
                    aggregate_boundary_outflow_m3_s=(row['boundary_outflow']-previous['boundary_outflow'])/dt,
                    aggregate_boundary_inflow_m3_s=(row['boundary_inflow']-previous['boundary_inflow'])/dt))
                balance.flush()
                flow.flush()
                rows.append(row)
                previous = row
                metrics['diagnostics_seconds'] += time.monotonic()-diagnostic_started
                finish_run_metrics(metrics=metrics, wall_seconds=time.monotonic()-started, complete=False)
                write_json(path=output/'metrics.json', value=metrics)
                status.update(time_s=row['time_s'], elapsed_s=time.monotonic()-started, metrics=metrics)
                write_json(path=output/'status.json', value=status)
        output_started = time.monotonic()
        write_raster(path=output/'maximum_depth.tif', terrain=prepared.terrain,
            values=model.solver.get_max_water_depth(), quantity='maximum_water_depth')
        write_raster(path=output/'final_depth.tif', terrain=prepared.terrain,
            values=model.solver.get_water_depth(), quantity='final_water_depth')
        write_raster(path=output/'terrain.tif', terrain=prepared.terrain,
            values=prepared.terrain.elevation, quantity='terrain_elevation')
        resolved['terrain_identity'] = dict(
            archive_sha256=file_identity(path=output/'terrain.tif')['sha256'],
            bed_sha256=model.identity['fields']['bed'], active_sha256=model.identity['fields']['active'],
        )
        if animation is not None:
            animation.publish()
        (output/'maximum_depth.png').write_bytes(depth_preview(terrain=prepared.terrain,
            values=model.solver.get_max_water_depth()))
        from floodwarp.ui_maps import save_result_maps
        save_result_maps(output=output, model=model, boundary_qx=prepared.qx, boundary_qy=prepared.qy)
        write_json(path=output/'diagnostics.json', value=rows)
        if prepared.structures:
            records = model.solver.get_structure_diagnostics()
            for kind in ('culvert', 'pump'):
                ids = {item['id'] for item in prepared.summary.get(kind+'s', [])}
                if ids:
                    write_json(path=output/(kind+'_diagnostics.json'), value=[r for r in records if r['id'] in ids])
        resolved['actual_final_time_s'] = model_time(model=model)
        write_json(path=output/'run_config.json', value=resolved)
        metrics['output_seconds'] += time.monotonic()-output_started
        finish_run_metrics(metrics=metrics, wall_seconds=time.monotonic()-started, complete=True)
        if metrics['accepted_steps'] != model.solver.steps:
            raise ArithmeticError('Recorded step total differs from the native solver')
        write_json(path=output/'metrics.json', value=metrics)
        status.update(state='completed', time_s=model_time(model=model), elapsed_s=time.monotonic()-started, metrics=metrics)
        write_json(path=output/'status.json', value=status)
        return resolved
    except Exception as error:
        if metrics is not None:
            finish_run_metrics(metrics=metrics, wall_seconds=time.monotonic()-started, complete=False)
            write_json(path=output/'metrics.json', value=metrics)
            status['metrics'] = metrics
        status.update(state='failed', error=f'{type(error).__name__}: {error}', elapsed_s=time.monotonic()-started)
        write_json(path=output/'status.json', value=status)
        raise


def preview_figure(*, terrain, values, label):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=(5, 3), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    # Bound preview memory; the solver grid and outputs remain unchanged.
    stride = max(1, int(np.ceil(max(terrain.active.shape) / 500)))
    image = axes.imshow(np.where(terrain.active[::stride, ::stride], values[::stride, ::stride], np.nan),
        origin='lower', extent=(0, terrain.active.shape[1]*terrain.dx, 0, terrain.active.shape[0]*terrain.dy))
    axes.set(xlabel='East from grid origin (m)', ylabel='North from grid origin (m)')
    figure.colorbar(mappable=image, ax=axes, label=label)
    buffer = io.BytesIO()
    figure.savefig(fname=buffer, format='png', dpi=100)
    return buffer.getvalue()


def depth_preview(*, terrain, values):
    return preview_figure(terrain=terrain, values=values, label='Maximum water depth (m)')


def terrain_preview(*, prepared):
    return preview_figure(terrain=prepared.terrain, values=prepared.terrain.elevation, label='Active terrain elevation (m)')
