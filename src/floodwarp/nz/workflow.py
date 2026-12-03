"""Turn a geographic selection into the inputs used by the shared run review."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform

from floodwarp.nz.dependency import verify_dependency
from floodwarp.nz.export_identity import export_manifest
from floodwarp.nz.adapter import write_ui_inputs
from floodwarp.nz.boundaries import coastal_boundary_request, load_boundary_policy
from floodwarp.nz.domain import delineate_domain
from floodwarp.nz.lake import lake_boundary_request, lake_tributary_domain, project_lake_boundary
from floodwarp.nz.manifest import load_manifest, role_path, write_document
from floodwarp.nz.national import bootstrap_national, configure_design_event, datum_settings
from floodwarp.nz.preparation import prepare_model
from floodwarp.nz.progress import preparation_progress
from floodwarp.ui_runner import resolve_device


HYDRAULIC_RESOLUTIONS_M = (5.0, 10.0)
NATIONAL_DEM_FILENAMES = (
    'merge_nz_lidar_scaled.nc',
    'merged_8m_dem_scaled.nc',
    'merged_10m_lidar_gapfilled.nc',
)
EXECUTION_FIELDS = (
    'solver_method',
    'recession_s',
    'interval_s',
    'checkpoint_interval_s',
    'routing_resolution_m',
    'model_resolution_m',
    'record_frames',
    'animation_interval_s',
)


def dataset_root(*, source):
    path = Path(source).expanduser().resolve()
    if path.is_file() and path.name in NATIONAL_DEM_FILENAMES:
        path = path.parent
    if not source.strip() or not path.is_dir():
        raise ValueError(
            'Choose a local NZ dataset directory or the national DEM. For an individual GeoTIFF or NetCDF, use the model area map.'
        )
    return path


def supported_resolutions(*, manifest):
    if manifest.get('source_mode') == 'national':
        return list(HYDRAULIC_RESOLUTIONS_M)
    return [value for value in HYDRAULIC_RESOLUTIONS_M if value == manifest['resolution_m']]


def bootstrap_dataset(*, source, cache):
    root = dataset_root(source=source)
    if not (root / 'manifest.json').is_file():
        result = bootstrap_national(root=root, cache=cache)
        return dict(result, dataset_root=str(root), hydraulic_resolutions_m=list(HYDRAULIC_RESOLUTIONS_M))
    manifest = load_manifest(root=root)
    offline_map = role_path(root=root, manifest=manifest, role='offline_map')
    converter = Transformer.from_crs(crs_from=manifest['epsg'], crs_to=4326, always_xy=True)
    west, south, east, north = manifest['terrain_bounds']
    left, bottom = converter.transform(xx=west, yy=south)
    right, top = converter.transform(xx=east, yy=north)
    return dict(
        dataset_root=str(root),
        hydraulic_resolutions_m=supported_resolutions(manifest=manifest),
        map=json.loads(offline_map.read_text()),
        map_bounds=[[bottom, left], [top, right]],
        terrain_bounds=manifest['terrain_bounds'],
        epsg=manifest['epsg'],
        storm_durations_h=manifest.get('storm_durations_h', [manifest['design_event']['duration_h']]),
        storm_options=manifest.get('storm_options'),
        event=manifest['design_event'],
        soil_available='soil' in manifest,
        conditioned_terrain_available='conditioned_terrain' in manifest,
        credits=[record['source'] for record in manifest['assets'] if record['role'] == 'offline_map'],
        qualification='Uncalibrated design storm. FREE coastal drainage excludes tidal and backwater effects.',
    )


def selection_options(*, request, national):
    scope = request.get('scope', 'hydraulic_aoi')
    if scope not in ('hydraulic_aoi', 'primary_watershed', 'full_receiving_bay'):
        raise ValueError('Choose a supported hydraulic scope')
    options = dict(
        initial_context_m=5000.0,
        expansion_step_m=4000.0,
        max_window_expansions=12,
        max_window_cells=50000000,
        retain_window_products=False,
        max_contributing_area_km2=None,
        coastal_receiving_system_enabled=scope == 'full_receiving_bay',
        hydraulic_aoi_radius_m=100.0 if scope == 'hydraulic_aoi' else 0.0,
        hydraulic_downstream_context_m=1500.0,
        routing_resolution_m=float(request.get('routing_resolution_m', 10.0 if national else 8.0)),
    )
    if scope == 'full_receiving_bay' and request.get('bay_mouth_line') is not None:
        mouth = project_lake_boundary(draft=request['bay_mouth_line'], epsg=2193)
        options['receiving_bay_mouth'] = [list(point) for point in mouth.coords]
    if national:
        options.update(
            pour_point_trace_m=0.001,
            pour_point_snap_m=0.001,
            stream_threshold_m2=float(request.get('stream_threshold_m2', 5000000.0)),
        )
    return options


def selection_geometry(*, request, epsg):
    converter = Transformer.from_crs(crs_from=4326, crs_to=epsg, always_xy=True)
    if request.get('point') is not None:
        lon, lat = request['point']
        point = converter.transform(xx=lon, yy=lat)
        return tuple(float(np.round(value, decimals=3)) for value in point), None
    geometry = shape(context=request['polygon'])
    if geometry.geom_type != 'Polygon' or not geometry.is_valid or geometry.is_empty:
        raise ValueError('Draw a valid AOI polygon')
    return None, transform(func=converter.transform, geom=geometry).wkt


def prepare_domain(*, request, preview):
    root = dataset_root(source=request['root'])
    manifest = load_manifest(root=root, verify_checksums=not preview)
    resolution = request['model_resolution_m']
    if resolution not in supported_resolutions(manifest=manifest):
        raise ValueError('The selected hydraulic grid requires terrain coverage at that resolution')
    manifest = configure_design_event(
        manifest=dict(manifest, resolution_m=resolution),
        duration_h=request.get('storm_duration_h'),
        ari_years=request.get('ari_years'),
        temporal_pattern=request.get('temporal_pattern'),
        temporal_region=request.get('temporal_region'),
    )
    national = manifest.get('source_mode') == 'national'
    if national and not preview and not request.get('confirm_datum'):
        if datum_settings(root=root).get('vertical_datum') != manifest['vertical_datum']:
            raise ValueError('Confirm the national source elevations use NZVD2016 for this selection')
    point, polygon = selection_geometry(request=request, epsg=manifest['epsg'])
    options = selection_options(request=request, national=national)
    duration = manifest['design_event']['duration_h'] * 3600.0 + request['recession_s']
    if request.get('assessment') == 'lake_tributary':
        boundary = lake_boundary_request(request=request) if not preview else None
        domain, grid, estimate = lake_tributary_domain(
            root=root,
            manifest=manifest,
            point=point,
            request=request,
            output_parent=Path(request['output_parent']),
            event_duration_s=duration,
            device=request.get('device', 'auto'),
            allocation=request['allocation'],
            solver_method=request['solver_method'],
            preview=preview,
            use_corrected_cache_only=bool(request.get('use_conditioned_terrain', False)),
        )
        return root, manifest, boundary, domain, grid, estimate
    boundary = load_boundary_policy(
        root=root, manifest=manifest, requested=coastal_boundary_request(request=request)
    )
    preparation_progress('delineation', 'Resolving the full contributing catchment and downstream boundary')
    domain, grid, estimate = delineate_domain(
        root=root,
        manifest=manifest,
        point=point,
        polygon_wkt=polygon,
        options=options,
        cache_root=Path(request['output_parent']) / 'topology_cache',
        boundary_policy=boundary,
        event_duration_s=duration,
        device=request.get('device', 'auto'),
        allocation=request['allocation'],
        solver_method=request['solver_method'],
        use_corrected_cache_only=bool(request.get('use_conditioned_terrain', False)),
        preview=preview,
    )
    return root, manifest, boundary, domain, grid, estimate


def domain_geometries(*, domain, epsg):
    inverse = Transformer.from_crs(crs_from=epsg, crs_to=4326, always_xy=True)
    from shapely import from_wkt

    cut = domain.diagnostics.get('drawn_lake_boundary_nztm')
    return dict(
        outlet_line_geojson=mapping(ob=transform(func=inverse.transform, geom=from_wkt(cut)))
        if cut
        else None,
        domain_geojson=mapping(ob=transform(func=inverse.transform, geom=domain.model_polygon)),
        contributing_geojson=mapping(ob=transform(func=inverse.transform, geom=domain.contributing_area)),
        network=None
        if domain.drainage_network is None
        else mapping(ob=transform(func=inverse.transform, geom=domain.drainage_network)),
    )


def delineate_selection(*, request):
    _, manifest, boundary, domain, _, estimate = prepare_domain(request=request, preview=True)
    inland = any(kind not in ('coast', 'coastline', 'sink') for kind in domain.outlet_types)
    tributary = request.get('assessment') == 'lake_tributary'
    return dict(
        domain_geometries(domain=domain, epsg=manifest['epsg']),
        preflight=estimate,
        contributing_area_m2=domain.contributing_area.area,
        boundary_types=(
            [
                'drawn_downstream_boundary'
                if request.get('lake_boundary_line')
                else 'selected_tributary_outlet'
            ]
            if tributary
            else list(domain.outlet_types)
        ),
        requires_inland_boundary=inland
        and not tributary
        and (boundary or {}).get('mode') != 'reviewed_faces',
        coastal_receiving_system=domain.diagnostics.get('coastal_receiving_system'),
        qa_warnings=list(domain.qa_warnings),
    )


def prepare_selection(*, request):
    verify_dependency()
    from floodfm_data import hash_payload

    culvert_source = request.get('culvert_source', '') if request.get('culverts_enabled') else None
    if culvert_source is not None:
        if request['solver_method'] != 'fv1':
            raise ValueError('Choose corrected FV1 to run supplied circular culverts')
        if not culvert_source or not Path(culvert_source).expanduser().is_file():
            raise ValueError('Choose the surveyed GeoJSON or GeoPackage culvert line layer')
    channel_n = (
        float(request.get('channel_manning_n', 0.035)) if request.get('channel_roughness_enabled') else None
    )
    started = time.monotonic()
    root, manifest, policy, domain, grid, estimate = prepare_domain(request=request, preview=False)
    national = manifest.get('source_mode') == 'national'
    soil_mode = request.get('soil_mode', 'covered_mean' if national else 'none')
    roughness_policy = request.get('roughness_policy', 'fill' if national else 'error')
    uncovered_manning = (
        float(request.get('roughness_uncovered_n', 0.03)) if roughness_policy == 'fill' else None
    )
    parent = Path(request['output_parent'])
    output = Path(tempfile.mkdtemp(prefix='nz-prepared-', dir=parent))
    write_document(path=output / 'request.json', document=request)
    device = resolve_device(requested=request.get('device', 'auto'))
    model, adapted, boundary = prepare_model(
        root=root,
        manifest=manifest,
        domain=domain,
        grid=grid,
        output=output / 'model',
        rainfall_dt_s=300.0,
        soil_enabled=soil_mode != 'none',
        use_conditioned_terrain=bool(request.get('use_conditioned_terrain', False)),
        boundary_policy=policy,
        soil_uncovered_policy='covered_mean' if soil_mode == 'covered_mean' else 'error',
        device=device,
        roughness_uncovered_n=uncovered_manning,
        channel_manning_n=channel_n,
        culvert_source=culvert_source,
    )
    duration = model.rainfall.duration_s + request['recession_s']
    config = write_ui_inputs(
        adapted=adapted,
        output=output / 'inputs',
        duration_s=duration,
        device=device,
        source_package=output / 'model',
        boundary=boundary,
    )
    settings = {name: request[name] for name in EXECUTION_FIELDS if name in request}
    config = replace(
        config,
        output_parent=str(parent),
        **{
            name: settings[name]
            for name in (
                'solver_method',
                'interval_s',
                'checkpoint_interval_s',
                'record_frames',
                'animation_interval_s',
            )
            if name in settings
        },
    )
    from shapely import from_wkt

    inverse = Transformer.from_crs(crs_from=manifest['epsg'], crs_to=4326, always_xy=True)
    culvert_features = [
        dict(
            type='Feature',
            geometry=mapping(ob=transform(func=inverse.transform, geom=from_wkt(record['source_geometry']))),
            properties=dict(id=record['id'], diameter_m=record['diameter_m']),
        )
        for record in model.structures
    ]
    event = manifest['design_event']
    plan = dict(
        domain_geometries(domain=domain, epsg=manifest['epsg']),
        culvert_geojson=dict(type='FeatureCollection', features=culvert_features)
        if culvert_features
        else None,
        config=asdict(config),
        execution_settings=settings,
        preflight=estimate,
        preparation_seconds=time.monotonic() - started,
        model_hash=model.model_hash(),
        input_fingerprint=hash_payload(
            payload=dict(
                components=model.content_hashes(),
                stage_series=boundary.get('stage_series'),
                execution_settings=settings,
            )
        ),
        source_manifest=manifest,
        event=event,
        coverage=dict(
            terrain_missing_active_cells=0,
            rainfall_missing_active_cells=0,
            roughness_unknown_active_cells=model.roughness_provenance.class_histogram.get('-1', 0),
            explicit_uncovered_manning_n=uncovered_manning,
        ),
        soil=model.qa_results['infiltration'],
        channel_roughness=model.qa_results['channel_roughness'],
        culverts=model.qa_results['culverts'],
        conditioning=model.qa_results['conditioning'],
        coastal_boundary=boundary.get('coastal_configuration', dict(kind='free')),
        lake_boundary=boundary.get('lake_configuration'),
        boundary_assumption=boundary['assumption'],
        qa_warnings=list(model.qa_warnings),
        prepared_directory=str(output),
        qualification=f"Uncalibrated {event['duration_h']:g}-hour design storm",
        selection=dict(
            original_point=request.get('original_point', request.get('point')),
            accepted_point=request.get('point'),
            polygon=request.get('polygon'),
            snap_radius_m=request.get('snap_radius_m'),
            stream_threshold_m2=request.get('stream_threshold_m2'),
            scope=request.get('scope', 'hydraulic_aoi'),
            assessment=request.get('assessment', 'stream'),
            bay_mouth_line=request.get('bay_mouth_line'),
            lake_boundary_line=request.get('lake_boundary_line'),
        ),
        dataset_manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
    )
    plan['preparation_schema'] = 2
    plan['export_manifest'] = export_manifest(config=plan['config'], model_hash=plan['model_hash'])
    write_document(path=output / 'plan.json', document=plan)
    return plan
