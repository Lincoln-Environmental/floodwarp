"""Persist exact dependency delineations for offline reuse."""

from pathlib import Path
import hashlib
import json
import numpy as np
from floodwarp.nz.manifest import write_document, resolve_asset


def topology_key(*, manifest: dict, aoi, options: dict) -> str:
    sources = [
        {key: record[key] for key in ('role', 'sha256')}
        for record in manifest['assets']
        if record['role'] in ('routing', 'coast', 'terrain', 'routing_prepared')
    ]
    routing_policy = 'explicit_border_sink_exits_10m_v1'
    if manifest.get('source_mode') == 'national' and manifest.get('routing_resolution_m') == 10.0:
        from floodwarp.nz.lidar_routing import LIDAR_ROUTING_POLICY

        routing_policy = LIDAR_ROUTING_POLICY
    payload = dict(
        schema=3,
        routing_policy=routing_policy,
        routing_resolution_m=manifest.get("routing_resolution_m"),
        dependency=manifest['source_revision']['floodfm_data'],
        sources=sources,
        geometry=aoi.geometry.wkb_hex,
        point_metadata=aoi.metadata,
        options=options,
    )
    if options.get('coastal_receiving_system_enabled'):
        from floodwarp.nz.coastal import COASTAL_DOMAIN_POLICY

        payload['coastal_domain_policy'] = COASTAL_DOMAIN_POLICY
    elif manifest.get('source_mode') == 'national':
        from floodwarp.nz.routing_terrain import ACCEPTED_POINT_POLICY

        payload['accepted_point_policy'] = ACCEPTED_POINT_POLICY
    return hashlib.sha256(string=json.dumps(payload, sort_keys=True).encode()).hexdigest()


def domain_document(*, domain) -> dict:
    names = (
        'model_polygon',
        'contributing_area',
        'drainage_network',
        'selected_channel_geometry',
        'land_geometry',
        'corridor_geometry',
    )
    return dict(
        schema_version=1,
        aoi=dict(
            geometry=domain.aoi.geometry.wkt,
            source_description=domain.aoi.source_description,
            source_crs=domain.aoi.source_crs,
            metadata=domain.aoi.metadata,
        ),
        geometries={
            name: None if getattr(domain, name) is None else getattr(domain, name).wkt for name in names
        },
        basins=[
            dict(
                entry_points=[point.wkt for point in basin.entry_points],
                outlet_point=basin.outlet_point.wkt,
                outlet_type=basin.outlet_type,
                contributing_area=basin.contributing_area.wkt,
                area_m2=basin.area_m2,
            )
            for basin in domain.basins
        ],
        upstream_area_km2=domain.upstream_area_km2,
        dem_source=domain.dem_source,
        window_bounds=list(domain.window_bounds),
        resolution_m=domain.resolution_m,
        diagnostics=domain.diagnostics,
        qa_warnings=list(domain.qa_warnings),
    )


def document_domain(*, document: dict):
    from shapely import from_wkt
    from floodfm_terrain.prep.geometry import AoiGeometry
    from floodfm_terrain.prep.catchment import CatchmentDomain, CatchmentBasin

    if document.get('schema_version') != 1:
        raise ValueError('Unsupported cached catchment schema')
    aoi = AoiGeometry(
        geometry=from_wkt(geometry=document['aoi']['geometry']),
        source_description=document['aoi']['source_description'],
        source_crs=document['aoi']['source_crs'],
        metadata=document['aoi']['metadata'],
    )
    basins = tuple(
        CatchmentBasin(
            entry_points=tuple(from_wkt(geometry=value) for value in basin['entry_points']),
            outlet_point=from_wkt(geometry=basin['outlet_point']),
            outlet_type=basin['outlet_type'],
            contributing_area=from_wkt(geometry=basin['contributing_area']),
            area_m2=basin['area_m2'],
        )
        for basin in document['basins']
    )
    geometries = {
        name: None if value is None else from_wkt(geometry=value)
        for name, value in document['geometries'].items()
    }
    return CatchmentDomain(
        aoi=aoi,
        basins=basins,
        **geometries,
        upstream_area_km2=document['upstream_area_km2'],
        dem_source=document['dem_source'],
        window_bounds=tuple(document['window_bounds']),
        resolution_m=document['resolution_m'],
        diagnostics=document['diagnostics'],
        qa_warnings=tuple(document['qa_warnings']),
    )


def normalise_coastline_distances(domain):
    """Represent unavailable optional coastline distances as JSON null."""
    records = list(domain.diagnostics.get('basin_outlets', []))
    records.extend(domain.diagnostics.get(name) for name in ('selected_outlet', 'resolved_outlet'))
    for record in records:
        if record is None:
            continue
        distance = record.get('distance_to_linz_coastline_m')
        if distance is not None and not np.isfinite(distance):
            record['distance_to_linz_coastline_m'] = None
    return domain


def delineate_cached(*, root: Path, manifest: dict, aoi, config, options: dict, cache_root: Path | None):
    from floodfm_terrain.prep import delineate_catchment_domain
    from floodfm_data.model import _json_safe

    key = topology_key(manifest=manifest, aoi=aoi, options=options)
    paths = [
        resolve_asset(root=root, relative=record['path'])
        for record in manifest['assets']
        if record['role'] == 'catchment_cache' and record.get('topology_key') == key
    ]
    if cache_root is not None:
        paths.append(cache_root / f'{key}.json')
    for path in paths:
        if not path.is_file():
            continue
        envelope = json.loads(path.read_text())
        payload = envelope['domain']
        digest = hashlib.sha256(string=json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if envelope.get('key') != key or envelope.get('sha256') != digest:
            raise ValueError('Cached catchment checksum/identity mismatch')
        return normalise_coastline_distances(document_domain(document=payload)), dict(
            hit=True, key=key, source=str(path)
        )
    if manifest.get('source_mode') == 'national' and manifest.get('routing_resolution_m', 8.0) != 8.0:
        from floodwarp.nz.routing_terrain import delineate_lidar

        domain = delineate_lidar(
            aoi=aoi,
            config=config,
            resolution_m=manifest.get('routing_resolution_m', 8.0),
            bay_mouth=options.get('receiving_bay_mouth'),
            initial_bounds=options.get('initial_window_bounds'),
        )
        domain.diagnostics['routing_terrain'] = (
            'Preprocessed 10 m LiDAR mean with 8 m gap fill, Priority-Flood spill elevations and D8 routing across flats'
        )
    else:
        if config.coastal_receiving_system_enabled:
            from floodwarp.nz.coastal import coastal_delineator

            delineate_catchment_domain = coastal_delineator(
                function=delineate_catchment_domain, mouth=options.get('receiving_bay_mouth')
            )
        elif manifest.get('source_mode') == 'national' and aoi.metadata.get('point_easting_m') is not None:
            from floodwarp.nz.routing_terrain import accepted_point_delineator

            delineate_catchment_domain = accepted_point_delineator(delineate_catchment_domain)
        if options.get('initial_window_bounds') is not None:
            from floodwarp.nz.routing_terrain import initial_window_delineator

            delineate_catchment_domain = initial_window_delineator(
                delineate_catchment_domain, options['initial_window_bounds']
            )
        domain = delineate_catchment_domain(aoi=aoi, config=config)
    domain = normalise_coastline_distances(domain)
    if config.coastal_receiving_system_enabled:
        receiving = domain.diagnostics.get('coastal_receiving_system', {})
        if not receiving.get('selected') or receiving.get('shoreline_context_incomplete'):
            reason = receiving.get('reason', 'no complete coastal receiving shoreline')
            raise ValueError(f'Full receiving bay could not be resolved from the LINZ coastline: {reason}')
    if cache_root is not None and not config.retain_window_products:
        payload = _json_safe(value=domain_document(domain=domain))
        digest = hashlib.sha256(string=json.dumps(payload, sort_keys=True).encode()).hexdigest()
        write_document(path=cache_root / f'{key}.json', document=dict(key=key, sha256=digest, domain=payload))
    return domain, dict(hit=False, key=key, source='floodfm_terrain.prep.catchment')
