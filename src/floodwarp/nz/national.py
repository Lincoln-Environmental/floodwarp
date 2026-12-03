"""Read-only discovery of local or mounted national sources."""

from pathlib import Path
import hashlib
import json
import re
import numpy as np

from floodwarp.nz.manifest import write_document


def source_identity(path):
    stat = path.stat()
    return source_metadata_identity(
        path=str(path.resolve()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns
    )


def source_metadata_identity(*, path: str, size_bytes: int, mtime_ns: int) -> dict:
    payload = dict(path=path, bytes=size_bytes, mtime_ns=mtime_ns)
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload['identity_kind'] = 'path_size_mtime_not_full_content_hash'
    return payload


def unique_source(*, root, pattern):
    paths = sorted(path for path in root.rglob(pattern) if path.is_file())
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {pattern} under {root}; found {len(paths)}')
    return paths[0]


def national_source_paths(*, root):
    paths = dict(terrain=root / 'merge_nz_lidar_scaled.nc', routing=root / 'merged_8m_dem_scaled.nc')
    for role, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing national {role}: {path}')
    return dict(
        paths,
        coast=unique_source(root=root / 'nz_coast_boundary', pattern='*.shp'),
        lucas=unique_source(root=root / 'hydrogeology', pattern='lucas-nz-land-use-map-2020-v003.shp'),
        soil=unique_source(
            root=root / 'hydrogeology', pattern='fundamental-soil-layers-new-zealand-soil-classification.shp'
        ),
    )


def national_rainfall_sources(*, root):
    rain_root = root / 'climate_data/hirds_v4'
    catalog = {}
    archives = []
    for path in rain_root.rglob('hirds_rainfalldepth_duration*_ARI*_*.zip'):
        match = re.search(r'duration([0-9.]+)_ARI([0-9.]+)_', path.name)
        if match and path.is_file():
            duration, ari = map(float, match.groups())
            catalog.setdefault(str(ari), set()).add(duration)
            if match[2] == '100.0':
                archives.append((path, duration))
    durations = sorted({duration for _, duration in archives})
    if 6.0 not in durations:
        raise FileNotFoundError(f'Missing HIRDS v4 historical ARI100 six-hour archives under {rain_root}')
    return catalog, sorted(path for path, _ in archives), durations


def national_manifest(root):
    from floodfm_terrain.store import NetCDFStore

    root = Path(root).expanduser().resolve()
    paths = national_source_paths(root=root)
    catalog, archives, durations = national_rainfall_sources(root=root)
    from floodwarp.nz.routing_terrain import prepared_routing_path

    try:
        prepared = prepared_routing_path(root=root)
    except OSError, ValueError:
        # An optional copy may be in progress, stale or unreadable.
        prepared = None
    if prepared is not None:
        paths['routing_prepared'] = prepared
    assets = []
    for role, path in paths.items():
        identity = source_identity(path)
        # Include all shapefile components in the source identity.
        if path.suffix == '.shp':
            components = [source_identity(p) for p in sorted(path.parent.glob(path.stem + '.*'))]
            identity['sha256'] = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
            identity['components'] = components
        assets.append(
            dict(
                identity,
                path=path.relative_to(root).as_posix(),
                role=role,
                source=dict(
                    credit='LINZ'
                    if role in ('terrain', 'routing', 'routing_prepared', 'coast')
                    else 'MfE / Landcare Research',
                    version='local copied source',
                ),
            )
        )
    coverage = {}
    for role, resolution in (('terrain', 1.0), ('routing', 8.0)):
        with NetCDFStore(paths[role], expected_resolution_m=resolution) as store:
            coverage[role] = store.coverage_records()[
                ['dataset_id', 'left', 'bottom', 'right', 'top']
            ].to_dict(orient='records')
    for path in archives:
        assets.append(
            dict(
                source_identity(path),
                path=path.relative_to(root).as_posix(),
                role='hirds_archive',
                source=dict(credit='NIWA HIRDS v4', version='historical ARI100'),
            )
        )
    return dict(
        schema_version=1,
        status='complete',
        source_mode='national',
        assets=assets,
        coverage=coverage,
        national_root=str(root),
        storm_options={ari: sorted(values) for ari, values in catalog.items()},
        storm_durations_h=durations,
        epsg=2193,
        resolution_m=10.0,
        source_resolution_m=1.0,
        aggregation_method='mean',
        vertical_datum='NZVD2016',
        vertical_datum_evidence=datum_settings(root).get(
            'evidence', 'Explicit selection confirmation required; no vertical conversion'
        ),
        roughness=dict(source_type='vector', class_field='LUCID_2020', code_parser='lucas_lucid'),
        soil=dict(
            class_field='nzsc_order',
            mapping_mm_h=soil_mapping(),
            exponential_decay_depth_m=0.04,
            parameter_evidence='Existing FloodFM NZSC order modelling assumptions; fd=0.04 m; not measured or calibrated',
        ),
        design_event=dict(
            version='v4',
            ari_years=100.0,
            duration_h=6.0,
            scenario='historical',
            temporal_durations_h=[d for d in durations if d <= 6.0],
        ),
        source_revision=dict(
            floodfm_data='2232c79019fe71353c3f091ca7fa2aaa3bc1d5ea', hydraulic_engine='FloodWarp FV1'
        ),
    )


def soil_mapping():
    return dict(
        A=(16.0, 4.0),
        B=(16.0, 4.0),
        E=(16.0, 4.0),
        G=(10.0, 1.0),
        L=(16.0, 4.0),
        M=(31.0, 8.0),
        N=(13.0, 4.0),
        O=(16.0, 1.0),
        P=(10.0, 1.0),
        R=(20.0, 4.0),
        S=(16.0, 4.0),
        U=(13.0, 1.0),
        W=(20.0, 4.0),
        X=(13.0, 1.0),
        Z=(20.0, 4.0),
        e=(0.0, 0.0),
        i=(0.0, 0.0),
        l=(0.0, 0.0),
        q=(0.0, 0.0),
        r=(0.0, 0.0),
        t=(0.0, 0.0),
    )


def configure_design_event(
    manifest, duration_h, ari_years=None, *, temporal_pattern=None, temporal_region=None
):
    from floodwarp.nz.hirds_profiles import configure_temporal_pattern

    duration_h = float(manifest['design_event']['duration_h'] if duration_h is None else duration_h)
    ari = float(manifest['design_event']['ari_years'] if ari_years is None else ari_years)
    catalog = manifest.get(
        'storm_options',
        {
            str(float(manifest['design_event']['ari_years'])): manifest.get(
                'storm_durations_h', [manifest['design_event']['duration_h']]
            )
        },
    )
    if not np.isfinite(ari) or str(ari) not in catalog:
        raise ValueError(f'Choose an available HIRDS ARI in years: {sorted(map(float, catalog))}')
    available = catalog[str(ari)]
    if not np.isfinite(duration_h) or duration_h not in available:
        raise ValueError(
            f'Choose a source-backed HIRDS duration in hours: {available}; unsupported lengths are not extrapolated'
        )
    if manifest.get('source_mode') != 'national':
        event = configure_temporal_pattern(
            event=manifest['design_event'], pattern=temporal_pattern, region=temporal_region
        )
        return dict(manifest, design_event=event)
    event = dict(
        manifest['design_event'],
        duration_h=duration_h,
        ari_years=ari,
        temporal_durations_h=[d for d in available if d <= duration_h],
    )
    event = configure_temporal_pattern(event=event, pattern=temporal_pattern, region=temporal_region)
    assets = manifest['assets'] if 'assets' in manifest else []
    if ari != manifest['design_event']['ari_years']:
        root = Path(manifest['national_root'])
        assets = [record for record in assets if record['role'] != 'hirds_archive']
        for path in sorted(
            (root / 'climate_data/hirds_v4').rglob(f'hirds_rainfalldepth_duration*_ARI{ari}_*.zip')
        ):
            assets.append(
                dict(
                    source_identity(path),
                    path=path.relative_to(root).as_posix(),
                    role='hirds_archive',
                    source=dict(credit='NIWA HIRDS v4', version=f'historical ARI{ari:g}'),
                )
            )
    return dict(manifest, design_event=event, assets=assets, storm_durations_h=available)


def datum_settings(root):
    settings = Path(root) / 'local_sources.json'
    if settings.is_file():
        document = json.loads(settings.read_text())
        if document.get('root') == str(Path(root).expanduser().resolve()) and document.get(
            'terrain_identity'
        ) == source_identity(Path(root) / 'merge_nz_lidar_scaled.nc'):
            return document
    return {}


def bootstrap_national(root, cache):
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform

    manifest = national_manifest(root)
    converter = Transformer.from_crs(2193, 4326, always_xy=True)
    features = []
    for record in manifest['coverage']['terrain']:
        shape = box(record['left'], record['bottom'], record['right'], record['top'])
        features.append(
            dict(
                type='Feature',
                properties=dict(kind='LiDAR tile footprint; valid-cell coverage checked on extraction'),
                geometry=mapping(transform(converter.transform, shape)),
            )
        )
    coast = next(r for r in manifest['assets'] if r['role'] == 'coast')
    coast_cache = Path(cache) / ('coast-' + coast['sha256'] + '.json')
    if not coast_cache.exists():
        import geopandas as gpd

        frame = gpd.read_file(Path(root) / coast['path']).to_crs(epsg=2193)
        frame.geometry = frame.geometry.simplify(100.0, preserve_topology=True)
        frame = frame.to_crs(epsg=4326)
        document = json.loads(frame[['geometry']].to_json())
        for feature in document['features']:
            feature['properties'] = {'kind': 'LINZ coastline'}
        write_document(path=coast_cache, document=document)
    features.extend(json.loads(coast_cache.read_text())['features'])
    return dict(
        map=dict(type='FeatureCollection', features=features),
        map_bounds=[[-47.5, 166.0], [-34.0, 179.0]],
        source_mode='national',
        soil_available=True,
        conditioned_terrain_available=False,
        routing_10m_available=any(r['role'] == 'routing_prepared' for r in manifest['assets']),
        storm_durations_h=manifest['storm_durations_h'],
        storm_options=manifest['storm_options'],
        datum_confirmed=datum_settings(root).get('vertical_datum') == 'NZVD2016',
        sources=[
            dict(role=r['role'], path=str(Path(root) / r['path']), identity_kind=r['identity_kind'])
            for r in manifest['assets']
        ],
        credits=[
            dict(
                credit='LINZ local elevation tile footprints; gaps are possible inside tiles',
                version='1 m / 8 m',
            )
        ],
        event=manifest['design_event'],
        qualification='Local national sources; each selection is checked independently',
    )


def stream_candidates(root, point, radius_m, threshold_m2, cache, resolution_m=8.0):
    """Screen nearby D8 channels by distance; expose alternatives rather than force a snap."""
    from floodfm_terrain.prep.hydrology import build_d8_graph
    from pyproj import Transformer
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    radius_m = float(radius_m)
    threshold_m2 = float(threshold_m2)
    if not 8 <= radius_m <= 2000 or not 1000 <= threshold_m2 <= 1e8:
        raise ValueError('Snap radius must be 8–2000 m; area threshold 1,000–100,000,000 m²')
    converter = Transformer.from_crs(4326, 2193, always_xy=True)
    x, y = converter.transform(*point)
    from floodwarp.nz.routing_terrain import RoutingTerrainStore

    resolution_m = float(resolution_m)
    if resolution_m not in (8.0, 10.0):
        raise ValueError("Select the 8 m DEM or preprocessed 10 m LiDAR DEM")
    routing_policy = 'explicit_existing_border_sink_exits_v1'
    if resolution_m == 10.0:
        from floodwarp.nz.lidar_routing import LIDAR_ROUTING_POLICY

        routing_policy = LIDAR_ROUTING_POLICY
    from floodwarp.nz.routing_terrain import screen_routing_window
    from floodwarp.nz.progress import preparation_progress

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with RoutingTerrainStore(Path(root) / 'merged_8m_dem_scaled.nc', resolution_m=resolution_m) as store:
        source = source_identity(store.path)
        for margin in (max(3000.0, radius_m * 2), 5000.0, 7000.0):
            bounds = tuple(
                float(v)
                for v in (
                    np.floor((x - margin) / resolution_m) * resolution_m,
                    np.floor((y - margin) / resolution_m) * resolution_m,
                    np.ceil((x + margin) / resolution_m) * resolution_m,
                    np.ceil((y + margin) / resolution_m) * resolution_m,
                )
            )
            identity = dict(
                source=source,
                resolution_m=resolution_m,
                bounds=bounds,
                fill_depth_m=20.0,
                dependency='2232c79',
                schema=3,
                routing=routing_policy,
            )
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            path = cache / (key + '.npz')
            preparation_progress(
                'stream_screening',
                f'Resolving local D8 channels on {resolution_m:g} m terrain with {margin / 1000:g} km upstream context',
            )
            if path.is_file():
                with np.load(path) as arrays:
                    accumulation = arrays['area']
                    direction = arrays['direction']
                    valid = arrays['valid']
                    terrain = arrays['terrain']
                    screening = json.loads(str(arrays['screening']))
            else:
                terrain = store.read_window(bounds).elevation
                if not np.isfinite(terrain).any():
                    raise ValueError('No LiDAR or fallback DEM coverage at this location')
                direction, accumulation, valid, screening = screen_routing_window(
                    terrain=terrain, resolution_m=resolution_m
                )
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(
                    temporary,
                    area=accumulation,
                    direction=direction,
                    valid=valid,
                    terrain=terrain,
                    screening=json.dumps(screening),
                )
                temporary.replace(path)
            row, col = np.indices(valid.shape)
            local_distance = np.hypot(
                bounds[0] + (col + 0.5) * resolution_m - x, bounds[3] - (row + 0.5) * resolution_m - y
            )
            local_area = accumulation[(local_distance <= radius_m) & valid]
            nearby_max = float(local_area.max()) if local_area.size else 0.0
            if nearby_max >= threshold_m2:
                break
    screening.update(
        context_radius_m=margin,
        nearby_maximum_contributing_area_m2=nearby_max,
        window_maximum_contributing_area_m2=float(np.nanmax(accumulation)),
        threshold_m2=threshold_m2,
    )
    rows, cols = np.indices(valid.shape)
    xs = bounds[0] + (cols + 0.5) * resolution_m
    ys = bounds[3] - (rows + 0.5) * resolution_m
    distance = np.hypot(xs - x, ys - y)
    channel = valid & (accumulation >= threshold_m2)
    nearby = channel & (distance <= radius_m)
    downstream, _ = build_d8_graph(direction, valid)
    selected = np.flatnonzero(nearby.ravel())
    components = np.zeros(valid.size, dtype=np.int32)
    count = 0
    if selected.size:
        # Split alternatives at actual D8 junctions. Spatially touching streams
        # are not automatically one candidate; their directed connectivity matters.
        incoming = np.zeros(valid.size, dtype=np.int32)
        stream_indices = np.flatnonzero(channel.ravel())
        targets = downstream[stream_indices]
        targets = targets[targets >= 0]
        np.add.at(incoming, targets, 1)
        local_index = np.full(valid.size, -1, dtype=np.int64)
        local_index[selected] = np.arange(selected.size)
        targets = downstream[selected]
        safe = np.maximum(targets, 0)
        connected = (
            (targets >= 0) & (local_index[safe] >= 0) & (incoming[safe] < 2) & (incoming[selected] < 2)
        )
        sources = np.flatnonzero(connected)
        graph = csr_matrix(
            (np.ones(sources.size), (sources, local_index[targets[connected]])),
            shape=(selected.size, selected.size),
        )
        count, labels = connected_components(graph, directed=False)
        components[selected] = labels + 1
    components = components.reshape(valid.shape)
    r = int((bounds[3] - y) / resolution_m)
    c = int((x - bounds[0]) / resolution_m)
    index = r * valid.shape[1] + c
    local_path = set()
    for _ in range(valid.size):
        if index < 0 or index in local_path:
            break
        local_path.add(index)
        index = int(downstream[index])
    inverse = Transformer.from_crs(2193, 4326, always_xy=True)
    candidates = []
    for component in range(1, count + 1):
        indices = np.flatnonzero(components.ravel() == component)
        # Prefer the nearest point on each continuous stream segment, never the largest river.
        best = int(indices[np.argmin(distance.ravel()[indices])])
        rr, cc = divmod(best, valid.shape[1])
        east, north = float(xs[rr, cc]), float(ys[rr, cc])
        patch = terrain[max(0, rr - 1) : rr + 2, max(0, cc - 1) : cc + 2]
        relief = float(np.nanmax(patch) - np.nanmin(patch))
        lon, lat = inverse.transform(east, north)
        candidates.append(
            dict(
                point=[lon, lat],
                nztm=[east, north],
                distance_m=float(distance[rr, cc]),
                terrain_relief_3x3_m=relief,
                flat_surface=relief < 0.001,
                contributing_area_m2=float(accumulation[rr, cc]),
                same_drainage_context=bool(any(int(i) in local_path for i in indices)),
                area_qualification='Provisional local screening area; complete area checked during delineation',
            )
        )
    candidates.sort(key=candidate_distance)
    features = []
    rr, cc = np.nonzero(channel & (distance <= radius_m * 2))
    for row, col in zip(rr[::2], cc[::2], strict=True):
        i = int(row * valid.shape[1] + col)
        j = int(downstream[i])
        if j < 0:
            continue
        jr, jc = divmod(j, valid.shape[1])
        features.append(
            dict(
                type='Feature',
                properties={},
                geometry=dict(
                    type='LineString',
                    coordinates=[
                        inverse.transform(xs[row, col], ys[row, col]),
                        inverse.transform(xs[jr, jc], ys[jr, jc]),
                    ],
                ),
            )
        )
    if candidates:
        message = 'Choose a candidate explicitly. Areas are provisional until full delineation.'
        if any(c['flat_surface'] for c in candidates):
            message += ' Flat-surface candidates may lie on open water; inspect the hillshade and choose the tributary above the lake flat.'
    else:
        message = f'No stream meets the {threshold_m2 / 1e6:g} km² threshold within {radius_m:g} m after expanding to {margin / 1000:g} km context. Largest nearby contributing area is {nearby_max / 1e6:.4f} km².'
        message += ' Smaller tributaries can be hidden by this threshold; flat or closed depressions can also stop D8 routing. No lake outlet is inferred.'
    suggested = None
    if not candidates and nearby_max >= 2000.0:
        suggested = max(0.001, round(nearby_max / 1e6 * 0.5, 3))
    return dict(
        original_point=point,
        original_nztm=[x, y],
        candidates=candidates[:12],
        network=dict(type='FeatureCollection', features=features),
        radius_m=radius_m,
        screening=screening,
        suggested_threshold_km2=suggested,
        message=message,
    )


def candidate_distance(candidate):
    return candidate['distance_m']
