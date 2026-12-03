"""Compose existing FloodFM preparation APIs around portable 10 m terrain tiles."""

from pathlib import Path
import numpy as np
from floodwarp.nz.catalogue import extract_window
from floodwarp.nz.manifest import role_path, write_document
from floodwarp.nz.adapter import adapt_model


def prepare_model(
    *,
    root: Path,
    manifest: dict,
    domain,
    grid,
    output: Path,
    rainfall_dt_s: float,
    soil_enabled: bool = False,
    use_conditioned_terrain: bool = False,
    boundary_policy: dict | None = None,
    soil_uncovered_policy: str | None = None,
    device: str = 'cpu',
    roughness_uncovered_n: float | None = None,
    channel_manning_n: float | None = None,
    culvert_source: str | None = None,
):
    from floodfm_data import (
        PreparedFloodModel,
        TerrainProvenance,
        RoughnessProvenance,
        save_prepared_model,
        lucas_manning_mapping,
        lucas_provenance_details,
    )
    from floodfm_terrain.prep.roughness import RoughnessConfig, prepare_roughness
    from floodfm_terrain.prep.hirds_rainfall import HirdsRainfallConfig
    from floodwarp.nz.rainfall import prepare_design_rainfall
    from floodwarp.nz.hirds_profiles import configure_temporal_pattern

    national = manifest.get('source_mode') == 'national'
    output.mkdir(parents=True, exist_ok=True)
    from floodwarp.nz.optional_data import prepare_soil, select_terrain

    roughness_source = role_path(root=root, manifest=manifest, role='lucas')
    soil_source = None
    if national:
        from floodwarp.nz.optional_data import copy_regional_vector
        from floodwarp.nz.progress import preparation_progress

        preparation_progress(
            'source_coverage', 'Checking LUCAS, FSL and HIRDS coverage on the complete hydraulic grid'
        )
        roughness_source = output / 'lucas.gpkg'
        copy_regional_vector(
            source=role_path(root=root, manifest=manifest, role='lucas'),
            target=roughness_source,
            bounds=grid.bounds,
        )
        if soil_enabled:
            soil_source = output / 'soil.gpkg'
            copy_regional_vector(
                source=role_path(root=root, manifest=manifest, role='soil'),
                target=soil_source,
                bounds=grid.bounds,
            )
    soil_fields, decay_depth, soil_summary = prepare_soil(
        root=root,
        manifest=manifest,
        grid=grid,
        enabled=soil_enabled,
        uncovered_policy=soil_uncovered_policy,
        source_path=soil_source,
    )
    mapping = lucas_manning_mapping()
    unknown_handling = 'error' if roughness_uncovered_n is None else 'fill'
    roughness = prepare_roughness(
        model_grid=grid,
        config=RoughnessConfig(
            source=roughness_source,
            mapping=mapping,
            unknown_handling=unknown_handling,
            unknown_fill_n=roughness_uncovered_n,
            **manifest.get('roughness', {}),
        ),
    )
    if roughness_uncovered_n is not None:
        known = {str(code) for code in mapping}
        unknown = set(roughness.class_histogram) - known - {'-1'}
        if unknown:
            raise ValueError(
                f'Unmapped LUCAS classes require an explicit class mapping: {sorted(unknown)}; the uncovered-cell option cannot replace them'
            )
    event = configure_temporal_pattern(event=manifest['design_event'])
    if national:
        rain_directory = output / 'hirds_v4'
        rain_directory.mkdir(exist_ok=True)
        for record in manifest['assets']:
            if record['role'] == 'hirds_archive':
                source = root / record['path']
                target = rain_directory / source.parent.name / source.name
                target.parent.mkdir(exist_ok=True)
                target.symlink_to(source)
    else:
        rain_directory = role_path(root=root, manifest=manifest, role='hirds').parent
    durations = tuple(event['temporal_durations_h'])
    if event['temporal_pattern'] == 'nested_duration' and len(durations) < 3 and not national:
        raise ValueError('Design rainfall needs shorter-duration depths; uniform fallback is disabled')
    rain_config = HirdsRainfallConfig(
        source_directory=rain_directory,
        cache_directory=output / 'cache',
        ari_years=event['ari_years'],
        duration_h=event['duration_h'],
        climate_scenario=event['scenario'],
        hirds_version=event['version'],
        temporal_durations_h=durations,
        missing_data_policy='error',
        member_pattern=event.get('member_pattern'),
    )
    rain = prepare_design_rainfall(
        grid=grid,
        config=rain_config,
        dt_s=rainfall_dt_s,
        domain=domain,
        output=output,
        temporal_pattern=event['temporal_pattern'],
        temporal_region=event['temporal_region'],
        coastal_extension=national,
    )
    if national:
        from floodwarp.nz.native_terrain import prepare_native_terrain

        bed, conditioning = prepare_native_terrain(
            root=root,
            manifest=manifest,
            grid=grid,
            output=output,
            device=device,
            cache_only=use_conditioned_terrain,
        )
    else:
        bed = extract_window(root=root, manifest=manifest, bounds=grid.bounds, active=grid.mask)
        bed, conditioning = select_terrain(
            root=root, manifest=manifest, grid=grid, raw=bed, use_conditioned=use_conditioned_terrain
        )
    terrain_warnings = []
    rain_qa = output / 'rainfall_qa/coastal_gap_extension.tif'
    if rain_qa.is_file():
        import rasterio

        with rasterio.open(rain_qa) as source:
            rain_fill_count = int(np.count_nonzero(source.read(1)))
        terrain_warnings.append(
            f'HIRDS coastal raster gaps extended from nearby valid rainfall for {rain_fill_count:,} active cells; bounded to half a source-pixel diagonal. Inspect the coastal rainfall coverage QA.'
        )
    if event['temporal_pattern'] == 'nested_duration' and len(durations) == 1:
        terrain_warnings.append(
            'Shortest HIRDS duration uses uniform intensity; no shorter depth-duration sources are available'
        )
    if (
        event['temporal_pattern'] == 'hirds_v4'
        and event['duration_h'] > 24.0
        and event['temporal_region'] == 'new_zealand'
    ):
        terrain_warnings.append(
            'New Zealand-wide temporal profile selected for a multi-day storm; HIRDS v4 recommends a regional profile for multi-day durations'
        )
    for name in ('channel_recovery', 'channel_recovery_native'):
        terrain_warnings.extend(conditioning.get('diagnostics', {}).get(name, {}).get('qa_warnings', []))
    from floodwarp.nz.options import apply_channel_roughness, import_culverts

    confirmed = None
    if channel_manning_n is not None:
        import rasterio

        path = output / 'terrain_qa/confirmed_channels.tif'
        if not path.is_file():
            raise ValueError('Channel roughness needs the verified hydraulic confirmed-channel raster')
        with rasterio.open(path) as source:
            confirmed = (source.read(1) == 1) & grid.mask
    manning, channel_summary = apply_channel_roughness(
        values=roughness.manning_n,
        active=grid.mask,
        confirmed=confirmed,
        channel_n=channel_manning_n,
    )
    structures, culvert_summary = (), dict(enabled=False, count=0)
    if culvert_source is not None:
        structures, culvert_summary = import_culverts(
            path=culvert_source,
            grid=grid,
            bed=bed,
            vertical_datum=manifest['vertical_datum'],
        )
    model = PreparedFloodModel(
        grid=grid.grid_metadata(),
        bed_elevation=bed,
        manning_n=manning,
        structures=structures,
        active_mask=grid.mask,
        rainfall=rain.forcing,
        rainfall_event_depth_m=rain.event_depth_m,
        rainfall_active_mask=rain.rainfall_active_mask,
        landcover_source_code=roughness.class_codes,
        terrain_provenance=TerrainProvenance(
            backend='national_netcdf_native_recovery' if national else 'portable_tiled_10m',
            store_description=str(root),
            source_ids=tuple(
                record['sha256'] for record in manifest['assets'] if record['role'] == 'terrain'
            ),
            aggregation_method=manifest['aggregation_method'],
            native_resolution_m=manifest['source_resolution_m'],
            fallback_used=False,
            fill_stats=dict(missing_active_cells=0),
            details=dict(
                vertical_datum=manifest['vertical_datum'],
                vertical_datum_evidence=manifest['vertical_datum_evidence'],
                conditioning=conditioning,
            ),
        ),
        roughness_provenance=RoughnessProvenance(
            source='local national LUCAS 2020' if national else 'portable LUCAS 2020',
            source_type=manifest.get('roughness', {}).get('source_type', 'raster'),
            class_field='LUCID_2020',
            mapping=mapping,
            unknown_handling=unknown_handling,
            class_histogram=roughness.class_histogram,
            details=dict(
                lucas_provenance_details(epoch=2020), explicit_uncovered_manning_n=roughness_uncovered_n
            ),
        ),
        rainfall_provenance=rain.provenance,
        aoi_wkt=domain.aoi.geometry.wkt,
        aoi_metadata=domain.aoi.metadata,
        domain_wkt=domain.model_polygon.wkt,
        domain_metadata=domain.diagnostics,
        qa_warnings=tuple(domain.qa_warnings) + tuple(terrain_warnings) + tuple(roughness.warnings),
        qa_results=dict(
            hydraulic_diagnostic_enabled=national,
            infiltration=soil_summary,
            conditioning=conditioning,
            channel_roughness=channel_summary,
            culverts=culvert_summary,
        ),
        **soil_fields,
    )
    # Build the face representation from the actual hydraulic mask and verified
    # natural outlets. FREE explicitly assumes no tide/backwater at the outlet.
    from floodwarp.inputs import terrain_from_array

    terrain = terrain_from_array(
        elevation=model.bed_elevation,
        active=model.active_mask,
        dx=grid.dx,
        dy=grid.dy,
        row_order='north_to_south',
        vertical_datum=manifest['vertical_datum'],
    )
    terrain.metadata['transform'] = list(grid.transform)
    outlets = [
        (basin.outlet_point.x, basin.outlet_point.y) for basin in domain.basins if basin.outlet_type != 'sink'
    ]
    if boundary_policy is None:
        from floodwarp.nz.boundaries import coastal_boundaries

        qx, qy = coastal_boundaries(
            terrain=terrain, land_geometry=domain.land_geometry, window_bounds=domain.window_bounds
        )
    else:
        from floodwarp.inputs import boundary_faces

        qx, qy = boundary_faces(terrain=terrain)
    faces = []
    for axis, codes in (('qx', qx), ('qy', qy)):
        rows, cols = np.where(codes == 2)
        faces.extend(
            dict(axis=axis, row=int(row), col=int(col), type='free')
            for row, col in zip(rows, cols, strict=True)
        )
    boundary = dict(
        row_order='south_to_north',
        faces=faces,
        outlets=outlets,
        assumption='FREE drainage along resolved LINZ coastal land/sea interfaces; excludes tidal and receiving-water backwater. Catchment divides closed.',
        source='LINZ coastline land/sea interfaces on the resolved hydraulic grid',
    )
    model = PreparedFloodModel(**{**vars(model), "boundaries": tuple(faces)})
    if boundary_policy is not None:
        from floodwarp.nz.boundaries import reviewed_boundaries, coastal_stage_policy

        if boundary_policy.get('mode') == 'coastal_stage':
            if boundary_policy['kind'] == 'time_series':
                import shutil
                from floodwarp.nz.manifest import checksum

                source = boundary_policy['source']
                target = output / 'coastal_stage_source.csv'
                shutil.copyfile(source['path'], target)
                if checksum(path=target) != source['sha256']:
                    raise ValueError(
                        'Coastal CSV changed during preparation; prepare again with the current file'
                    )
            boundary_policy = coastal_stage_policy(
                terrain=terrain, grid=grid, domain=domain, policy=boundary_policy
            )
        elif boundary_policy.get('mode') == 'lake_outlet':
            from floodwarp.nz.lake import lake_outlet_policy

            boundary_policy = lake_outlet_policy(
                terrain=terrain, grid=grid, domain=domain, policy=boundary_policy
            )
        boundary = reviewed_boundaries(terrain=terrain, grid=grid, policy=boundary_policy, domain=domain)
        faces = boundary['faces']
        model = PreparedFloodModel(**{**vars(model), 'boundaries': tuple(faces)})
    from floodwarp.nz.boundaries import verify_outlet_connectivity

    boundary['connectivity'] = verify_outlet_connectivity(active=terrain.active, boundary=boundary)
    boundary['source_records'] = faces
    save_prepared_model(model=model, output_dir=output)
    write_document(path=output / 'boundary.json', document=boundary)
    adapted = adapt_model(
        prepared=model,
        boundary=boundary,
        vertical_datum=manifest['vertical_datum'],
        datum_evidence=manifest['vertical_datum_evidence'],
        rainfall_end='finite_support',
        exponential_decay_depth_m=decay_depth,
    )
    return model, adapted, boundary
