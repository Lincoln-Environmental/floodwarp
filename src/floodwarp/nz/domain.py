"""Reuse FloodFM catchment delineation; never truncate contributing domains."""

from pathlib import Path
import numpy as np
from floodwarp.nz.manifest import role_path
from floodwarp.nz.resources import preflight_grid


def delineate_domain(
    *,
    root: Path,
    manifest: dict,
    point: tuple | None,
    polygon_wkt: str | None,
    options: dict,
    cache_root: Path | None = None,
    boundary_policy: dict | None = None,
    event_duration_s: float,
    device: str,
    allocation: dict,
    solver_method: str,
    use_corrected_cache_only: bool = False,
    preview: bool = False,
):
    from floodfm_terrain.prep import CatchmentDelineationConfig, point_aoi
    from floodfm_terrain.prep.geometry import coerce_aoi
    from floodfm_terrain.prep.grid import build_model_grid

    if (point is None) == (polygon_wkt is None):
        raise ValueError('Select a point or an AOI polygon')
    options = dict(options)
    bay_mouth = options.pop('receiving_bay_mouth', None)
    if options.get('coastal_receiving_system_enabled'):
        if point is None or bay_mouth is None:
            raise ValueError('Confirm a stream and draw a line across the receiving-bay mouth')
        distance = max(max(abs(east - point[0]), abs(north - point[1])) for east, north in bay_mouth)
        options['initial_context_m'] = max(options['initial_context_m'], distance + 1000.0)
    routing_resolution = options.pop("routing_resolution_m", 8.0)
    manifest = dict(manifest, routing_resolution_m=routing_resolution)
    radius = options.pop('hydraulic_aoi_radius_m', 0.0)
    downstream_context = options.pop('hydraulic_downstream_context_m', 1500.0)
    if radius < 0:
        raise ValueError('Hydraulic AOI radius must be nonnegative')
    if not preview:
        from floodwarp.nz.boundaries import validate_coastal_policy

        validate_coastal_policy(
            policy=boundary_policy, duration_s=event_duration_s, vertical_datum=manifest['vertical_datum']
        )
    base = None
    if radius > 0:
        from floodwarp.nz.topology import delineate_cached

        seed = (
            point_aoi(point=point, crs=manifest['epsg'], cell_m=16.0)
            if point is not None
            else coerce_aoi(aoi=polygon_wkt, crs=manifest['epsg'])
        )
        seed_config = CatchmentDelineationConfig(
            national_dem_path=role_path(root=root, manifest=manifest, role='routing'),
            coast_polygon_path=role_path(root=root, manifest=manifest, role='coast'),
            **options,
        )
        base, _ = delineate_cached(
            root=root, manifest=manifest, aoi=seed, config=seed_config, options=options, cache_root=cache_root
        )
        if base.diagnostics.get('still_deficient_sides'):
            sides = ', '.join(base.diagnostics['still_deficient_sides'])
            raise ValueError(
                f'The upstream catchment at the accepted location remains incomplete on {sides}; '
                f'area resolved so far is {base.contributing_area.area / 1e6:.1f} km². '
                'Choose a smaller tributary or use a larger routing analysis budget'
            )
        channel = (
            base.selected_channel_geometry
            if base.selected_channel_geometry is not None
            else base.drainage_network
        )
        if channel is None or channel.is_empty:
            from shapely.ops import unary_union

            channel = unary_union(geoms=list(base.outlets))
            if channel.is_empty:
                raise ValueError('No resolved source outlet for hydraulic AOI')
        from shapely.ops import unary_union

        if point is not None:
            from shapely.geometry import Point

            receiving = Point(*point).buffer(distance=downstream_context)
        else:
            receiving = unary_union(
                geoms=[outlet.buffer(distance=downstream_context) for outlet in base.outlets]
            )
        corridor = channel.intersection(receiving).buffer(distance=radius)
        geometry = corridor
        if base.land_geometry is not None:
            geometry = geometry.intersection(base.land_geometry)
        aoi = coerce_aoi(aoi=geometry, crs=manifest['epsg'])
    else:
        aoi = (
            point_aoi(point=point, crs=manifest['epsg'], cell_m=16.0)
            if point is not None
            else coerce_aoi(aoi=polygon_wkt, crs=manifest['epsg'])
        )
    config = CatchmentDelineationConfig(
        national_dem_path=role_path(root=root, manifest=manifest, role='routing'),
        coast_polygon_path=role_path(root=root, manifest=manifest, role='coast'),
        **options,
    )
    if base is not None:
        options['initial_window_bounds'] = list(base.window_bounds)
    if bay_mouth is not None:
        options['receiving_bay_mouth'] = bay_mouth
    from floodwarp.nz.topology import delineate_cached

    domain, cache = delineate_cached(
        root=root, manifest=manifest, aoi=aoi, config=config, options=options, cache_root=cache_root
    )
    if base is not None:
        from floodfm_terrain.prep.catchment import CatchmentDomain

        additional = base.contributing_area.difference(domain.contributing_area)
        contributing = domain.contributing_area.union(base.contributing_area)
        domain = CatchmentDomain(
            **{
                **vars(domain),
                'contributing_area': contributing,
                'model_polygon': domain.model_polygon.union(base.model_polygon),
                'upstream_area_km2': contributing.area / 1e6,
                'diagnostics': dict(
                    domain.diagnostics,
                    hydraulic_aoi_radius_m=radius,
                    retained_original_watershed_area_m2=base.contributing_area.area,
                    additional_original_cells_area_m2=additional.area,
                    source_window_policy='Conservative union of original point and hydraulic-AOI contributing areas',
                ),
            }
        )
    # Keep cache diagnostics separate from the physical dependency result.
    if cache_root is not None:
        from floodwarp.nz.manifest import write_document

        write_document(path=cache_root.parent / 'last_topology_request.json', document=cache)
    if domain.diagnostics.get('still_deficient_sides'):
        sides = ', '.join(domain.diagnostics['still_deficient_sides'])
        expansions = len(domain.diagnostics.get('window_expansions', []))
        raise ValueError(
            f'Routing analysis window still truncates contributing drainage on {sides} '
            f'after {expansions} expansions; the complete catchment has not been resolved'
        )
    if not domain.basins or any(kind in ('border', 'truncated', 'capped') for kind in domain.outlet_types):
        raise ValueError(f'Unresolved/truncated hydraulic outlet: {domain.outlet_types}')
    if not preview:
        noncoastal = any(kind not in ('coast', 'coastline', 'sink') for kind in domain.outlet_types)
        if noncoastal and (not boundary_policy or boundary_policy.get('mode') != 'reviewed_faces'):
            raise ValueError(
                'Inland receiving-water boundaries require a source-backed reviewed_faces policy'
            )
        if all(kind == 'sink' for kind in domain.outlet_types):
            raise ValueError(
                'A wholly closed basin requires a separately documented storage-only domain policy'
            )
    grid = build_model_grid(
        domain_geometry=domain.model_polygon,
        resolution_m=manifest['resolution_m'],
        domain_strategy='catchment_domain',
        domain_metadata=domain.diagnostics,
        required_channel_geometry=domain.selected_channel_geometry,
        land_geometry=domain.land_geometry,
    )
    method = 'hydraulic_aoi' if radius else 'drainage_point_or_drawn_aoi'
    if bay_mouth is not None:
        method = 'full_receiving_bay'
    selection = dict(hydraulic_aoi_radius_m=radius, method=method)
    estimate = preflight_grid(
        shape=grid.mask.shape,
        active_cells=int(grid.mask.sum()),
        duration_s=event_duration_s,
        resolution_m=manifest['resolution_m'],
        device=device,
        allocation=allocation,
        solver_method=solver_method,
        native_recovery_required=manifest.get('source_mode') == 'national' and not use_corrected_cache_only,
    )
    estimate.update(topology_cache=cache, selection=selection)
    if preview:
        return domain, grid, estimate
    if not estimate['accepted']:
        raise ValueError('; '.join(estimate['rejection_reasons']))
    if boundary_policy is None or boundary_policy.get('mode') == 'coastal_stage':
        # Resolve actual raster contacts before spending time on native recovery.
        from floodwarp.inputs import terrain_from_array

        terrain = terrain_from_array(
            elevation=np.zeros(grid.mask.shape),
            active=grid.mask,
            dx=grid.dx,
            dy=grid.dy,
            row_order='north_to_south',
            vertical_datum=manifest['vertical_datum'],
        )
        terrain.metadata['transform'] = list(grid.transform)
        from floodwarp.nz.boundaries import coastal_boundaries, verify_outlet_connectivity

        qx, qy = coastal_boundaries(
            terrain=terrain, land_geometry=domain.land_geometry, window_bounds=domain.window_bounds
        )
        faces = []
        for axis, codes in (('qx', qx), ('qy', qy)):
            rows, cols = np.where(codes == 2)
            faces.extend(
                dict(axis=axis, row=int(row), col=int(col), type='free')
                for row, col in zip(rows, cols, strict=True)
            )
        verify_outlet_connectivity(active=terrain.active, boundary=dict(faces=faces))
    return domain, grid, estimate
