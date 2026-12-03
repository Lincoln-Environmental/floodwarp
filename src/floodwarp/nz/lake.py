"""Build a source-identified lake tributary model from one accepted stream point.

The selected tributary point defines an upstream-only catchment and a single
receiving-water outlet face. Lake bathymetry and storage are not inferred.
"""

from pathlib import Path
import numpy as np


def lake_boundary_request(request: dict) -> dict:
    """Use the already accepted map point; no external boundary file is needed."""
    point = request.get('point')
    if point is None or len(point) != 2 or not np.isfinite(np.asarray(point, dtype=float)).all():
        raise ValueError('Accept a lake tributary stream point before preparation')
    mode = request.get('lake_boundary_mode', 'free')
    if mode not in ('free', 'constant'):
        raise ValueError('Choose FREE tributary outflow or a constant lake water level')
    policy = dict(
        mode='lake_outlet',
        kind=mode,
        accepted_point=list(point),
        source_evidence='User-accepted tributary pour point on the local map; bounded upstream D8 routing delineation',
        vertical_datum='NZVD2016',
    )
    if request.get('lake_boundary_line') is not None:
        policy['drawn_boundary'] = request['lake_boundary_line']
        policy['source_evidence'] = (
            'User-drawn lake boundary reached by downstream DEM routing from the accepted tributary'
        )
    if mode == 'constant':
        raw = request.get('lake_level_m')
        if raw is None or str(raw).strip() == '':
            raise ValueError('Enter an absolute lake water level in metres NZVD2016')
        level = float(raw)
        if not np.isfinite(level):
            raise ValueError('Lake water level must be finite metres NZVD2016')
        policy['level_m'] = level
    return policy


def project_lake_boundary(*, draft: dict, epsg: int):
    """Project an open user-drawn outlet line into the DEM coordinates."""
    from pyproj import Transformer
    from shapely.geometry import LineString
    from shapely.ops import transform

    if not isinstance(draft, dict):
        raise ValueError('Draw a lake boundary line with at least two points')
    coordinates = np.asarray(draft.get('coordinates'), dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[0] < 2
        or coordinates.shape[1] != 2
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError('Draw a lake boundary line with at least two points')
    converter = Transformer.from_crs(crs_from=4326, crs_to=epsg, always_xy=True)
    line = transform(func=converter.transform, geom=LineString(coordinates))
    if not line.is_valid or not line.is_simple or line.is_closed:
        raise ValueError('Draw an open lake boundary line without crossings')
    return line


def lake_tributary_domain(
    *,
    root: Path,
    manifest: dict,
    point: tuple,
    request: dict,
    output_parent: Path,
    event_duration_s: float,
    device: str,
    allocation: dict,
    solver_method: str,
    preview: bool,
    use_corrected_cache_only: bool = False,
):
    """Recover exactly the delineated upstream watershed, without routing through the lake."""
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely.ops import transform
    from floodfm_terrain.prep import point_aoi
    from floodfm_terrain.prep.catchment import CatchmentBasin, CatchmentDomain
    from floodfm_terrain.prep.grid import build_model_grid
    from floodwarp.nz.resources import preflight_grid
    from floodwarp.nz.tributary import delineate_tributary

    if manifest.get('source_mode') != 'national' or manifest.get('epsg') != 2193:
        raise ValueError('Lake tributary preparation currently requires the local national NZTM DEM inputs')
    if point is None:
        raise ValueError('Accept a tributary stream point before preparing the lake boundary')
    response = delineate_tributary(request=dict(request, root=str(root), output_parent=str(output_parent)))
    if not response.get('complete') or response.get('assessment') != 'lake_tributary':
        raise ValueError('Only a complete upstream lake tributary delineation can be prepared')
    converter = Transformer.from_crs(4326, manifest['epsg'], always_xy=True)
    catchment = transform(converter.transform, shape(response['contributing_geojson']))
    outlet = transform(converter.transform, shape(response['outlet_geojson']))
    if catchment.is_empty or not catchment.is_valid or catchment.area <= 0:
        raise ValueError('Upstream lake catchment geometry is invalid')
    drawn_boundary = response.get('lake_boundary_geojson')
    if request.get('lake_boundary_line') is not None and drawn_boundary is None:
        raise ValueError('Delineate the catchment to the drawn lake boundary before preparation')
    if (
        drawn_boundary is None
        and Point(*point).distance(outlet) > float(request.get('routing_resolution_m', 10.0)) * 1.5
    ):
        raise ValueError('Saved tributary outlet does not match the accepted map point')
    network = (
        None
        if response.get('network') is None
        else transform(converter.transform, shape(response['network']))
    )
    downstream = (
        None
        if response.get('downstream_geojson') is None
        else transform(converter.transform, shape(response['downstream_geojson']))
    )
    resolution = float(request.get('routing_resolution_m', 10.0))
    model_polygon = catchment
    grid_limit = None
    notes = (
        'Lake shoreline, bathymetry and storage are not modelled; the hydraulic domain ends at the accepted tributary point.',
        'The receiving-water boundary is resolved on the hydraulic grid; FREE drainage neglects lake backwater.',
    )
    metadata = dict(
        method='bounded_D8_upstream_only',
        original_selected_point=list(point),
        accepted_outlet_nztm=list(outlet.coords[0]),
        downstream_outlet_nztm=None if downstream is None else list(downstream.coords[0]),
        routing_resolution_m=resolution,
        source=response['source'],
        receiving_water='lake',
        lake_storage_modelled=False,
        lake_shoreline_delineated=False,
        cache_hit=response['cache_hit'],
    )
    if drawn_boundary is not None:
        cut = transform(func=converter.transform, geom=shape(context=drawn_boundary))
        grid_limit = model_polygon
        metadata['drawn_lake_boundary_nztm'] = cut.wkt
        metadata['method'] = 'bounded_D8_upstream_of_drawn_line'
        notes = ('The tributary was delineated to the user-drawn lake boundary.', notes[1])
        if network is not None:
            network = network.intersection(model_polygon)
    basin = CatchmentBasin(
        entry_points=(outlet,),
        outlet_point=outlet,
        outlet_type='major_river',
        contributing_area=catchment,
        area_m2=float(catchment.area),
    )
    domain = CatchmentDomain(
        aoi=point_aoi(point=point, crs=manifest['epsg'], cell_m=16.0),
        basins=(basin,),
        model_polygon=model_polygon,
        contributing_area=catchment,
        drainage_network=network,
        selected_channel_geometry=network,
        land_geometry=None,
        corridor_geometry=None,
        upstream_area_km2=float(catchment.area / 1e6),
        dem_source=response['source']['source']['path'],
        window_bounds=tuple(catchment.bounds),
        resolution_m=resolution,
        diagnostics=metadata,
        qa_warnings=notes,
    )
    grid = build_model_grid(
        domain_geometry=model_polygon,
        resolution_m=manifest['resolution_m'],
        domain_strategy='catchment_domain',
        domain_metadata=metadata,
        required_channel_geometry=network,
        land_geometry=grid_limit,
    )
    estimate = preflight_grid(
        shape=grid.mask.shape,
        active_cells=int(grid.mask.sum()),
        duration_s=event_duration_s,
        device=device,
        resolution_m=manifest['resolution_m'],
        allocation=allocation,
        solver_method=solver_method,
        native_recovery_required=manifest.get('source_mode') == 'national' and not use_corrected_cache_only,
    )
    if not preview and not estimate['accepted']:
        raise ValueError('; '.join(estimate['rejection_reasons']))
    estimate['topology_cache'] = dict(
        hit=response['cache_hit'],
        key=response.get('cache_key'),
        source='source-identified lake tributary delineation',
    )
    estimate['selection'] = dict(
        method='lake_tributary_upstream_only',
        lake_shoreline_delineated=False,
        outlet_nztm=list(outlet.coords[0]),
    )
    return domain, grid, estimate


def drawn_lake_policy(*, terrain, grid, cut_wkt: str, policy: dict) -> dict:
    from shapely import from_wkt, intersects, linestrings
    from floodwarp.inputs import boundary_faces

    cut = from_wkt(geometry=cut_wkt)
    west, south = grid.bounds[:2]
    kind = 'free' if policy['kind'] == 'free' else 'stage'
    face_details = dict(type=kind, source='User-drawn lake boundary line intersecting model interfaces')
    if kind == 'stage':
        face_details.update(stage_m=policy['level_m'], vertical_datum=policy['vertical_datum'])
    faces = []
    for axis, codes in zip(('qx', 'qy'), boundary_faces(terrain=terrain), strict=True):
        rows, cols = np.nonzero(codes == 1)
        if axis == 'qx':
            east, north = west + cols * grid.dx, south + (rows + 0.5) * grid.dy
            normal = np.array([grid.dx / 2, 0.0])
        else:
            east, north = west + (cols + 0.5) * grid.dx, south + rows * grid.dy
            normal = np.array([0.0, grid.dy / 2])
        centres = np.column_stack((east, north))
        crossings = linestrings(coords=np.stack((centres - normal, centres + normal), axis=1))
        selected = intersects(crossings, cut)
        faces.extend(
            dict(axis=axis, row=int(row), col=int(col), **face_details)
            for row, col in zip(rows[selected], cols[selected], strict=True)
        )
    if not faces:
        raise ValueError(
            'The drawn lake boundary crosses no exterior model faces at the current grid resolution'
        )
    assumption = (
        f'FREE flow across {len(faces)} faces on the drawn lake boundary.'
        if kind == 'free'
        else f'Constant lake stage {policy["level_m"]:g} m NZVD2016 across {len(faces)} faces on the drawn lake boundary.'
    )
    return dict(
        mode='reviewed_faces',
        grid_hash=grid.grid_metadata().content_hash(),
        source_evidence=policy['source_evidence'],
        assumption=assumption,
        receiving_water_representation='documented_free_outfall' if kind == 'free' else 'prescribed_stage',
        lake_configuration=policy,
        faces=faces,
    )


def lake_outlet_policy(*, terrain, grid, domain, policy: dict) -> dict:
    """Project the accepted tributary inlet onto its nearest *closed* hydraulic interface."""
    from pyproj import Transformer
    from shapely.geometry import Point
    from affine import Affine
    from floodwarp.inputs import boundary_faces

    if policy.get('mode') != 'lake_outlet' or len(domain.basins) != 1:
        raise ValueError('Lake outlet policy requires one delineated tributary')
    if policy.get('vertical_datum') != terrain.metadata['vertical_datum']:
        raise ValueError('Lake stage datum must match terrain elevations')
    if policy.get('drawn_boundary') is not None:
        return drawn_lake_policy(
            terrain=terrain, grid=grid, cut_wkt=domain.diagnostics['drawn_lake_boundary_nztm'], policy=policy
        )
    x, y = Transformer.from_crs(4326, grid.epsg, always_xy=True).transform(*policy['accepted_point'])
    outlet = domain.basins[0].outlet_point
    if outlet.distance(Point(x, y)) > max(grid.dx, grid.dy) * 2:
        raise ValueError('Lake boundary point changed after tributary delineation')
    transform = Affine(*terrain.metadata['transform'][:6])
    ny = terrain.active.shape[0]
    qx, qy = boundary_faces(terrain=terrain)
    downstream = domain.diagnostics.get('downstream_outlet_nztm')
    travel = (
        None
        if downstream is None
        else np.asarray(downstream, dtype=float) - np.asarray(outlet.coords[0], dtype=float)
    )
    if travel is not None and (not np.isfinite(travel).all() or np.dot(travel, travel) <= 0.0):
        raise ValueError('Invalid downstream D8 direction at the selected tributary outlet')
    candidates = []
    for axis, codes in (('qx', qx), ('qy', qy)):
        rows, cols = np.where(codes == 1)
        east = transform.c + (cols + (0.0 if axis == 'qx' else 0.5)) * terrain.dx
        north = transform.f - (ny - rows - (0.5 if axis == 'qx' else 0.0)) * terrain.dy
        squared = (east - x) ** 2 + (north - y) ** 2
        if travel is not None:
            # The upstream D8 point and its next cell define a downstream ray.
            # Intersect actual model-interface segments, not merely the closest
            # landward edge. The source and model grids need not be aligned.
            if axis == 'qx' and abs(travel[0]) > 1.0e-12:
                distance_along = (east - outlet.x) / travel[0]
                intercept = outlet.y + distance_along * travel[1]
                crosses = (distance_along > 0.0) & (np.abs(intercept - north) <= terrain.dy * 0.5 + 1.0e-6)
            elif axis == 'qy' and abs(travel[1]) > 1.0e-12:
                distance_along = (north - outlet.y) / travel[1]
                intercept = outlet.x + distance_along * travel[0]
                crosses = (distance_along > 0.0) & (np.abs(intercept - east) <= terrain.dx * 0.5 + 1.0e-6)
            else:
                crosses = np.zeros(squared.shape, dtype=bool)
            squared = np.where(crosses, squared, np.inf)
        if np.isfinite(squared).any():
            index = int(np.argmin(squared))
            candidates.append((float(squared[index]), axis, int(rows[index]), int(cols[index])))
    if not candidates:
        raise ValueError(
            'Lake tributary outlet has no downstream-facing hydraulic interface; check the selected stream point'
        )
    distance2, axis, row, col = min(candidates)
    tolerance = max(30.0, 2.5 * max(grid.dx, grid.dy))
    if distance2 > tolerance**2:
        raise ValueError(
            f'Accepted lake tributary point is {distance2**0.5:.1f} m from the nearest hydraulic outlet face; check the delineation'
        )
    face = dict(
        axis=axis,
        row=row,
        col=col,
        type='free' if policy['kind'] == 'free' else 'stage',
        source='Accepted map tributary point, exact downstream D8 ray/interface intersection'
        if travel is not None
        else 'Accepted map tributary point, nearest exterior face (D8 sink)',
    )
    if face['type'] == 'stage':
        face.update(stage_m=policy['level_m'], vertical_datum=policy['vertical_datum'])
    assumption = (
        'FREE flow at the accepted lake tributary outlet (one hydraulic face). Lake level/backwater and storage excluded.'
        if face['type'] == 'free'
        else f'Constant lake stage {policy["level_m"]:g} m NZVD2016 at the accepted tributary outlet (one hydraulic face). Lake storage excluded.'
    )
    if travel is None:
        assumption += ' The routing point is a D8 sink; nearest eligible exterior face was used without downstream orientation.'
    return dict(
        mode='reviewed_faces',
        grid_hash=grid.grid_metadata().content_hash(),
        source_evidence=policy['source_evidence'],
        assumption=assumption,
        receiving_water_representation='documented_free_outfall'
        if face['type'] == 'free'
        else 'prescribed_stage',
        lake_configuration=policy,
        selected_outlet_face_distance_m=float(distance2**0.5),
        faces=[face],
        stage_series={},
    )
