"""Bounded, cached tributary delineation to an accepted point or lake boundary."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from floodwarp.nz.manifest import write_document
from floodwarp.nz.national import source_identity
from floodwarp.nz.progress import preparation_progress


_BOUNDARY_OVERLAY_TOLERANCE_M = 1.0e-6


def cell_centres(*, indices, columns, bounds, resolution):
    rows, cols = np.divmod(indices, columns)
    return np.stack((bounds[0] + (cols + 0.5) * resolution, bounds[3] - (rows + 0.5) * resolution), axis=-1)


def boundary_crossings(*, line, downstream, shape, bounds, resolution):
    """Find directed D8 links across the finite drawn line and their approach sides."""
    from shapely import intersects, linestrings
    from shapely.geometry import LineString

    rows, cols = shape
    left, bottom, right, top = line.bounds
    r0 = max(0, int(np.floor((bounds[3] - top) / resolution)) - 1)
    r1 = min(rows, int(np.ceil((bounds[3] - bottom) / resolution)) + 1)
    c0 = max(0, int(np.floor((left - bounds[0]) / resolution)) - 1)
    c1 = min(cols, int(np.ceil((right - bounds[0]) / resolution)) + 1)
    sources = (np.arange(r0, r1)[:, None] * cols + np.arange(c0, c1)).ravel()
    sources = sources[downstream[sources] >= 0]
    starts = cell_centres(indices=sources, columns=cols, bounds=bounds, resolution=resolution)
    ends = cell_centres(indices=downstream[sources], columns=cols, bounds=bounds, resolution=resolution)
    sides = np.zeros(downstream.size, dtype=np.int8)
    blocked = np.zeros(downstream.size, dtype=bool)
    vertices = np.asarray(line.coords)
    for first, last in zip(vertices[:-1], vertices[1:], strict=True):
        dx, dy = last - first
        if dx == 0.0 and dy == 0.0:
            continue
        from_side = dx * (starts[:, 1] - first[1]) - dy * (starts[:, 0] - first[0])
        to_side = dx * (ends[:, 1] - first[1]) - dy * (ends[:, 0] - first[0])
        nearby = np.flatnonzero(
            (from_side * to_side <= 0.0)
            & np.all(starts >= np.minimum(first, last) - resolution, axis=1)
            & np.all(starts <= np.maximum(first, last) + resolution, axis=1)
        )
        links = linestrings(coords=np.stack((starts[nearby], ends[nearby]), axis=1))
        crossing = nearby[intersects(links, LineString([first, last]))]
        indices = sources[crossing]
        blocked[indices] = True
        direction = np.sign(from_side[crossing] - to_side[crossing]).astype(np.int8)
        new = (sides[indices] == 0) & (direction != 0)
        sides[indices[new]] = direction[new]
    return blocked, sides


def route_to_lake_line(*, line, direction, valid, bounds, resolution, accepted_index):
    from floodfm_terrain.prep.hydrology import build_d8_graph

    downstream, _ = build_d8_graph(direction=direction, valid_mask=valid)
    blocked, sides = boundary_crossings(
        line=line, downstream=downstream, shape=valid.shape, bounds=bounds, resolution=resolution
    )
    cell = accepted_index
    for _ in range(valid.size):
        if sides[cell]:
            seeds = (sides == sides[cell]).reshape(valid.shape)
            stopped = direction.copy()
            stopped.ravel()[blocked] = -1
            return stopped, seeds, (cell, int(downstream[cell]))
        target = int(downstream[cell])
        if target < 0:
            return None
        cell = target
    raise ValueError('A routing cycle prevents the accepted stream from reaching the drawn boundary')


def close_line_end_gaps(*, line, envelope, resolution):
    """Close gaps up to two DEM cells wide without extending the open outlet."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    vertices = list(line.coords)
    for index in (0, -1):
        point = Point(vertices[index])
        if not envelope.contains(point):
            continue
        edge = nearest_points(point, envelope.boundary)[1]
        distance = point.distance(edge)
        if 0.0 < distance <= 2 * resolution:
            end = np.asarray(edge.coords[0])
            direction = (end - np.asarray(point.coords[0])) / distance
            beyond_edge = tuple(end + direction * _BOUNDARY_OVERLAY_TOLERANCE_M)
            vertices.insert(0 if index == 0 else len(vertices), beyond_edge)
    return LineString(vertices)


def fit_catchment_to_line(*, upstream, valid, line, bounds, resolution, crossing):
    """Close the outlet on the exact line, resolving the partial DEM cells it crosses."""
    from affine import Affine
    from rasterio.features import rasterize
    from scipy.ndimage import binary_dilation
    from shapely import get_parts
    from shapely.ops import split, unary_union
    from floodfm_terrain.prep.catchment import _polygonise_mask

    grid_transform = Affine(resolution, 0.0, bounds[0], 0.0, -resolution, bounds[3])
    band = rasterize(
        [(line.buffer(resolution, cap_style='flat'), 1)],
        out_shape=valid.shape,
        transform=grid_transform,
        all_touched=True,
        dtype='uint8',
    ).astype(bool)
    collar = band & valid & binary_dilation(upstream, structure=np.ones((3, 3), dtype=bool))
    envelope, _ = _polygonise_mask(upstream | collar, bounds, resolution, preserve_holes=True)
    splitter = close_line_end_gaps(line=line, envelope=envelope, resolution=resolution)
    polygons = [part for part in get_parts(envelope) if part.geom_type == 'Polygon']
    pieces = [piece for part in polygons for piece in split(geom=part, splitter=splitter).geoms]
    if len(pieces) < 2:
        raise ValueError('Extend the drawn line past both banks so it crosses the new catchment completely')
    labels = rasterize(
        [(piece, index) for index, piece in enumerate(pieces, 1)],
        out_shape=valid.shape,
        transform=grid_transform,
        dtype='int32',
    )
    source_id, receiving_id = labels.ravel()[list(crossing)]
    if source_id == 0 or receiving_id == 0 or source_id == receiving_id:
        raise ValueError(
            'The drawn line must separate the upstream and downstream sides at the stream crossing'
        )
    kept_ids = set(np.unique(labels[upstream]))
    kept_ids.discard(receiving_id)
    kept = unary_union(geoms=[piece for index, piece in enumerate(pieces, 1) if index in kept_ids])
    removed = unary_union(geoms=[piece for index, piece in enumerate(pieces, 1) if index not in kept_ids])
    shared = kept.boundary.intersection(removed.boundary)
    cut = line.intersection(shared.buffer(_BOUNDARY_OVERLAY_TOLERANCE_M))
    if cut.length <= 0.0:
        raise ValueError('Extend the drawn line past both banks so it crosses the new catchment completely')
    return kept, cut


def delineate_tributary(request):
    from pyproj import Transformer
    from shapely.geometry import mapping, Point, LineString
    from shapely.ops import nearest_points, transform
    from floodfm_terrain.prep.hydrology import build_d8_graph
    from floodfm_terrain.prep.catchment import (
        _route_to_aoi,
        _mask_edge_sides,
        _expand_window,
        _polygonise_mask,
        _drainage_network,
    )
    from floodwarp.nz.routing_terrain import RoutingTerrainStore, screen_routing_window

    point = request.get('point')
    if point is None:
        raise ValueError('Select and accept a tributary stream point just upstream of the lake')
    root = Path(request['root']).expanduser().resolve()
    resolution = float(request.get('routing_resolution_m', 10.0))
    if resolution not in (8.0, 10.0):
        raise ValueError('Choose the 8 m DEM or completed preprocessed 10 m DEM')
    converter = Transformer.from_crs(4326, 2193, always_xy=True)
    x, y = converter.transform(*point)
    line = None
    if request.get('lake_boundary_line') is not None:
        from floodwarp.nz.lake import project_lake_boundary

        line = project_lake_boundary(draft=request['lake_boundary_line'], epsg=2193)
    store = RoutingTerrainStore(root / 'merged_8m_dem_scaled.nc', resolution_m=resolution)
    routing_policy = 'explicit_existing_border_sink_exits_v1'
    if resolution == 10.0:
        from floodwarp.nz.lidar_routing import LIDAR_ROUTING_POLICY

        routing_policy = LIDAR_ROUTING_POLICY
    identity = dict(
        schema=4,
        routing_policy=routing_policy,
        source=source_identity(store.path),
        point=[float(x), float(y)],
        resolution_m=resolution,
        threshold_m2=float(request.get('stream_threshold_m2', 5000000.0)),
        fill_depth_m=20.0,
        method='FloodFM D8 upstream union at accepted cell; no downstream reseeding',
    )
    if line is not None:
        identity.update(
            method='FloodFM D8 upstream union at the drawn lake line v2', lake_boundary_line=list(line.coords)
        )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(request['output_parent']).expanduser() / 'tributary_cache' / f'{key}.json'
    if cache.is_file():
        result = json.loads(cache.read_text())
        result['cache_hit'] = True
        return result
    limit = float(request.get('delineation_timeout_s', 90.0))
    started = time.monotonic()
    left, bottom, right, top = (x, y, x, y) if line is None else line.bounds
    bounds = tuple(
        float(v)
        for v in (
            np.floor((min(x, left) - 3000) / resolution) * resolution,
            np.floor((min(y, bottom) - 3000) / resolution) * resolution,
            np.ceil((max(x, right) + 3000) / resolution) * resolution,
            np.ceil((max(y, top) + 3000) / resolution) * resolution,
        )
    )
    crossing = None
    with store:
        for expansion in range(5):
            rows, cols = (
                round((bounds[3] - bounds[1]) / resolution),
                round((bounds[2] - bounds[0]) / resolution),
            )
            if rows * cols > 12000000:
                raise ValueError(
                    'Tributary catchment exceeds the routing cell budget; upstream area is incomplete and has not been truncated into a model'
                )
            if time.monotonic() - started >= limit:
                raise ValueError(
                    'Tributary delineation reached its time limit; no complete catchment is claimed'
                )
            preparation_progress(
                'tributary_delineation',
                f'Upstream-only tributary catchment: routing window {rows} × {cols}; expansion {expansion}/4',
            )
            read = store.read_window(bounds)
            terrain = read.elevation
            valid = np.isfinite(terrain)
            row, col = int((bounds[3] - y) // resolution), int((x - bounds[0]) // resolution)
            if not valid[row, col]:
                raise ValueError(
                    'The accepted tributary point has no DEM coverage; choose a stream cell on land upstream of the lake'
                )
            direction, accumulation, valid, _ = screen_routing_window(
                terrain=terrain, resolution_m=resolution
            )
            if line is None:
                seed = np.zeros(valid.shape, dtype=bool)
                seed[row, col] = True
            else:
                line_routing = route_to_lake_line(
                    line=line,
                    direction=direction,
                    valid=valid,
                    bounds=bounds,
                    resolution=resolution,
                    accepted_index=row * cols + col,
                )
                if line_routing is None:
                    if expansion == 4:
                        raise ValueError(
                            'The downstream path from the accepted tributary does not reach the drawn line. Draw across that stream farther downstream.'
                        )
                    bounds = (bounds[0] - 2000.0, bounds[1] - 2000.0, bounds[2] + 2000.0, bounds[3] + 2000.0)
                    continue
                direction, seed, crossing = line_routing
            # Reuse the dependency graph traversal. Only its upstream union
            # matters: downstream termination/trace distance never expands this domain.
            routing = _route_to_aoi(direction, valid, seed, accumulation, None, resolution, float('inf'))
            upstream = routing.upstream_mask
            if line is not None and not upstream[row, col]:
                raise ValueError(
                    'Draw the lake boundary across the downstream stream path, clear of any section where the line follows the channel'
                )
            sides = _mask_edge_sides(upstream)
            if not sides:
                break
            if expansion == 4:
                raise ValueError(
                    'Tributary catchment still reaches the analysis edge after four expansions; result is incomplete, not a clipped catchment'
                )
            bounds = _expand_window(bounds, sides, 2000.0, resolution)
        from scipy.ndimage import binary_dilation

        missing_edge = binary_dilation(upstream, structure=np.ones((3, 3), dtype=bool)) & ~valid
        if line is None:
            missing_edge[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = False
        else:
            missing_edge &= ~binary_dilation(seed, structure=np.ones((3, 3), dtype=bool))
        if missing_edge.any():
            raise ValueError(
                'DEM NODATA touches the upstream catchment away from the selected inlet; complete contributing coverage cannot be confirmed'
            )
        cut = None
        if line is None:
            catchment, _ = _polygonise_mask(upstream, bounds, resolution, preserve_holes=True)
        else:
            catchment, cut = fit_catchment_to_line(
                upstream=upstream,
                valid=valid,
                line=line,
                bounds=bounds,
                resolution=resolution,
                crossing=crossing,
            )
        if catchment is None or catchment.is_empty:
            raise ValueError('No upstream tributary catchment was resolved')
        downstream, _ = build_d8_graph(direction, valid)
        next_index = int(downstream[row * valid.shape[1] + col]) if crossing is None else crossing[1]
        downstream_location = None
        if next_index >= 0:
            next_row, next_col = divmod(next_index, valid.shape[1])
            downstream_location = Point(
                bounds[0] + (next_col + 0.5) * resolution, bounds[3] - (next_row + 0.5) * resolution
            )
        network = _drainage_network(
            upstream & (accumulation >= identity['threshold_m2']),
            downstream,
            bounds,
            resolution,
            require_target_in_mask=True,
        )
    inverse = Transformer.from_crs(2193, 4326, always_xy=True)
    geometry = mapping(transform(inverse.transform, catchment))
    outlet = Point(bounds[0] + (col + 0.5) * resolution, bounds[3] - (row + 0.5) * resolution)
    if crossing is not None:
        cells = cell_centres(indices=crossing, columns=cols, bounds=bounds, resolution=resolution)
        outlet = nearest_points(Point(cells[0]), LineString(cells).intersection(line))[1]
    result = dict(
        assessment='lake_tributary',
        delineation_only=True,
        complete=True,
        cache_hit=False,
        contributing_area_m2=float(upstream.sum() * resolution**2),
        contributing_geojson=geometry,
        domain_geojson=geometry,
        network=None if network is None else mapping(transform(inverse.transform, network)),
        outlet_geojson=mapping(transform(inverse.transform, outlet)),
        downstream_geojson=None
        if downstream_location is None
        else mapping(transform(inverse.transform, downstream_location)),
        boundary_types=['selected_lake_tributary_inlet'],
        preflight=dict(
            shape=list(upstream.shape), active_cells=int(upstream.sum()), allocated_cells=int(upstream.size)
        ),
        source=identity,
        cache_key=key,
        expansions=expansion,
        qa_warnings=[
            'The upstream catchment terminates at the accepted tributary point; no lake shoreline or lake storage is inferred.',
            'The accepted point is reused automatically as the hydraulic outlet. FREE outflow neglects lake backwater; enter a constant lake level to prescribe it.',
        ],
    )
    if cut is not None:
        result.update(
            contributing_area_m2=float(catchment.area),
            lake_boundary_geojson=mapping(transform(inverse.transform, cut)),
            boundary_types=['drawn_lake_boundary'],
            qa_warnings=[
                'The catchment ends at the drawn lake boundary. FREE outflow neglects lake backwater.'
            ],
        )
    write_document(path=cache, document=result)
    return result
