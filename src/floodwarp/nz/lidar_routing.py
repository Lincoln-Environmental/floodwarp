"""Bounded depression filling and D8 drainage across flats on the 10 m DEM."""

from heapq import heappop, heappush

import numpy as np
from numba import njit
from floodfm_terrain.prep.hydrology import D8_NEIGHBOUR_OFFSETS


LIDAR_ROUTING_POLICY = 'priority_flood_spill_and_flat_distance_v1'
_DIAGONAL_DISTANCE = np.sqrt(2.0)


def window_border(*, shape):
    border = np.zeros(shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    return border


@njit(cache=True)
def spill_elevations(elevation, seeds):
    """Priority-Flood gives each cell the lowest spill elevation to an exit."""
    rows, cols = elevation.shape
    spill = np.full(elevation.shape, np.inf, dtype=np.float32)
    queue = [(np.float32(0), np.int64(0)) for _ in range(0)]
    seed_rows, seed_cols = np.nonzero(seeds)
    for row, col in zip(seed_rows, seed_cols):
        level = elevation[row, col]
        spill[row, col] = level
        heappush(queue, (level, row * cols + col))
    while queue:
        level, cell = heappop(queue)
        row, col = divmod(cell, cols)
        for dr, dc in D8_NEIGHBOUR_OFFSETS:
            nr, nc = row + dr, col + dc
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and np.isinf(spill[nr, nc])
                and np.isfinite(elevation[nr, nc])
            ):
                target_level = max(level, elevation[nr, nc])
                spill[nr, nc] = target_level
                heappush(queue, (target_level, nr * cols + nc))
    return spill


def condition_lidar_for_routing(elevation, max_fill_depth_m):
    """Keep exact spill heights so a routing gradient cannot split a filled flat."""
    elevation = np.asarray(elevation, dtype=np.float32)
    seeds = window_border(shape=elevation.shape) & np.isfinite(elevation)
    spill = spill_elevations(elevation=elevation, seeds=seeds)
    return np.where(np.isfinite(spill) & (spill - elevation <= max_fill_depth_m), spill, elevation)


@njit(cache=True)
def drain_flats(elevation, outlets, border):
    """Use downhill D8 first, then connect level cells by distance to an exit."""
    rows, cols = elevation.shape
    direction = np.full(elevation.shape, -1, dtype=np.int8)
    flat_neighbour = np.zeros(elevation.shape, dtype=np.bool_)
    for row in range(rows):
        for col in range(cols):
            level = elevation[row, col]
            if not np.isfinite(level):
                continue
            best_slope = 0.0
            best_tie = 8
            for code, (dr, dc) in enumerate(D8_NEIGHBOUR_OFFSETS):
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols and np.isfinite(elevation[nr, nc])):
                    continue
                drop = level - elevation[nr, nc]
                if drop == 0.0:
                    flat_neighbour[row, col] = True
                elif drop > 0.0 and not outlets[row, col]:
                    slope = drop / (_DIAGONAL_DISTANCE if dr and dc else 1.0)
                    tie = (code + row + col) % 8
                    if slope > best_slope or (slope == best_slope and tie < best_tie):
                        best_slope, best_tie = slope, tie
                        direction[row, col] = code

    downhill = direction.copy()
    crop_exits = border & np.isfinite(elevation) & (downhill < 0) & ~outlets
    seeds = flat_neighbour & ((downhill >= 0) | outlets | crop_exits)
    distance = np.full(elevation.shape, np.inf, dtype=np.float64)
    queue = [(0.0, np.int64(0)) for _ in range(0)]
    seed_rows, seed_cols = np.nonzero(seeds)
    for row, col in zip(seed_rows, seed_cols):
        distance[row, col] = 0.0
        heappush(queue, (0.0, row * cols + col))
    while queue:
        cost, cell = heappop(queue)
        row, col = divmod(cell, cols)
        if cost != distance[row, col]:
            continue
        for code, (dr, dc) in enumerate(D8_NEIGHBOUR_OFFSETS):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < rows and 0 <= nc < cols and elevation[nr, nc] == elevation[row, col]):
                continue
            trial = cost + (_DIAGONAL_DISTANCE if dr and dc else 1.0)
            next_direction = 7 - code
            if trial < distance[nr, nc]:
                distance[nr, nc] = trial
                direction[nr, nc] = next_direction
                heappush(queue, (trial, nr * cols + nc))
            elif (
                trial == distance[nr, nc]
                and (next_direction + nr + nc) % 8 < (direction[nr, nc] + nr + nc) % 8
            ):
                direction[nr, nc] = next_direction
    return direction, downhill, crop_exits


@njit(cache=True)
def flat_regions(elevation, repaired, unresolved):
    """Summarise equal-elevation components for the delineator's diagnostics."""
    rows, cols = elevation.shape
    seen = np.zeros(elevation.shape, dtype=np.bool_)
    queue = np.empty(elevation.size, dtype=np.int32)
    regions = []
    for row in range(rows):
        for col in range(cols):
            if seen[row, col] or not (repaired[row, col] or unresolved[row, col]):
                continue
            level = elevation[row, col]
            head, tail, repaired_count, sink_count = 0, 1, 0, 0
            queue[0] = row * cols + col
            seen[row, col] = True
            while head < tail:
                r, c = divmod(queue[head], cols)
                head += 1
                repaired_count += repaired[r, c]
                sink_count += unresolved[r, c]
                for dr, dc in D8_NEIGHBOUR_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc] and elevation[nr, nc] == level:
                        queue[tail] = nr * cols + nc
                        tail += 1
                        seen[nr, nc] = True
            regions.append((row, col, tail, repaired_count, sink_count))
    return regions


def lidar_flow_directions(*, elevation, outlet_mask=None, detailed=True):
    border = window_border(shape=elevation.shape)
    outlets = (
        np.zeros(elevation.shape, dtype=bool) if outlet_mask is None else np.asarray(outlet_mask, dtype=bool)
    )
    direction, downhill, crop_exits = drain_flats(elevation=elevation, outlets=outlets, border=border)
    repaired = (downhill < 0) & (direction >= 0)
    unresolved = np.isfinite(elevation) & (direction < 0) & ~outlets & ~crop_exits
    diagnostics = dict(
        crop_boundary_exit_cells=int(crop_exits.sum()),
        remaining_sink_cells=int(unresolved.sum()),
        flat_cells_routed=int(repaired.sum()),
    )
    if detailed:
        regions = flat_regions(elevation=elevation, repaired=repaired, unresolved=unresolved)
        repairs = []
        sinks = []
        for row, col, cells, repaired_count, sink_count in regions:
            record = dict(
                elevation_m=float(elevation[row, col]),
                component_cells=int(cells),
                sample_rc=[int(row), int(col)],
            )
            if repaired_count:
                repairs.append(
                    dict(
                        record,
                        sink_count_before=int(repaired_count),
                        links_introduced=int(repaired_count),
                        route_kind='distance_to_flat_exit',
                    )
                )
            if sink_count:
                sinks.append(dict(record, sink_count=int(sink_count)))
        diagnostics.update(
            direction_before_flat_repair=downhill,
            flat_repairs=repairs,
            unresolved_flat_sinks=sinks,
            near_flat_tolerance_m=0.0,
            near_flat_search_radius_cells=None,
        )
    return direction, diagnostics
