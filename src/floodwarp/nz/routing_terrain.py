"""Windowed LiDAR-first terrain for the existing FloodFM D8 algorithms."""

from pathlib import Path
from functools import partial
from types import FunctionType
import json
import numpy as np
from floodfm_terrain.store import NetCDFStore
from floodwarp.nz.national import source_identity, source_metadata_identity


_NANOSECONDS_PER_SECOND = 1_000_000_000
ACCEPTED_POINT_POLICY = 'retain_accepted_stream_pour_point_v1'


def retain_accepted_outlet(cell, direction, valid, own_type, resolution_m, shape):
    """Keep the accepted pour point as the upstream delineation seed."""
    return int(cell), 0.0


def accepted_point_delineator(function):
    """Reuse dependency routing while suppressing downstream point reseeding."""
    namespace = dict(function.__globals__)
    reseed = namespace['_reseed_point_aoi']
    reseed_namespace = dict(reseed.__globals__)
    reseed_namespace['_walk_to_catchment_outlet'] = retain_accepted_outlet
    adapted_reseed = FunctionType(
        reseed.__code__, reseed_namespace, reseed.__name__, reseed.__defaults__, reseed.__closure__
    )
    adapted_reseed.__kwdefaults__ = reseed.__kwdefaults__
    namespace['_reseed_point_aoi'] = adapted_reseed
    adapted = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    adapted.__kwdefaults__ = function.__kwdefaults__
    return adapted


def expanded_routing_bounds(bounds, margin_m, *, initial_bounds):
    west, south, east, north = bounds
    return (
        min(west - margin_m, initial_bounds[0]),
        min(south - margin_m, initial_bounds[1]),
        max(east + margin_m, initial_bounds[2]),
        max(north + margin_m, initial_bounds[3]),
    )


def initial_window_delineator(function, initial_bounds):
    """Start the AOI pass with the upstream extent already resolved."""
    namespace = dict(function.__globals__)
    namespace['_expand_bounds'] = partial(expanded_routing_bounds, initial_bounds=initial_bounds)
    adapted = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    adapted.__kwdefaults__ = function.__kwdefaults__
    return adapted


def routing_recipe(*, root, resolution_m=10.0):
    root = Path(root)
    return dict(
        version=1,
        resolution_m=float(resolution_m),
        lidar=source_identity(root / 'merge_nz_lidar_scaled.nc'),
        fallback=source_identity(root / 'merged_8m_dem_scaled.nc'),
        aggregation='native gap fill bilinear 8m then mean',
    )


def relocated_source_matches(*, recorded, current) -> bool:
    if not isinstance(recorded, dict):
        return False
    old_path, old_mtime = recorded.get('path'), recorded.get('mtime_ns')
    if not isinstance(old_path, str) or type(old_mtime) is not int:
        return False
    if old_path == current['path'] or Path(old_path).name != Path(current['path']).name:
        return False
    # A filesystem copy can retain only whole-second timestamps.
    new_mtime = current['mtime_ns']
    old_seconds, old_fraction = divmod(old_mtime, _NANOSECONDS_PER_SECOND)
    new_seconds, new_fraction = divmod(new_mtime, _NANOSECONDS_PER_SECOND)
    if old_mtime != new_mtime and (old_seconds != new_seconds or (old_fraction and new_fraction)):
        return False
    return recorded == source_metadata_identity(
        path=old_path, size_bytes=current['bytes'], mtime_ns=old_mtime
    )


def routing_recipe_matches(*, recorded, current) -> bool:
    if not isinstance(recorded, dict):
        return False
    matched = recorded.copy()
    for role in ('lidar', 'fallback'):
        if relocated_source_matches(recorded=matched.get(role), current=current[role]):
            matched[role] = current[role]
    return matched == current


def routing_dem_path(*, root: Path, resolution_m: float) -> Path:
    names = {8.0: 'merged_8m_dem_scaled.nc', 10.0: 'merged_10m_lidar_gapfilled.nc'}
    if resolution_m not in names:
        raise ValueError('Select the 8 m DEM or preprocessed 10 m LiDAR DEM')
    return Path(root) / names[resolution_m]


def prepared_routing_path(*, root, resolution_m=10.0):
    """Select a complete reduction whose source metadata matches the current inputs."""
    if resolution_m != 10.0:
        return None
    path = routing_dem_path(root=root, resolution_m=resolution_m)
    if not path.is_file():
        return None
    from netCDF4 import Dataset

    with Dataset(path) as dataset:
        if getattr(dataset, 'build_complete', 0) != 1:
            raise ValueError(f'National 10 m reduction is incomplete: {path}')
        recorded = json.loads(getattr(dataset, 'floodwarp_routing_recipe', '{}'))
        if not routing_recipe_matches(recorded=recorded, current=routing_recipe(root=root)):
            raise ValueError(f'National 10 m reduction is stale; rebuild from the current sources: {path}')
    return path


def aggregate_routing_window(*, lidar, fallback, west, south, size_m, resolution_m):
    """Use supported native reads and exact mean aggregation for either build path."""
    from affine import Affine
    from rasterio.warp import reproject, Resampling
    from floodfm_terrain.metrics import aggregate_exact

    factor = int(resolution_m)
    cells = size_m // factor
    bounds = (west, south, west + size_m, south + size_m)
    native = lidar.read_window(bounds).elevation.copy()
    native_valid = np.isfinite(native)
    native_counts = native_valid.reshape(cells, factor, cells, factor).sum(axis=(1, 3)).astype(np.uint8)
    gaps = ~native_valid
    del native_valid
    if gaps.any():
        fallback_bounds = (
            np.floor(west / 8) * 8 - 8,
            np.floor(south / 8) * 8 - 8,
            np.ceil((west + size_m) / 8) * 8 + 8,
            np.ceil((south + size_m) / 8) * 8 + 8,
        )
        read = fallback.read_window(fallback_bounds)
        filled = np.full(native.shape, np.nan, dtype=np.float32)
        reproject(
            source=read.elevation,
            destination=filled,
            src_transform=Affine(8, 0, read.bounds[0], 0, -8, read.bounds[3]),
            dst_transform=Affine(1, 0, west, 0, -1, south + size_m),
            src_crs='EPSG:2193',
            dst_crs='EPSG:2193',
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        native[gaps] = filled[gaps]
        del filled
    del gaps
    counts = np.isfinite(native).reshape(cells, factor, cells, factor).sum(axis=(1, 3)).astype(np.uint8)
    terrain = aggregate_exact(native_domain=native, factor=factor, output_cells=cells)
    return terrain, native_counts, counts


class RoutingTerrainStore:
    """Select the native 8 m DEM or a completed preprocessed 10 m reduction."""

    def __init__(
        self, path, expected_resolution_m=None, *, resolution_m=8.0, cache_root=None, report_progress=False
    ):
        if resolution_m not in (8.0, 10.0):
            raise ValueError('Select the 8 m DEM or preprocessed 10 m LiDAR DEM')
        self.resolution_m = float(resolution_m)
        self.report_progress = report_progress
        root = Path(path).parent
        if resolution_m == 8.0:
            self.path = routing_dem_path(root=root, resolution_m=resolution_m)
        else:
            self.path = prepared_routing_path(root=root, resolution_m=resolution_m)
            if self.path is None:
                raise ValueError(
                    'Preprocessed national 10 m DEM is not ready; use the 8 m DEM until its build completes'
                )

    def __enter__(self):
        self.store = NetCDFStore(self.path, expected_resolution_m=self.resolution_m)
        return self

    def __exit__(self, *args):
        return self.store.__exit__(*args)

    def read_window(self, bounds):
        if self.report_progress:
            from floodwarp.nz.progress import preparation_progress

            rows = round((bounds[3] - bounds[1]) / self.resolution_m)
            columns = round((bounds[2] - bounds[0]) / self.resolution_m)
            preparation_progress(
                'routing_window',
                f'Resolving {rows} × {columns} routing cells on the {self.resolution_m:g} m DEM',
                bounds=list(bounds),
                routing_cells=rows * columns,
            )
        return self.store.read_window(bounds)


def delineate_lidar(*, aoi, config, resolution_m, bay_mouth=None, initial_bounds=None):
    """Use the 10 m routing surface inside FloodFM's existing catchment workflow."""
    from floodfm_terrain.prep.catchment import delineate_catchment_domain
    from floodwarp.nz.lidar_routing import condition_lidar_for_routing, lidar_flow_directions

    original = delineate_catchment_domain
    namespace = dict(original.__globals__)
    namespace['NetCDFStore'] = partial(RoutingTerrainStore, resolution_m=resolution_m, report_progress=True)
    namespace['condition_dem_fill'] = condition_lidar_for_routing
    namespace['flow_direction_d8_with_diagnostics'] = lidar_flow_directions
    function = FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
    function.__kwdefaults__ = original.__kwdefaults__
    if config.coastal_receiving_system_enabled:
        from floodwarp.nz.coastal import coastal_delineator

        function = coastal_delineator(function=function, mouth=bay_mouth)
    elif aoi.metadata.get('point_easting_m') is not None:
        function = accepted_point_delineator(function)
    if initial_bounds is not None:
        function = initial_window_delineator(function, initial_bounds)
    from dataclasses import replace

    domain = function(aoi=aoi, config=config)
    return replace(
        domain,
        dem_source=str(
            prepared_routing_path(root=Path(config.national_dem_path).parent, resolution_m=resolution_m)
        ),
    )


def routing_flow_directions(elevation, outlet_mask=None):
    """Resolve crop-boundary flat exits without labelling them as coast/lake outlets."""
    from floodfm_terrain.prep.hydrology import flow_direction_d8_with_diagnostics

    direction, diagnostics = flow_direction_d8_with_diagnostics(elevation=elevation, outlet_mask=outlet_mask)
    valid = np.isfinite(elevation)
    ring = np.zeros(valid.shape, dtype=bool)
    ring[0, :] = ring[-1, :] = True
    ring[:, 0] = ring[:, -1] = True
    exits = ring & valid & (direction < 0)
    if exits.any():
        combined = exits if outlet_mask is None else exits | np.asarray(outlet_mask, dtype=bool)
        direction, diagnostics = flow_direction_d8_with_diagnostics(elevation=elevation, outlet_mask=combined)
    diagnostics['crop_boundary_exit_cells'] = int(exits.sum())
    return direction, diagnostics


def screen_routing_window(*, terrain, resolution_m):
    """Calculate provisional drainage on the selected routing DEM."""
    from floodfm_terrain.prep.hydrology import condition_dem_fill, flow_accumulation_m2

    valid = np.isfinite(terrain)
    if resolution_m == 10.0:
        from floodwarp.nz.lidar_routing import condition_lidar_for_routing, lidar_flow_directions

        conditioned = condition_lidar_for_routing(elevation=terrain, max_fill_depth_m=20.0)
        direction, summary = lidar_flow_directions(elevation=conditioned, detailed=False)
        summary['boundary_exit_cells'] = summary.pop('crop_boundary_exit_cells')
        summary['method'] = 'Priority-Flood spill elevations with D8 drainage toward exits from level cells'
    else:
        conditioned = condition_dem_fill(elevation=terrain, max_fill_depth_m=20.0)
        direction, _ = routing_flow_directions(elevation=conditioned)
        ring = np.zeros(valid.shape, dtype=bool)
        ring[0, :] = ring[-1, :] = True
        ring[:, 0] = ring[:, -1] = True
        exits = ring & valid & (direction < 0)
        summary = dict(
            boundary_exit_cells=int(exits.sum()),
            remaining_sink_cells=int((valid & (direction < 0) & ~exits).sum()),
            method='Existing D8 flat resolver with provisional exits only at pre-existing valid window-border sinks',
        )
    accumulation = flow_accumulation_m2(flow_direction=direction, cell_area_m2=resolution_m**2, valid=valid)
    summary['qualification'] = (
        'Screening-window areas are provisional and are checked during delineation; no lake outlet is inferred'
    )
    return direction, accumulation, valid, summary
