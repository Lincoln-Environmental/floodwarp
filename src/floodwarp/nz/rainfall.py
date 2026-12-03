"""HIRDS depth extraction, selectable temporal profiles and coastal support."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import FunctionType
import zipfile
import numpy as np


def prepare_design_rainfall(
    *,
    grid,
    config,
    dt_s,
    domain,
    output,
    temporal_pattern='hirds_v4',
    temporal_region='new_zealand',
    coastal_extension=False,
):
    from floodfm_terrain.prep.hirds_rainfall import prepare_hirds_rainfall
    from floodwarp.nz.hirds_profiles import configure_temporal_pattern, hirds_temporal_forcing

    event = configure_temporal_pattern(
        event=dict(
            version=config.hirds_version,
            duration_h=config.duration_h,
            temporal_durations_h=list(config.temporal_durations_h or (config.duration_h,)),
        ),
        pattern=temporal_pattern,
        region=temporal_region,
    )
    if temporal_pattern == 'hirds_v4':
        config = replace(config, temporal_durations_h=(config.duration_h,))
    if coastal_extension:
        result = prepare_national_rainfall(grid=grid, config=config, dt_s=dt_s, domain=domain, output=output)
    else:
        result = prepare_hirds_rainfall(
            grid=grid, config=config, dt_s=dt_s, land_geometry=domain.land_geometry
        )
    forcing = result.forcing
    details = dict(
        result.provenance.details,
        temporal_pattern=temporal_pattern,
        temporal_assumption=event['temporal_assumption'],
        areal_reduction_factor=1.0,
        areal_reduction_policy='No areal reduction applied; spatial HIRDS event depths retained',
    )
    if temporal_pattern == 'hirds_v4':
        shaped = hirds_temporal_forcing(
            reference_depth_m=details['reference_depth_m'],
            duration_h=config.duration_h,
            dt_s=dt_s,
            region=temporal_region,
        )
        forcing = replace(shaped, metadata=dict(forcing.metadata, **shaped.metadata))
        details.update(
            temporal_pattern_derivation='hirds_v4_equation_8',
            temporal_region=temporal_region,
            temporal_profile=shaped.metadata['temporal_profile'],
        )
    # Both choices retain exactly the same event-depth raster and rain mask.
    return replace(result, forcing=forcing, provenance=replace(result.provenance, details=details))


def extend_coastal_depth(*, depth, rain_active, coastal_band, dx, dy, maximum_distance_m):
    """Extend existing edge values only within a declared coastal support distance."""
    from scipy.ndimage import distance_transform_edt

    missing = rain_active & ~np.isfinite(depth)
    repaired = np.zeros(depth.shape, dtype=bool)
    maximum_used = 0.0
    if missing.any() and np.isfinite(depth).any():
        distances, indices = distance_transform_edt(
            ~np.isfinite(depth), sampling=(dy, dx), return_indices=True
        )
        repaired = missing & coastal_band & (distances <= maximum_distance_m)
        if repaired.any():
            depth = depth.copy()
            depth[repaired] = depth[tuple(axis[repaired] for axis in indices)]
            maximum_used = float(distances[repaired].max())
    return depth, repaired, maximum_used


def intersects_rainfall_grid(*, archive, member, grid, cache_directory):
    """Retain regional tiles covering any part of the active model bounds."""
    import rasterio
    from rasterio.warp import transform_bounds
    from floodfm_terrain.prep.hirds_rainfall import cached_hirds_raster

    try:
        source = rasterio.open(f'/vsizip/{archive.resolve().as_posix()}/{member}')
    except rasterio.errors.RasterioIOError:
        source = rasterio.open(
            cached_hirds_raster(archive=archive, member=member, cache_directory=cache_directory)
        )
    with source:
        if source.crs is None:
            raise ValueError(f'HIRDS candidate has no CRS: {archive}!{member}')
        rows, cols = np.nonzero(grid.mask)
        west, south, east, north = transform_bounds(
            src_crs=f'EPSG:{grid.epsg}',
            dst_crs=source.crs,
            left=grid.x_edges[cols.min()],
            bottom=grid.y_edges[rows.max() + 1],
            right=grid.x_edges[cols.max() + 1],
            top=grid.y_edges[rows.min()],
        )
        return (
            source.bounds.left < east
            and source.bounds.right > west
            and source.bounds.bottom < north
            and source.bounds.top > south
        )


def discover_regional_rasters(config, grid, *, groups):
    """Group matching regional sources behind the dependency's per-duration key."""
    from floodfm_terrain.prep.hirds_rainfall import _candidate_metadata, _safe_member, _RASTER_SUFFIXES

    archives = sorted(
        path
        for path in config.source_directory.rglob('*')
        if path.is_file() and path.suffix.lower() == '.zip'
    )
    if not archives:
        raise FileNotFoundError(f'no HIRDS raster ZIP archives under {config.source_directory}')
    found = {}
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as source:
                for item in source.infolist():
                    if not _safe_member(member=item.filename):
                        raise ValueError(f'unsafe ZIP member {item.filename!r} in {archive}')
                    if item.is_dir() or Path(item.filename).suffix.lower() not in _RASTER_SUFFIXES:
                        continue
                    duration = _candidate_metadata(archive=archive, member=item.filename, config=config)
                    if duration is not None:
                        found.setdefault(duration, []).append((archive, item.filename))
        except zipfile.BadZipFile as error:
            raise ValueError(f'corrupt HIRDS ZIP archive: {archive}') from error
    if config.duration_h not in found:
        raise FileNotFoundError(
            f'no HIRDS raster for {config.hirds_version}, ARI {config.ari_years:g}, '
            f'{config.duration_h:g} h, scenario {config.climate_scenario!r} under {config.source_directory}'
        )
    durations = (
        sorted(duration for duration in found if duration <= config.duration_h)
        if config.temporal_durations_h is None
        else sorted(set(config.temporal_durations_h) | {config.duration_h})
    )
    selected = {}
    for duration in durations:
        matches = [
            match
            for match in sorted(found.get(duration, []))
            if intersects_rainfall_grid(
                archive=match[0], member=match[1], grid=grid, cache_directory=config.cache_directory
            )
        ]
        if not matches:
            raise ValueError(f'HIRDS duration {duration:g} h has 0 matching rasters covering the model grid')
        # Keep the real archive/member identifier expected by the dependency;
        # the scoped resampler expands it to all of this duration's regions.
        selected[duration] = matches[0]
        groups[matches[0]] = matches
    return selected


def regional_mosaic_grid(*, path, grid):
    """Read only the catchment window plus interpolation support at source scale."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    with rasterio.open(path) as source:
        bounds = transform_bounds(
            src_crs=f'EPSG:{grid.epsg}',
            dst_crs=source.crs,
            left=grid.bounds[0],
            bottom=grid.bounds[1],
            right=grid.bounds[2],
            top=grid.bounds[3],
        )
        window = from_bounds(*bounds, transform=source.transform)
        # Two source pixels accommodate the configured interpolation kernel.
        left, top = int(np.floor(window.col_off)) - 2, int(np.floor(window.row_off)) - 2
        right = int(np.ceil(window.col_off + window.width)) + 2
        bottom = int(np.ceil(window.row_off + window.height)) + 2
        window = Window(col_off=left, row_off=top, width=right - left, height=bottom - top)
        return source.crs, source.window_transform(window=window), (bottom - top, right - left)


def read_regional_depth(*, archive, member, config, crs, transform, shape):
    """Align regional cells to a common source grid without blending NODATA edges."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from floodfm_terrain.prep.hirds_rainfall import cached_hirds_raster

    path = cached_hirds_raster(archive=archive, member=member, cache_directory=config.cache_directory)
    with rasterio.open(path) as source:
        tags = {**source.tags(), **source.tags(1)}
        declared_units = str(tags.get('units', tags.get('UNITTYPE', ''))).strip().lower()
        if declared_units and declared_units not in {
            'mm',
            'millimetres',
            'millimeters',
            'm',
            'metres',
            'meters',
        }:
            raise ValueError(f'unsupported HIRDS raster depth units {declared_units!r}: {archive}!{member}')
        units = declared_units or config.source_units
        factor = 0.001 if units.startswith('mm') or units.startswith('milli') else 1.0
        with WarpedVRT(
            source,
            crs=crs,
            transform=transform,
            width=shape[1],
            height=shape[0],
            dtype='float32',
            nodata=np.nan,
            resampling=Resampling.nearest,
        ) as window:
            depth = window.read(1, masked=True).astype(np.float32).filled(np.nan) * factor
        details = dict(
            archive=str(archive.resolve()),
            member=member,
            cache_path=str(path),
            source_crs=str(source.crs),
            source_bounds=list(source.bounds),
            source_nodata=source.nodata,
            source_transform=list(source.transform),
            source_units=units,
            units_source='raster_tag' if declared_units else 'configuration',
        )
    return depth, details


def regional_resample(grid, config, archive, member, *, original, groups):
    """Join regional cells before interpolating the combined rainfall surface."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from floodfm_terrain.prep.hirds_rainfall import cached_hirds_raster

    matches = groups[(archive, member)]
    if len(matches) == 1:
        return original(grid=grid, config=config, archive=archive, member=member)
    path = cached_hirds_raster(archive=archive, member=member, cache_directory=config.cache_directory)
    crs, transform, shape = regional_mosaic_grid(path=path, grid=grid)
    mosaic = np.full(shape, np.nan, dtype=np.float32)
    sources = []
    overlap_cells = 0
    maximum_difference = 0.0
    for source_archive, source_member in matches:
        depth, details = read_regional_depth(
            archive=source_archive,
            member=source_member,
            config=config,
            crs=crs,
            transform=transform,
            shape=shape,
        )
        finite = np.isfinite(depth)
        existing = np.isfinite(mosaic)
        overlap = finite & existing
        if overlap.any():
            overlap_cells += int(overlap.sum())
            maximum_difference = max(
                maximum_difference, float(np.max(np.abs(depth[overlap] - mosaic[overlap])))
            )
        take = finite & ~existing
        mosaic[take] = depth[take]
        sources.append(dict(details, contributed_source_cells=int(take.sum())))
    destination = np.full(grid.mask.shape, np.nan, dtype=np.float32)
    reproject(
        source=mosaic,
        destination=destination,
        src_crs=crs,
        src_transform=transform,
        src_nodata=np.nan,
        dst_crs=f'EPSG:{grid.epsg}',
        dst_transform=grid.transform,
        dst_nodata=np.nan,
        resampling=Resampling[config.resampling_method],
    )
    # Top-level source fields remain compatible with existing provenance readers.
    primary = next((record for record in sources if record['contributed_source_cells']), sources[0])
    details = dict(
        primary,
        regional_mosaic=dict(
            method='Nearest alignment to first regional source grid; first finite depth in sorted archive/member order; then model-grid resampling',
            sources=sources,
            crs=str(crs),
            transform=list(transform),
            shape=list(shape),
            overlap_source_cell_comparisons=overlap_cells,
            maximum_overlap_difference_m=maximum_difference,
        ),
    )
    return destination, details


def source_pixel_support_m(*, grid, path):
    """Measure half a source-pixel diagonal in the model CRS."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(path) as source:
        # Legacy HIRDS WKT is not equality-identical to current EPSG:2193.
        to_source = Transformer.from_crs(grid.epsg, source.crs, always_xy=True)
        to_model = Transformer.from_crs(source.crs, grid.epsg, always_xy=True)
        cx, cy = to_source.transform(
            (grid.bounds[0] + grid.bounds[2]) / 2, (grid.bounds[1] + grid.bounds[3]) / 2
        )
        left, bottom = to_model.transform(cx - source.res[0] / 2, cy - source.res[1] / 2)
        right, top = to_model.transform(cx + source.res[0] / 2, cy + source.res[1] / 2)
        limit = float(np.hypot(right - left, top - bottom) / 2.0)
        if not np.isfinite(limit) or limit <= 0.0:
            raise ValueError('Cannot resolve the HIRDS pixel support distance in the model CRS')
    return limit


def coastal_resample(
    grid, config, archive, member, *, original, land_geometry, window_bounds, repaired_union
):
    from rasterio.features import rasterize
    from shapely.geometry import box

    depth, details = original(grid=grid, config=config, archive=archive, member=member)
    land = rasterize(
        [(land_geometry, 1)], out_shape=grid.mask.shape, transform=grid.transform, dtype='uint8'
    ).astype(bool)
    rain_active = grid.mask & land
    if not (rain_active & ~np.isfinite(depth)).any():
        return depth, details
    sources = details.get('regional_mosaic', {}).get('sources', [details])
    # Fill coastal gaps only after all regions have supplied their real data.
    # Use the smallest contributing pixel support if source resolutions differ.
    limits = [
        source_pixel_support_m(grid=grid, path=record['cache_path'])
        for record in sources
        if record.get('contributed_source_cells', 1)
    ]
    if not limits:
        return depth, details
    limit = min(limits)
    shoreline = land_geometry.boundary
    if window_bounds is not None:
        # Clipped routing-window edges are not coastlines.
        shoreline = shoreline.difference(box(*window_bounds).boundary.buffer(max(grid.dx, grid.dy) * 2))
    shoreline = shoreline.intersection(box(*grid.bounds).buffer(limit))
    if shoreline.is_empty:
        return depth, details
    band = rasterize(
        [(shoreline.buffer(limit), 1)], out_shape=grid.mask.shape, transform=grid.transform, dtype='uint8'
    ).astype(bool)
    depth, repaired, used = extend_coastal_depth(
        depth=depth,
        rain_active=rain_active,
        coastal_band=band,
        dx=grid.dx,
        dy=grid.dy,
        maximum_distance_m=limit,
    )
    repaired_union |= repaired
    details['coastal_gap_extension'] = dict(
        method='Nearest finite resampled HIRDS depth; coastal fringe only',
        filled_active_cells=int(repaired.sum()),
        maximum_extension_m=used,
        distance_limit_m=limit,
        assumption='Coarse raster coastal mask excludes terrestrial fringe; extend adjacent rainfall within half a source-pixel diagonal',
        remaining_missing_active_cells=int((rain_active & ~np.isfinite(depth)).sum()),
    )
    return depth, details


def prepare_national_rainfall(*, grid, config, dt_s, domain, output):
    """Mosaic regions while retaining dependency coverage and volume checks."""
    from floodfm_terrain.prep.hirds_rainfall import prepare_hirds_rainfall

    original = prepare_hirds_rainfall
    repaired = np.zeros(grid.mask.shape, dtype=bool)
    groups = {}
    namespace = dict(original.__globals__)
    namespace['discover_hirds_rasters'] = partial(discover_regional_rasters, groups=groups)
    resample = partial(regional_resample, original=namespace['_resample_depth'], groups=groups)
    if domain.land_geometry is not None:
        resample = partial(
            coastal_resample,
            original=resample,
            land_geometry=domain.land_geometry,
            window_bounds=domain.window_bounds,
            repaired_union=repaired,
        )
    namespace['_resample_depth'] = resample
    function = FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
    function.__kwdefaults__ = original.__kwdefaults__
    result = function(grid=grid, config=config, dt_s=dt_s, land_geometry=domain.land_geometry)
    if repaired.any():
        import rasterio

        path = output / 'rainfall_qa/coastal_gap_extension.tif'
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            'w',
            driver='GTiff',
            height=grid.nrow,
            width=grid.ncol,
            count=1,
            dtype='uint8',
            crs=f'EPSG:{grid.epsg}',
            transform=grid.transform,
            compress='deflate',
        ) as target:
            target.write(repaired.astype('uint8'), 1)
            target.update_tags(
                description='HIRDS coastal NODATA cells extended from nearby valid rainfall; union across selected durations'
            )
    return result
