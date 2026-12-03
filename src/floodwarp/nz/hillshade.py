"""Display-only hillshade and elevation samples from Quick Model terrain."""

from functools import lru_cache
from io import BytesIO
from math import floor, isfinite
from pathlib import Path
from threading import RLock
import hashlib
import json
import numpy as np

NETCDF_LOCK = RLock()
_ELEVATION_WINDOW_CELLS = 32


@lru_cache(maxsize=16)
def _elevation_manifest(*, root: Path, manifest_stamp: int) -> dict:
    from floodwarp.nz.manifest import load_manifest

    return load_manifest(root=root, verify_checksums=False)


@lru_cache(maxsize=64)
def _elevation_window(
    *, root: Path, resolution: float, bounds: tuple, stamp: int, portable: bool
) -> np.ndarray:
    if portable:
        from floodwarp.nz.catalogue import extract_window

        manifest = _elevation_manifest(root=root, manifest_stamp=stamp)
        shape = (_ELEVATION_WINDOW_CELLS, _ELEVATION_WINDOW_CELLS)
        return extract_window(root=root, manifest=manifest, bounds=bounds, active=np.zeros(shape, dtype=bool))

    from floodwarp.nz.routing_terrain import RoutingTerrainStore, routing_dem_path

    source = routing_dem_path(root=root, resolution_m=resolution)
    with RoutingTerrainStore(path=source, resolution_m=resolution) as store:
        return store.read_window(bounds=bounds).elevation


def elevation_at(*, root: Path, resolution: float, longitude: float, latitude: float) -> dict:
    """Sample the DEM cell containing the point and report missing coverage explicitly."""
    from pyproj import Transformer
    from floodwarp.nz.routing_terrain import routing_dem_path

    if not (-180.0 <= longitude <= 180.0 and -90.0 <= latitude <= 90.0):
        raise ValueError('Invalid elevation lookup coordinates')
    manifest_path = root / 'manifest.json'
    portable = manifest_path.is_file()
    if portable:
        stamp = manifest_path.stat().st_mtime_ns
        manifest = _elevation_manifest(root=root, manifest_stamp=stamp)
        resolution = float(manifest['resolution_m'])
        epsg = manifest['epsg']
        origin_x, origin_y = manifest['terrain_bounds'][:2]
    else:
        stamp = routing_dem_path(root=root, resolution_m=resolution).stat().st_mtime_ns
        epsg, origin_x, origin_y = 2193, 0.0, 0.0

    response = dict(elevation_m=None, resolution_m=resolution)
    projection = Transformer.from_crs(crs_from=4326, crs_to=epsg, always_xy=True)
    x, y = projection.transform(xx=longitude, yy=latitude)
    if not (isfinite(x) and isfinite(y)):
        return response
    window_col, local_col = divmod(floor((x - origin_x) / resolution), _ELEVATION_WINDOW_CELLS)
    window_row, local_row = divmod(floor((y - origin_y) / resolution), _ELEVATION_WINDOW_CELLS)
    span = _ELEVATION_WINDOW_CELLS * resolution
    west, south = origin_x + window_col * span, origin_y + window_row * span
    bounds = (west, south, west + span, south + span)
    with NETCDF_LOCK:
        cells = _elevation_window(
            root=root, resolution=resolution, bounds=bounds, stamp=stamp, portable=portable
        )
    value = cells[_ELEVATION_WINDOW_CELLS - 1 - local_row, local_col]
    if isfinite(value):
        response['elevation_m'] = float(value)
    return response


def hillshade_tile(*, root, cache_root, resolution, z, x, y):
    from affine import Affine
    from matplotlib.colors import LightSource
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from scipy.ndimage import distance_transform_edt
    from floodwarp.nz.routing_terrain import RoutingTerrainStore

    if resolution not in (8.0, 10.0) or not 14 <= z <= 22 or not (0 <= x < 2**z and 0 <= y < 2**z):
        raise ValueError('Hillshade requires a supported DEM and close map zoom')
    half = 20037508.342789244
    span = 2 * half / (2**z)
    west = -half + x * span
    north = half - y * span
    mercator = (west, north - span, west + span, north)
    bounds = transform_bounds('EPSG:3857', 'EPSG:2193', *mercator, densify_pts=21)
    if not np.isfinite(bounds).all():
        raise ValueError('Hillshade tile is outside the supported NZ projection')
    bounds = (
        float(np.floor(bounds[0] / resolution) * resolution - 2 * resolution),
        float(np.floor(bounds[1] / resolution) * resolution - 2 * resolution),
        float(np.ceil(bounds[2] / resolution) * resolution + 2 * resolution),
        float(np.ceil(bounds[3] / resolution) * resolution + 2 * resolution),
    )
    rows, cols = round((bounds[3] - bounds[1]) / resolution), round((bounds[2] - bounds[0]) / resolution)
    if rows * cols > 500000:
        raise ValueError('Zoom closer to display local DEM hillshade')
    # NetCDF/HDF5 reads are serialised within the web process. No hydraulic
    # workers or CUDA contexts are created to draw these map tiles.
    with NETCDF_LOCK:
        store = RoutingTerrainStore(Path(root) / 'merged_8m_dem_scaled.nc', resolution_m=resolution)
        stat = store.path.stat()
        identity = dict(
            version=1,
            path=str(store.path.resolve()),
            bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            resolution=resolution,
        )
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = cache_root / key / str(z) / str(x) / f'{y}.png'
        if cache.is_file():
            return cache.read_bytes()
        with store:
            elevation = store.read_window(bounds).elevation
    valid = np.isfinite(elevation)
    destination = np.full((256, 256), np.nan, dtype=np.float32)
    if valid.any():
        if not valid.all():
            nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            filled = elevation[tuple(nearest)]
        else:
            filled = elevation
        shade = (
            LightSource(azdeg=315.0, altdeg=45.0)
            .hillshade(filled, vert_exag=1.0, dx=resolution, dy=resolution)
            .astype(np.float32)
        )
        shade[~valid] = np.nan
        reproject(
            source=shade,
            destination=destination,
            src_transform=Affine(resolution, 0, bounds[0], 0, -resolution, bounds[3]),
            src_crs='EPSG:2193',
            src_nodata=np.nan,
            dst_transform=Affine(span / 256, 0, west, 0, -span / 256, north),
            dst_crs='EPSG:3857',
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    present = np.isfinite(destination)
    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    gray = np.rint(np.clip(np.nan_to_num(destination), 0, 1) * 255).astype(np.uint8)
    rgba[:, :, :3] = gray[:, :, None]
    rgba[:, :, 3] = present.astype(np.uint8) * 255
    stream = BytesIO()
    Image.fromarray(rgba).save(stream, format='PNG')
    payload = stream.getvalue()
    cache.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix='.png', delete=False) as output:
        output.write(payload)
        temporary = Path(output.name)
    temporary.replace(cache)
    return payload
