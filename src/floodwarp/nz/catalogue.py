"""Spatially indexed, aligned extraction from compressed portable terrain tiles."""

import numpy as np
from pathlib import Path
from floodwarp.nz.manifest import resolve_asset


def tile_candidates(*, root: Path, manifest: dict, bounds: tuple) -> list:
    from shapely.geometry import box
    from shapely.strtree import STRtree

    records = [record for record in manifest['assets'] if record['role'] == 'terrain']
    stored = [record for record in manifest['assets'] if record['role'] == 'spatial_index']
    if stored:
        import sqlite3

        path = resolve_asset(root=root, relative=stored[0]['path'])
        with sqlite3.connect(database=path.as_uri() + '?mode=ro', uri=True) as connection:
            matches = connection.execute(
                'SELECT path FROM tiles JOIN tile_bounds USING(id) WHERE west<? AND east>? AND south<? AND north>?',
                (bounds[2], bounds[0], bounds[3], bounds[1]),
            ).fetchall()
        names = {row[0] for row in matches}
        return [record for record in records if record['path'] in names]
    index = STRtree(geoms=[box(*record['bounds']) for record in records])
    indices = index.query(geometry=box(*bounds), predicate='intersects')
    return [records[int(index)] for index in indices]


def extract_window(*, root: Path, manifest: dict, bounds: tuple, active: np.ndarray) -> np.ndarray:
    import rasterio
    from rasterio.windows import from_bounds

    resolution = float(manifest['resolution_m'])
    west, south, east, north = bounds
    shape = (round((north - south) / resolution), round((east - west) / resolution))
    if active.shape != shape:
        raise ValueError('Active domain and requested window differ')
    result = np.full(shape=shape, fill_value=np.nan, dtype=np.float32)
    for record in tile_candidates(root=root, manifest=manifest, bounds=bounds):
        with rasterio.open(resolve_asset(root=root, relative=record['path'])) as source:
            if source.crs.to_epsg() != manifest['epsg'] or source.res != (resolution, resolution):
                raise ValueError('Terrain tile CRS/resolution mismatch')
            if source.transform.b != 0 or source.transform.d != 0 or source.transform.e >= 0:
                raise ValueError('Terrain tiles must be unrotated and north-first')
            left, bottom = max(west, source.bounds.left), max(south, source.bounds.bottom)
            right, top = min(east, source.bounds.right), min(north, source.bounds.top)
            if right <= left or top <= bottom:
                continue
            offsets = np.array(
                [
                    (left - west) / resolution,
                    (north - top) / resolution,
                    (left - source.bounds.left) / resolution,
                    (source.bounds.top - top) / resolution,
                ]
            )
            if not np.allclose(offsets, np.rint(offsets), rtol=0, atol=1e-8):
                raise ValueError('Terrain and model lattices are misaligned')
            values = source.read(
                1,
                window=from_bounds(
                    left=left, bottom=bottom, right=right, top=top, transform=source.transform
                ),
                masked=True,
            ).filled(np.nan)
            col, row = np.rint(offsets[:2]).astype(int)
            target = result[row : row + values.shape[0], col : col + values.shape[1]]
            both = np.isfinite(target) & np.isfinite(values)
            if np.any(target[both] != values[both]):
                raise ValueError('Conflicting terrain tile overlap')
            np.copyto(dst=target, src=values, where=np.isfinite(values))
    if np.any(active & ~np.isfinite(result)):
        raise ValueError(
            f'Terrain coverage missing at {np.count_nonzero(active & ~np.isfinite(result))} active cells'
        )
    return result
