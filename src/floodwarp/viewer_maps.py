"""Georeference streamed map textures without changing saved hydraulic data."""
from pathlib import Path
import hashlib
import json
import numpy as np
from floodwarp.viewer_data import relative_record, write_binary


def map_coordinates(*, grid, crs, row_order):
    """Return local Mercator UVs in the exact order of the terrain vertices."""
    from affine import Affine
    from pyproj import Transformer
    rows, cols = grid['shape']
    transform = Affine(*grid['transform'][:6])
    if row_order not in ('south_to_north', 'north_to_south'):
        raise ValueError('Saved terrain has no supported array row order')
    row = np.arange(rows, dtype=np.float64)+.5
    if row_order == 'south_to_north':
        row = rows-row
    col = np.arange(cols, dtype=np.float64)+.5
    x = transform.c+transform.a*col[None, :]+transform.b*row[:, None]
    y = transform.f+transform.d*col[None, :]+transform.e*row[:, None]
    converter = Transformer.from_crs(crs_from=crs, crs_to='EPSG:3857', always_xy=True)
    east, north = converter.transform(xx=x, yy=y, errcheck=True)
    bounds = [float(east.min()), float(north.min()), float(east.max()), float(north.max())]
    if not np.isfinite(bounds).all() or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError('Saved terrain has no usable map extent')
    # Local normalisation retains sub-cell precision for NZ's large eastings.
    uv = np.stack(((east-bounds[0])/(bounds[2]-bounds[0]),
                   (north-bounds[1])/(bounds[3]-bounds[1])), axis=-1).astype('<f4')
    return uv, bounds


def viewer_map_coordinates(*, output: Path):
    """Cache only derived UVs; the browser requests visible map tiles directly."""
    root = output/'viewer'
    manifest = json.loads((root/'data/manifest.json').read_text())
    grid = dict(manifest['grid'])
    if min(grid['shape']) < 2 or not grid.get('transform') or manifest.get('crs') in (None, 'Local model grid'):
        return dict(available=False, message='OpenStreetMap needs a saved terrain CRS and map coordinates. Hillshade remains available.')
    identity = hashlib.sha256(json.dumps(dict(schema=1, grid=grid, crs=manifest['crs'],
        row_order=manifest.get('array_row_order')), sort_keys=True).encode()).hexdigest()
    metadata_path = root/'data/map-coordinates.json'
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get('identity') == identity and (root/metadata['resource']['path']).is_file():
            return dict(available=True, metadata=metadata)
    uv, bounds = map_coordinates(grid=grid, crs=manifest['crs'], row_order=manifest.get('array_row_order'))
    resource = relative_record(record=write_binary(path=root/'data'/f'map-coordinates-{identity[:16]}.bin.gz',
        payload=uv.tobytes(), compression_level=1), output=root)
    metadata = dict(identity=identity, resource=resource, bounds_mercator=bounds,
        array_row_order=manifest['array_row_order'], shape=list(uv.shape),
        attribution='© OpenStreetMap contributors', attribution_url='https://www.openstreetmap.org/copyright')
    from floodwarp.ui_runner import write_json
    write_json(path=metadata_path, value=metadata)
    return dict(available=True, metadata=metadata)
