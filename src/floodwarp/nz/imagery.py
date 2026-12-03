"""Display cached LINZ imagery using the saved FloodWarp grid."""

import hashlib
import json
from pathlib import Path

import numpy as np

from floodwarp.nz.manifest import write_document


def viewer_aerial(*, output, root, resolution):
    """Prepare viewer colours from locally cached imagery only; no network/GPU work."""
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from floodwarp.viewer_data import write_binary, relative_record

    root = Path(root)
    output = Path(output)
    manifest = json.loads((output / 'viewer/data/manifest.json').read_text())
    if manifest.get('crs') != 'EPSG:2193':
        return dict(
            available=False, message='The local LINZ mosaic supports NZTM2000 / EPSG:2193 model grids.'
        )
    grid = manifest['grid']
    rows, cols = grid['shape']
    matrix = grid.get('transform')
    if matrix is None:
        return dict(available=False, message='The saved viewer has no georeferenced grid transform.')
    transform = Affine(*matrix[:6])
    bounds = (transform.c, transform.f - rows * grid['dy'], transform.c + cols * grid['dx'], transform.f)
    size = 5000 if resolution == 5.0 else 1000
    tiles = []
    for west in range(int(np.floor(bounds[0] / size) * size), int(np.ceil(bounds[2] / size) * size), size):
        for south in range(
            int(np.floor(bounds[1] / size) * size), int(np.ceil(bounds[3] / size) * size), size
        ):
            path = root / f'{resolution:g}m' / f'{west}_{south}.tif'
            marker = path.with_suffix('.json')
            if path.is_file() and marker.is_file():
                tiles.append((path, json.loads(marker.read_text())))
    if not tiles:
        progress = root / 'progress.json'
        state = json.loads(progress.read_text()) if progress.is_file() else {}
        return dict(
            available=False,
            message='Local LINZ aerial imagery is not cached for this model yet. National download: '
            + str(state.get('phase', state.get('state', 'not started')))
            + '. Use Load / refresh local aerials later.',
        )
    identity = hashlib.sha256(
        json.dumps(
            dict(resolution=resolution, tiles=[str(p) + d['sha256'] for p, d in tiles]), sort_keys=True
        ).encode()
    ).hexdigest()
    metadata_path = output / 'viewer/data/aerial.json'
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text())
        if previous.get('cache_identity') == identity:
            return dict(available=True, metadata=previous)
    rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
    covered = np.zeros((rows, cols), dtype=bool)
    sources = []
    for path, record in tiles:
        with rasterio.open(path) as source:
            with WarpedVRT(
                source,
                crs='EPSG:2193',
                transform=transform,
                width=cols,
                height=rows,
                resampling=Resampling.average,
            ) as vrt:
                values = vrt.read([1, 2, 3, 4])
        valid = values[3] > 0
        rgb[valid] = np.moveaxis(values[:3], 0, -1)[valid]
        covered |= valid
        sources.extend(record['sources'])
    if not covered.any():
        return dict(
            available=False,
            message='Local aerial tiles have no valid coverage over this model; hillshade remains available.',
        )
    payload = rgb[::-1].copy().tobytes() + covered[::-1].astype(np.uint8).tobytes()
    resource = relative_record(
        record=write_binary(path=output / 'viewer/data/aerial.bin.gz', payload=payload, compression_level=1),
        output=output / 'viewer',
    )
    collections = sorted({source['collection_url'] for source in sources})
    credits = []
    for url in collections:
        collection_path = root / 'metadata' / (hashlib.sha256(url.encode()).hexdigest() + '.json')
        if collection_path.is_file():
            collection = json.loads(collection_path.read_text())
            credits.append(
                dict(
                    title=collection['title'],
                    license=collection.get('license'),
                    providers=collection.get('providers', []),
                    url=url,
                )
            )
    names = sorted({provider['name'] for c in credits for provider in c['providers']})
    satellite = any(s['kind'] == 'satellite fallback' for s in sources)
    with np.load(output / 'viewer/native/terrain.npz', allow_pickle=False) as native:
        active = native['active'][::-1]
    coverage = float((covered & active).sum() / active.sum())
    metadata = dict(
        title=f'Local LINZ {resolution:g} m imagery cache',
        resource=resource,
        cache_identity=identity,
        attribution='Imagery: '
        + ', '.join(names)
        + '; distributed by Toitū Te Whenua LINZ; CC BY 4.0.'
        + (' Includes separately identified satellite fallback.' if satellite else ''),
        active_domain_coverage_fraction=coverage,
        collections=credits,
        sources=sources,
        cache_resolution_m=resolution,
        display_resolution_m=grid['dx'],
        array_row_order='south_to_north',
        source_note='Latest-capture aerial priority from the saved LINZ STAC snapshot. Remaining gaps retain hillshade. Imagery is display only.',
    )
    write_document(path=metadata_path, document=metadata)
    return dict(available=True, metadata=metadata)


def local_aerial(*, session, tiles, resolution):
    if resolution not in (1.0, 5.0):
        raise ValueError('Choose 1 m or 5 m for local aerial coverage')
    if not (session / 'viewer/native/terrain.npz').is_file():
        raise ValueError('This 3D view has no retained native terrain mask for imagery coverage')
    return viewer_aerial(output=session, root=tiles, resolution=resolution)
