"""Shared binary display format used by FloodWarp's existing 3D viewer."""
from pathlib import Path
import gzip
import hashlib
import os
import numpy as np


def file_hash(*, path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter_read(stream):
            digest.update(chunk)
    return digest.hexdigest()


def iter_read(stream):
    while True:
        chunk=stream.read(1024*1024)
        if not chunk:
            return
        yield chunk


def write_binary(*, path, payload, compression_level):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream,
                           compresslevel=compression_level, mtime=0) as compressed:
            compressed.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(target=path)
    return dict(path=str(path), raw_bytes=len(payload), bytes=path.stat().st_size,
        raw_sha256=hashlib.sha256(payload).hexdigest(), sha256=file_hash(path=path))


def terrain_payload(*, dem, valid, active, grid):
    from matplotlib.colors import LightSource, LinearSegmentedColormap

    ny, nx = dem.shape
    x, north = np.meshgrid((np.arange(nx) + .5) * grid['dx'],
                          (np.arange(ny) + .5) * grid['dy'])
    positions = np.column_stack((x.ravel() - nx * grid['dx'] / 2.,
        np.where(valid, dem, 0.).ravel(), ny * grid['dy'] / 2. - north.ravel())).astype('<f4')
    cmap = LinearSegmentedColormap.from_list(name='terrain',
        colors=['#354d3b', '#71805b', '#a5a179', '#b5aa89', '#cec7b2'])
    filled = np.where(valid, dem, np.median(dem[valid]))
    if min(ny, nx) <= 1:
        scale = float(np.ptp(filled))
        colours = cmap((filled - filled.min()) / (scale or 1.0))
    else:
        colours = LightSource(azdeg=315., altdeg=45.).shade(data=filled, cmap=cmap,
            vert_exag=1., dx=grid['dx'], dy=grid['dy'], blend_mode='soft')
    rgb = np.round(colours[..., :3] * 255.).astype(np.uint8)
    payload = (positions.tobytes() + rgb.tobytes() + valid.astype(np.uint8).tobytes() +
               active.astype(np.uint8).tobytes())
    maximum_error = float(np.max(np.abs(positions[:, 1][valid.ravel()].astype(np.float64) - dem[valid])))
    return payload, maximum_error


def depth_payload(*, depth, active, wet_threshold):
    if depth.shape != active.shape or not np.isfinite(depth).all() or np.any(depth < 0.) or np.any(depth[~active] != 0.):
        raise ValueError('Invalid source depth')
    display = depth.astype('<f4')
    # Classify the native FP64 values, not their rounded browser display values.
    wet = ((depth >= wet_threshold) & active).astype(np.uint8)
    error = float(np.max(np.abs(display.astype(np.float64) - depth)))
    return display.tobytes() + wet.tobytes(), error, int(wet.sum())


def relative_record(*, record, output):
    return dict(record, path=str(Path(record['path']).relative_to(output)))
