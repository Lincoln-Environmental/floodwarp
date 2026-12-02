"""Read-only browser access to completed local FloodWarp runs."""
import csv
import json
import math
import os
from pathlib import Path
import secrets

from floodwarp.ui_maps import domain_footprint, map_overlay
from floodwarp.inputs import read_terrain


PRODUCTS = (
    'maximum_depth.tif', 'final_depth.tif', 'terrain.tif', 'water_balance.csv',
    'boundary_flow.csv', 'checkpoint.npz', 'run_config.json', 'diagnostics.json',
    'maximum_depth.png', 'run.log', 'map.json', 'maximum_map.png', 'final_map.png',
    'terrain_map.png', 'metrics.json', 'runtime.csv', 'preparation.json',
)


def read_document(*, path):
    if path.is_file():
        with path.open(encoding='utf-8') as stream:
            return json.load(fp=stream)
    return {}


def run_product(*, directory, name):
    if name not in PRODUCTS:
        raise ValueError('Unknown run product')
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Saved product unavailable: {name}')
    return path


def saved_status(*, directory):
    if not directory.is_dir():
        raise ValueError('Choose an existing completed FloodWarp run directory')
    status = read_document(path=directory / 'status.json')
    if status and status.get('state') != 'completed':
        raise ValueError('Choose a completed FloodWarp run')
    if not status:
        archived = (directory / 'run_config.json').is_file() and any(
            (directory / name).is_file() for name in ('maximum_depth.tif', 'final_depth.tif'))
        if not archived:
            raise ValueError('This directory has no completed FloodWarp run record')
    return status


def saved_record(*, directory):
    record = read_document(path=directory / 'run_config.json')
    if not record:
        record = read_document(path=directory / 'request.json')
    return record


def result_summary(*, directory, status, record):
    config = record.get('config', {})
    resolved = record.get('resolved', {})
    numerical = record.get('numerical', {})
    method = numerical.get('solver_method') or resolved.get('solver') or config.get('solver_method')
    if method is None and config:
        method = 'fv1'
    duration = record.get('actual_final_time_s')
    if duration is None:
        duration = status.get('time_s', resolved.get('duration_s', config.get('duration_s')))
    return dict(directory=str(directory), name=directory.name, solver_method=method, duration_s=duration,
                elapsed_s=status.get('elapsed_s'), active_cells=resolved.get('active_cells'),
                numerical=numerical)


def read_columns(*, path, columns):
    if not path.is_file() or path.is_symlink():
        return {}
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(f=stream)
        available = [name for name in columns if name in (reader.fieldnames or ())]
        data = {name: [] for name in available}
        for row in reader:
            for name in available:
                value = row[name]
                number = float(value) if value else None
                data[name].append(number if number is not None and math.isfinite(number) else None)
    return data


def depth_terrain(*, path, config):
    import rasterio

    with rasterio.open(fp=path) as source:
        datum = source.tags().get('vertical_datum') or config.get('vertical_datum') or 'local'
    return read_terrain(path=path, vertical_datum=datum)


def saved_terrain_path(*, directory, record):
    stored = directory / 'terrain.tif'
    if stored.is_file() and not stored.is_symlink():
        return stored
    source = record.get('config', {}).get('dem')
    if source:
        path = Path(source).expanduser()
        path = path if path.is_absolute() else directory / path
        if path.is_file():
            return path
    return None


def depth_product(*, directory):
    for name in ('maximum_depth.tif', 'final_depth.tif'):
        path = directory / name
        if path.is_file() and not path.is_symlink():
            return path
    return None


def saved_footprint(*, directory, maps):
    if maps.get('domain'):
        return maps['domain']
    path = depth_product(directory=directory)
    if path is None:
        return None
    from affine import Affine
    import rasterio

    with rasterio.open(fp=path) as source:
        ratio = max(1, math.ceil(max(source.shape) / 768))
        height = math.ceil(source.height / ratio)
        width = math.ceil(source.width / ratio)
        transform = source.transform @ Affine.scale(source.width / width, source.height / height)
        active = source.read_masks(1, out_shape=(height, width)) > 0
        return domain_footprint(active=active, transform=transform, crs=source.crs)


def saved_maps(*, directory, record):
    config = record.get('config', {})
    maps = read_document(path=directory / 'map.json')
    terrain_path = saved_terrain_path(directory=directory, record=record)
    for key, path in (('terrain', terrain_path), ('maximum', directory / 'maximum_depth.tif'),
                      ('final', directory / 'final_depth.tif')):
        existing = maps.get(key)
        if existing and existing.get('file') in PRODUCTS and (directory / existing['file']).is_file():
            continue
        maps.pop(key, None)
        if path is not None and path.is_file():
            raster = depth_terrain(path=path, config=config)
            label = 'Terrain elevation (m)' if key == 'terrain' else key.title() + ' water depth (m)'
            maps[key] = map_overlay(terrain=raster, values=raster.elevation, label=label, water=key != 'terrain')
    return {key: maps[key] for key in ('terrain', 'maximum', 'final', 'boundaries') if key in maps}


def inspect_saved_run(*, directory):
    status = saved_status(directory=directory)
    record = saved_record(directory=directory)
    return dict(
        summary=result_summary(directory=directory, status=status, record=record),
        maps=saved_maps(directory=directory, record=record),
        files=[name for name in PRODUCTS if (directory / name).is_file() and not (directory / name).is_symlink()],
        hydrograph=read_columns(path=directory / 'boundary_flow.csv', columns=(
            'time_s', 'aggregate_boundary_outflow_m3_s', 'aggregate_boundary_inflow_m3_s')),
        balance=read_columns(path=directory / 'water_balance.csv', columns=(
            'time_s', 'storage_m3', 'residual_m3', 'rain', 'infiltration', 'boundary_inflow', 'boundary_outflow')),
        runtime=read_document(path=directory / 'metrics.json') or status.get('metrics', {}),
        runtime_series=read_columns(path=directory / 'runtime.csv', columns=(
            'time_s', 'accepted_steps', 'hydraulic_seconds_cumulative', 'dt_min_s', 'dt_mean_s', 'dt_max_s')),
        inundation_available=(directory / 'maximum_depth.tif').is_file(),
    )


def inundation_result(*, directory, threshold_m):
    import numpy as np

    if not math.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('Enter a finite positive inundation threshold')
    config = saved_record(directory=directory).get('config', {})
    terrain = depth_terrain(path=run_product(directory=directory, name='maximum_depth.tif'), config=config)
    extent = terrain.active & (terrain.elevation >= threshold_m)
    cells = int(np.count_nonzero(extent))
    overlay = map_overlay(terrain=terrain, values=extent.astype(float), water=True,
                          label=f'Maximum water depth ≥ {threshold_m:g} m')
    return dict(overlay=overlay, cells=cells, area_m2=cells * terrain.dx * terrain.dy)


def completed_time(feature):
    return feature['properties']['modified']


def completed_runs(*, parent, limit=500, directory_limit=4000, max_depth=6):
    if not parent.is_dir():
        raise ValueError('Choose an existing results parent')
    features = []
    skipped = 0
    visited = 0
    for name, children, files in os.walk(top=parent, followlinks=False):
        directory = Path(name)
        visited += 1
        if visited > directory_limit:
            break
        children[:] = sorted(child for child in children if not child.startswith('.'))
        if len(directory.relative_to(parent).parts) >= max_depth:
            children.clear()
        if not {'maximum_depth.tif', 'final_depth.tif', 'map.json'}.intersection(files):
            continue
        try:
            status = saved_status(directory=directory)
            record = saved_record(directory=directory)
            geometry = saved_footprint(directory=directory, maps=read_document(path=directory / 'map.json'))
            if geometry is None:
                continue
            properties = result_summary(directory=directory, status=status, record=record)
            properties['modified'] = directory.stat().st_mtime
            features.append(dict(type='Feature', geometry=geometry, properties=properties))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            skipped += 1
    features.sort(key=completed_time, reverse=True)
    return dict(type='FeatureCollection', features=features[:limit], skipped=skipped,
                limited=visited > directory_limit or len(features) > limit)


class SavedRuns:
    def __init__(self):
        self.directories = {}

    def open(self, *, directory):
        path = Path(directory).expanduser().resolve()
        result = inspect_saved_run(directory=path)
        identifier = secrets.token_urlsafe(18)
        self.directories[identifier] = path
        return dict(result, id=identifier)

    def directory(self, *, identifier):
        if identifier not in self.directories:
            raise ValueError('Open the saved run again')
        return self.directories[identifier]
