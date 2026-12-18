"""Read-only browser access to completed local FloodWarp runs."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
from zipfile import BadZipFile

import numpy as np

from floodwarp.ui_maps import domain_footprint, map_overlay
from floodwarp.inputs import read_terrain, terrain_from_array, with_active_mask


PRODUCTS = (
    'maximum_depth.tif', 'final_depth.tif', 'terrain.tif', 'water_balance.csv',
    'boundary_flow.csv', 'checkpoint.npz', 'run_config.json', 'diagnostics.json',
    'maximum_depth.png', 'run.log', 'map.json', 'maximum_map.png', 'final_map.png',
    'terrain_map.png', 'metrics.json', 'runtime.csv', 'preparation.json', 'culvert_diagnostics.json', 'pump_diagnostics.json',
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


def sha256_file(*, path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_hash(*, values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def match_grid(*, terrain, shape=None, transform=None, crs=None, cell_size=None):
    from rasterio.crs import CRS

    if shape is not None and tuple(shape) != terrain.active.shape:
        raise ValueError('grid dimensions differ')
    if transform is not None and tuple(transform) != tuple(terrain.metadata['transform']):
        raise ValueError('grid transforms differ')
    if crs is not None and CRS.from_user_input(crs) != CRS.from_user_input(terrain.metadata['crs']):
        raise ValueError('grid CRS differs')
    if cell_size is not None and tuple(cell_size) != (terrain.dx, terrain.dy):
        raise ValueError('grid spacing differs')


def checkpoint_documents(*, archive):
    direct = json.loads(str(archive['_direct_manifest'])) if '_direct_manifest' in archive.files else {}
    native = json.loads(str(archive['metadata'])) if 'metadata' in archive.files else {}
    return direct, native


def match_terrain_hashes(*, terrain, identities):
    for expected in identities:
        if expected.get('bed') and array_hash(values=np.where(terrain.active, terrain.elevation, 0.0)) != expected['bed']:
            raise ValueError('terrain elevations differ from the recorded hash')
        if expected.get('active') and array_hash(values=terrain.active) != expected['active']:
            raise ValueError('active mask differs from the recorded hash')


def verified_checkpoint_terrain(*, path, grid, identity):
    with np.load(file=path, allow_pickle=False) as archive:
        direct, native = checkpoint_documents(archive=archive)
        bed, mask = archive['bed'], archive['active']
        if bed.size != grid.active.size or not np.array_equal(mask.reshape(grid.active.shape), grid.active):
            raise ValueError('checkpoint bed or active grid differs from the saved depth')
        for name, values in (('bed', bed), ('active', mask)):
            hashes = [document.get('sha256', {}).get(name) for document in (direct, native)]
            hashes = [expected for expected in hashes if expected]
            if not hashes and not identity.get(name):
                raise ValueError(f'checkpoint has no recorded hash for {name}')
            if hashes and any(expected != array_hash(values=values) for expected in hashes):
                raise ValueError(f'checkpoint {name} checksum differs')
    configuration = native.get('configuration', {})
    direct_identity = direct.get('identity', {})
    if any(key in configuration and configuration[key] != value for key, value in (
        ('nx', grid.active.shape[1]), ('ny', grid.active.shape[0]), ('dx', grid.dx), ('dy', grid.dy),
    )):
        raise ValueError('checkpoint dimensions or spacing differ from the saved depth')
    if any(key in direct_identity and direct_identity[key] != value for key, value in (
        ('dx', grid.dx), ('dy', grid.dy), ('vertical_datum', grid.metadata['vertical_datum']),
    )):
        raise ValueError('checkpoint spacing or datum differs from the saved depth')
    terrain = terrain_from_array(elevation=bed.reshape(grid.active.shape), active=grid.active,
        dx=grid.dx, dy=grid.dy, row_order='south_to_north',
        vertical_datum=grid.metadata['vertical_datum'], crs=grid.metadata['crs'])
    terrain.metadata['transform'] = grid.metadata['transform']
    match_terrain_hashes(terrain=terrain, identities=(identity, direct_identity.get('fields', {})))
    return terrain


def verified_raster_terrain(*, path, grid, identities, checksum=None, external=False):
    if checksum and sha256_file(path=path) != checksum:
        raise ValueError('DEM checksum differs from the recorded source')
    terrain = read_terrain(path=path, vertical_datum=grid.metadata['vertical_datum'])
    match_grid(terrain=terrain, shape=grid.active.shape, transform=grid.metadata['transform'],
               crs=grid.metadata['crs'])
    if external:
        if np.any(grid.active & ~terrain.active):
            raise ValueError('external DEM does not cover the saved active mask')
        terrain = with_active_mask(terrain=terrain, active=grid.active)
        if sha256_file(path=path) != checksum:
            raise ValueError('external DEM changed while it was being read')
    elif not np.array_equal(terrain.active, grid.active):
        raise ValueError('archived terrain active mask differs from the saved depth')
    match_terrain_hashes(terrain=terrain, identities=identities)
    return terrain


ARCHIVED_TERRAIN_WARNING = 'Archived terrain matches the saved grid and active mask. Its elevation identity could not be verified.'


def saved_terrain(*, directory, record, grid):
    """Return terrain and its content verification status."""
    resolved = record.get('resolved', {})
    match_grid(terrain=grid, shape=resolved.get('shape'), transform=resolved.get('transform'),
               crs=resolved.get('crs'), cell_size=resolved.get('cell_size_m'))
    if 'active_cells' in resolved and resolved['active_cells'] != np.count_nonzero(grid.active):
        raise ValueError('saved depth active-cell count differs from the run record')
    provenance = record.get('terrain_identity', {})
    identity = {key: provenance.get(key + '_sha256') for key in ('bed', 'active')}
    checkpoint = directory / 'checkpoint.npz'
    checkpoint_fields = {}
    if checkpoint.is_file() and not checkpoint.is_symlink():
        try:
            with np.load(file=checkpoint, allow_pickle=False) as archive:
                direct, _ = checkpoint_documents(archive=archive)
                checkpoint_fields = direct.get('identity', {}).get('fields', {})
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    identities = (identity, checkpoint_fields)
    errors = []
    unverified_archive = None
    stored = directory / 'terrain.tif'
    if stored.is_file() and not stored.is_symlink():
        try:
            terrain = verified_raster_terrain(path=stored, grid=grid, identities=identities,
                                              checksum=provenance.get('archive_sha256'))
            if provenance.get('archive_sha256') or any(item.get('bed') for item in identities):
                return terrain, 'checksum_verified'
            unverified_archive = terrain
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f'archived terrain: {error}')
    if checkpoint.is_file() and not checkpoint.is_symlink():
        try:
            return verified_checkpoint_terrain(path=checkpoint, grid=grid, identity=identity), 'checksum_verified'
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            errors.append(f'checkpoint terrain: {error}')
    source = resolved.get('inputs', record.get('inputs', {})).get('dem', {})
    original = source.get('path') or record.get('config', {}).get('dem')
    if original and source.get('sha256'):
        path = Path(original).expanduser()
        if not path.is_absolute():
            path = directory / path
        if path.is_file():
            try:
                terrain = verified_raster_terrain(path=path, grid=grid, identities=identities,
                                                  checksum=source['sha256'], external=True)
                return terrain, 'checksum_verified'
            except (OSError, ValueError, RuntimeError) as error:
                errors.append(f'original DEM: {error}')
    if unverified_archive is not None:
        return unverified_archive, 'archived_unverified'
    if not errors:
        errors.append('no archived terrain, verified checkpoint bed or matching original DEM is available')
    raise ValueError('. '.join(errors))


def verified_capture(*, directory, grid):
    root = directory / 'viewer'
    manifest = read_document(path=root / 'data/manifest.json')
    if not manifest:
        return None
    if not manifest.get('complete') or not manifest.get('frames'):
        raise ValueError('the saved animation manifest is incomplete')
    geometry = manifest['grid']
    if grid is not None:
        match_grid(terrain=grid, shape=geometry['shape'], transform=geometry.get('transform'),
                   crs=manifest.get('crs'), cell_size=(geometry['dx'], geometry['dy']))
    entry = manifest['terrain']
    path = (root / entry['path']).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('the recorded animation terrain file is unavailable')
    if sha256_file(path=path) != entry['sha256']:
        raise ValueError('the recorded animation terrain checksum differs')
    if grid is not None:
        count = grid.active.size
        with gzip.open(filename=path, mode='rb') as stream:
            stream.seek(count * 16)
            active = np.frombuffer(stream.read(count), dtype=np.uint8)
        if not np.array_equal(active, grid.active.ravel()):
            raise ValueError('recorded animation and saved depth masks differ')
    return manifest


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


def saved_maps(*, directory, record, terrain):
    config = record.get('config', {})
    maps = read_document(path=directory / 'map.json')
    maps.pop('terrain', None)
    if terrain is not None:
        maps['terrain'] = map_overlay(terrain=terrain, values=terrain.elevation, label='Terrain elevation (m)')
    for key, path in (('maximum', directory / 'maximum_depth.tif'), ('final', directory / 'final_depth.tif')):
        existing = maps.get(key)
        if existing and existing.get('file') in PRODUCTS and (directory / existing['file']).is_file():
            continue
        maps.pop(key, None)
        if path is not None and path.is_file():
            raster = depth_terrain(path=path, config=config)
            maps[key] = map_overlay(terrain=raster, values=raster.elevation,
                                    label=key.title() + ' water depth (m)', water=True)
    return {key: maps[key] for key in ('terrain', 'maximum', 'final', 'boundaries') if key in maps}


def animation_unavailable_reason(*, record, error=None):
    if error is not None:
        return f'Recorded animation unavailable: {error}.'
    config = record.get('config', {})
    resolved = record.get('resolved', {})
    capture = resolved.get('record_frames', config.get('record_frames'))
    if capture is False:
        return '3D frame recording was off for this run.'
    if capture is True:
        return '3D recording was enabled. The saved animation manifest is missing.'
    return 'This run has no saved animation.'


def inspect_saved_run(*, directory):
    status = saved_status(directory=directory)
    record = saved_record(directory=directory)
    terrain = grid = None
    terrain_issue = None
    terrain_provenance = 'unavailable'
    final = directory / 'final_depth.tif'
    depth = final if final.is_file() else depth_product(directory=directory)
    try:
        if depth is None:
            raise ValueError('no saved depth grid is available to check the terrain')
        grid = depth_terrain(path=depth, config=record.get('config', {}))
        terrain, terrain_provenance = saved_terrain(directory=directory, record=record, grid=grid)
        if terrain_provenance == 'archived_unverified':
            terrain_issue = ARCHIVED_TERRAIN_WARNING
    except (OSError, ValueError, RuntimeError) as error:
        terrain_issue = f'2D terrain unavailable: {error}. Saved depth and diagnostics remain available.'
    viewer_issue = None
    try:
        captured = verified_capture(directory=directory, grid=grid)
    except (OSError, ValueError, KeyError, EOFError) as error:
        captured = None
        viewer_issue = animation_unavailable_reason(record=record, error=error)
    if captured is None and viewer_issue is None:
        viewer_issue = animation_unavailable_reason(record=record)
    viewer_available = captured is not None or (final.is_file() and terrain is not None)
    if not viewer_available:
        reason = 'verified terrain is unavailable' if terrain is None else 'saved final depth is missing'
        viewer_issue = ' '.join(filter(None, (viewer_issue, f'3D view unavailable: {reason}.')))
    return dict(
        summary=result_summary(directory=directory, status=status, record=record),
        maps=saved_maps(directory=directory, record=record, terrain=terrain),
        terrain_issue=terrain_issue, terrain_provenance=terrain_provenance,
        viewer_issue=viewer_issue, viewer_available=viewer_available, recorded_animation=captured is not None,
        files=[name for name in PRODUCTS if (directory / name).is_file() and not (directory / name).is_symlink()],
        hydrograph=read_columns(path=directory / 'boundary_flow.csv', columns=(
            'time_s', 'aggregate_boundary_outflow_m3_s', 'aggregate_boundary_inflow_m3_s')),
        balance=read_columns(path=directory / 'water_balance.csv', columns=(
            'time_s', 'storage_m3', 'residual_m3', 'rain', 'infiltration', 'boundary_inflow', 'boundary_outflow', 'pump_outflow')),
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
