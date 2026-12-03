"""Faithful conversion of the authorised ordinary Orton Bradley release inputs."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from floodwarp.inputs import read_terrain, boundary_faces, terrain_from_array, write_raster
from floodwarp.orton_grid import orton_block_field, orton_block_mean, orton_north_stage_faces
from floodwarp.ui_runner import RunConfig, file_identity


ORTON_RESOLUTIONS_M = (5, 10, 20)
ORTON_NATIVE_RESOLUTION_M = ORTON_RESOLUTIONS_M[0]


def preset_catalog():
    catalog = json.loads((Path(__file__).with_name('ui_assets')/'orton_bradley.json').read_text())
    return dict(catalog, hydraulic_resolutions_m=ORTON_RESOLUTIONS_M)


def find_orton_archive(*, directory):
    directory = directory.expanduser().resolve()
    for parent in (directory, *directory.parents):
        for candidate in (parent/'outputs/release/orton_bradley_v0.1.0', parent/'orton_bradley_v0.1.0', parent):
            if (candidate/'inputs/inputs_f64.bin').is_file() and (candidate/'outputs/orton_bradley_dem_5m.tif').is_file():
                return str(candidate.resolve())
    return ''


def ui_start_directory(*, directory):
    """Anchor checkout launches at their project, including IDE script directories."""
    directory = directory.expanduser().resolve()
    for parent in (directory, *directory.parents):
        if (parent/'pyproject.toml').is_file() and (parent/'src/floodwarp/ui.py').is_file():
            return parent
    return directory


def read_orton_packet(*, path):
    with path.open('rb') as stream:
        shape_and_count = np.fromfile(file=stream, dtype='<i4', count=3)
        if shape_and_count.size != 3 or np.any(shape_and_count <= 0):
            raise ValueError('Invalid Orton Bradley packet header')
        ny, nx, count = (int(value) for value in shape_and_count)
        expected_size = 12 + 16*count + 6*ny*nx*8
        if path.stat().st_size != expected_size:
            raise ValueError('Orton Bradley packet dimensions/size do not agree')
        times = np.fromfile(file=stream, dtype='<f8', count=count)
        rates = np.fromfile(file=stream, dtype='<f8', count=count)
        fields = np.fromfile(file=stream, dtype='<f8').reshape(6, ny, nx)[:, ::-1].copy()
    return times, rates, fields


def write_field(*, path, terrain, values, units, quantity):
    import rasterio
    from affine import Affine
    field = np.where(terrain.active, values, -9999.)[::-1].astype(np.float64)
    with rasterio.open(path, 'w', driver='GTiff', width=field.shape[1], height=field.shape[0],
            count=1, dtype='float64', crs=terrain.metadata['crs'],
            transform=Affine(*terrain.metadata['transform'][:6]), nodata=-9999., compress='deflate') as target:
        target.write(field, 1)
        target.set_band_unit(1, units)
        target.update_tags(units=units, quantity=quantity, vertical_datum=terrain.metadata['vertical_datum'])


def orton_resolution(*, resolution_m):
    if resolution_m not in ORTON_RESOLUTIONS_M:
        raise ValueError('Choose 5 m, 10 m or 20 m for Orton Bradley')
    return int(resolution_m)


def coarsen_orton_fields(*, terrain, fields, stage_rows, stage_columns, factor):
    from affine import Affine

    fraction = orton_block_mean(values=terrain.active.astype(float), factor=factor)
    active = fraction > 0.
    bed = orton_block_field(values=terrain.elevation, active=terrain.active,
                            fraction=fraction, factor=factor, weighted=True)
    coarse = terrain_from_array(elevation=bed, active=active, dx=terrain.dx * factor, dy=terrain.dy * factor,
                                crs=terrain.metadata['crs'], vertical_datum=terrain.metadata['vertical_datum'],
                                row_order='south_to_north')
    native = Affine(*terrain.metadata['transform'][:6])
    north_padding = active.shape[0] * factor - terrain.active.shape[0]
    coarse.metadata['transform'] = list(Affine(coarse.dx, 0., native.c, 0., -coarse.dy,
                                               native.f + north_padding * terrain.dy))
    mapped = {
        name: orton_block_field(values=values, active=terrain.active, fraction=fraction,
                                factor=factor, weighted=name == 'roughness')
        for name, values in fields.items()
    }
    rows, columns, _ = orton_north_stage_faces(active=active, factor=factor, rows=stage_rows, columns=stage_columns)
    faces = np.unique(np.column_stack((rows, columns)), axis=0)
    return coarse, mapped, faces[:, 0], faces[:, 1]


def convert_orton_inputs(*, directory, output, expected_digests, resolution_m=ORTON_NATIVE_RESOLUTION_M):
    """Inputs are read-only; publish a complete derived setup in a separate directory."""
    resolution_m = orton_resolution(resolution_m=resolution_m)
    missing = [name for name in expected_digests if not (directory/name).is_file()]
    if missing:
        raise ValueError('Select the extracted Orton Bradley v0.1.0 archive folder, not the Python source folder. '
            'It must contain inputs/, outputs/ and DATA_LICENSE.md. Missing: '+', '.join(missing))
    source = {}
    for name, expected in expected_digests.items():
        identity = file_identity(path=directory/name)
        if identity['sha256'] != expected:
            raise ValueError(f'Orton Bradley source checksum mismatch: {name}; use the original v0.1.0 archive')
        source[name] = identity
    if output.exists():
        manifest_path = output/'preset_manifest.json'
        if not manifest_path.is_file():
            raise ValueError('Preset output already exists without a manifest; select a different output parent')
        manifest = json.loads(manifest_path.read_text())
        if manifest['source_inputs'] != source:
            raise ValueError('Existing preset comes from different source paths; select a different output parent')
        if manifest.get('resolution_m', ORTON_NATIVE_RESOLUTION_M) != resolution_m:
            raise ValueError('Existing preset grid differs from the selected resolution')
        for name, expected in manifest['converted_sha256'].items():
            if file_identity(path=output/name)['sha256'] != expected:
                raise ValueError(f'Prepared preset file changed: {name}; preserve it and choose a new output parent')
        return manifest
    terrain = read_terrain(path=directory/'outputs/orton_bradley_dem_5m.tif', vertical_datum='NZVD2016')
    times, rates, fields = read_orton_packet(path=directory/'inputs/inputs_f64.bin')
    if not np.array_equal(fields[0].astype(bool), terrain.active):
        raise ValueError('Orton Bradley packet mask does not match the DEM')
    roughness = np.loadtxt(fname=directory/'inputs/roughness.asc', skiprows=6)[::-1].copy()
    if roughness.shape != terrain.active.shape:
        raise ValueError('Orton Bradley roughness shape does not match the DEM')
    _, qy = boundary_faces(terrain=terrain)
    ports = np.r_[fields[5, 1:], np.zeros_like(fields[5, :1])].astype(bool)
    rows, columns = np.nonzero(ports)
    if np.any(qy[rows+1, columns] != 1):
        raise ValueError('Archived coastal contacts must be active/domain interfaces')
    stage_rows = rows + 1
    coefficients = dict(roughness=roughness, multiplier=fields[1], infiltration_f0=fields[2],
                        infiltration_fd=fields[3], infiltration_k=fields[4])
    if resolution_m != ORTON_NATIVE_RESOLUTION_M:
        terrain, coefficients, stage_rows, columns = coarsen_orton_fields(
            terrain=terrain, fields=coefficients, stage_rows=stage_rows, stage_columns=columns,
            factor=resolution_m // ORTON_NATIVE_RESOLUTION_M)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name+'-preparing-', dir=output.parent))
    try:
        if resolution_m == ORTON_NATIVE_RESOLUTION_M:
            shutil.copyfile(src=directory/'outputs/orton_bradley_dem_5m.tif', dst=temporary/'dem.tif')
        else:
            write_raster(path=temporary/'dem.tif', terrain=terrain, values=terrain.elevation, quantity='bed_elevation')
        for name, units in (('roughness', 's/m^(1/3)'), ('multiplier', '1'),
                ('infiltration_f0', 'm/s'), ('infiltration_fd', 'm'), ('infiltration_k', 'm/s')):
            write_field(path=temporary/(name+'.tif'), terrain=terrain, values=coefficients[name], units=units, quantity=name)
        # SI decimal round-trip retains the exact original FP64 forcing nodes.
        np.savetxt(fname=temporary/'rainfall.csv', X=np.column_stack((times, rates)), delimiter=',',
            header='time_s,rainfall_m_s', comments='', fmt='%.17g')
        with (temporary/'boundaries.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['axis','row','col','type','stage_m'])
            for row, col in zip(stage_rows, columns, strict=True):
                writer.writerow(['qy', int(row), int(col), 'stage', 0.])
        for name in ('provenance.json', 'DATA_LICENSE.md'):
            if (directory/name).is_file():
                shutil.copyfile(src=directory/name, dst=temporary/name)
        converted = {path.name: file_identity(path=path)['sha256'] for path in temporary.iterdir() if path.is_file()}
        manifest = dict(name=f'Orton Bradley Park — {resolution_m} m model', source_inputs=source,
            resolution_m=resolution_m, grid_preparation='original' if resolution_m == ORTON_NATIVE_RESOLUTION_M
            else 'Orton Bradley validation block aggregation and north-stage mapping',
            converted_sha256=converted, active_cells=int(terrain.active.sum()), shape=list(terrain.active.shape),
            coastal_stage_faces=int(stage_rows.size), stage_m=0., stage_datum='NZVD2016',
            rainfall='Original FP64 SI nodes; native finite support ends at 48 hours; zero recession to 72 hours',
            numerical_profile='orton_bradley_matched', note='Matched numerical demonstration; uncalibrated, not observed-event validation')
        (temporary/'preset_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        temporary.rename(target=output)
    finally:
        if temporary.exists():
            shutil.rmtree(path=temporary)
    return manifest


def prepare_orton_bradley(*, directory, output_parent, resolution_m=ORTON_NATIVE_RESOLUTION_M):
    resolution_m = orton_resolution(resolution_m=resolution_m)
    catalog = preset_catalog()
    output = output_parent/'orton-bradley-ui-inputs'
    if resolution_m != ORTON_NATIVE_RESOLUTION_M:
        output = output.with_name(f'{output.name}-{resolution_m}m')
    manifest = convert_orton_inputs(directory=directory, output=output, expected_digests=catalog['source_sha256'],
                                    resolution_m=resolution_m)
    config = RunConfig(solver_method='fv1', dem=str(output/'dem.tif'), rainfall_csv=str(output/'rainfall.csv'),
        output_parent=str(output_parent), vertical_datum='NZVD2016', duration_s=259200., interval_s=60.,
        roughness_mode='map', roughness_map=str(output/'roughness.tif'),
        distribution='map', multiplier=str(output/'multiplier.tif'),
        infiltration_mode='exponential', infiltration_map_units='m_s',
        infiltration_f0_map=str(output/'infiltration_f0.tif'), infiltration_fd_map=str(output/'infiltration_fd.tif'),
        infiltration_k_map=str(output/'infiltration_k.tif'), boundary='custom', boundary_csv=str(output/'boundaries.csv'),
        boundary_stage_datum='NZVD2016', rainfall_units='seconds_m_s', rainfall_end='finite_support',
        numerical_profile='orton_bradley_matched', preset_manifest=str(output/'preset_manifest.json'), checkpoint_interval_s=3600.)
    return dict(config=asdict(config), manifest=manifest)
