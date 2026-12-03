"""Prepare a local, native-grid hydraulic domain from a browser map selection."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from floodwarp.inputs import terrain_from_array, write_raster
from floodwarp.ui_runner import file_identity, write_json


NETCDF_SUFFIXES = ('.nc', '.nc4', '.cdf')
AREA_SOURCE_SUFFIXES = ('.tif', '.tiff', *NETCDF_SUFFIXES)


def source_stamp(*, path):
    stat = path.stat()
    # The browser must round-trip large filesystem integers without truncation.
    return dict(path=str(path), bytes=stat.st_size, modified_ns=str(stat.st_mtime_ns),
                device=str(stat.st_dev), inode=str(stat.st_ino))


def raster_grid(*, dataset):
    affine = dataset.transform
    crs = dataset.crs
    if (dataset.count != 1 or crs is None or affine.b != 0 or affine.d != 0 or affine.a <= 0 or affine.e >= 0):
        raise ValueError('Choose a single elevation grid with a declared CRS and north-up cells')
    if not crs.is_geographic and not (crs.is_projected and crs.linear_units == 'metre'):
        raise ValueError('Choose a longitude/latitude grid or a projected metre grid')
    units = dataset.units[0] or dataset.tags(1).get('units') or dataset.tags().get('units')
    if units and units.lower().strip() not in ('m', 'metre', 'metres', 'meter', 'meters'):
        raise ValueError('Elevation values must use metres')
    datum = dataset.tags().get('vertical_datum') or dataset.tags(1).get('vertical_datum')
    return dict(crs=crs.to_wkt(), transform=list(affine), shape=list(dataset.shape),
                bounds=list(dataset.bounds), cell_size=[affine.a, -affine.e],
                geographic=crs.is_geographic, vertical_datum=datum)


@contextmanager
def open_local_raster(*, identifier, netcdf):
    import rasterio

    with rasterio.open(fp=identifier, driver='netCDF' if netcdf else 'GTiff', sharing=False) as dataset:
        yield dataset


def raster_choices(*, path, netcdf):
    with open_local_raster(identifier=path, netcdf=netcdf) as dataset:
        subdatasets = dataset.subdatasets if netcdf else []
        if not subdatasets:
            name = dataset.tags(1).get('NETCDF_VARNAME', 'Elevation') if dataset.count == 1 else 'Elevation'
            return [dict(name=name, identifier=path, grid=raster_grid(dataset=dataset))]
    choices = []
    reasons = []
    for identifier in subdatasets:
        try:
            with open_local_raster(identifier=identifier, netcdf=True) as dataset:
                choices.append(dict(name=identifier.rsplit(':', 1)[-1], identifier=identifier,
                                    grid=raster_grid(dataset=dataset)))
        except (OSError, ValueError) as error:
            reasons.append(str(error))
    if not choices:
        raise ValueError(reasons[0] if reasons else 'No georeferenced elevation grid was found in the NetCDF')
    return choices


def terrain_choices(*, path, adapter):
    netcdf = path.suffix.lower() in NETCDF_SUFFIXES
    try:
        choices = raster_choices(path=path, netcdf=netcdf)
    except (OSError, ValueError) as error:
        if not netcdf:
            raise
        if adapter is None:
            raise ValueError(f'{error}. Tiled New Zealand DEMs require the optional NZ adapter') from error
        try:
            grid = adapter.map_terrain(path=path)
        except (OSError, ValueError) as tiled_error:
            raise ValueError(f'Cannot open this NetCDF as an elevation grid. {error}. {tiled_error}') from tiled_error
        return 'nz_tiled_netcdf', [dict(name='Elevation', identifier=None, grid=grid)]
    return ('netcdf' if netcdf else 'geotiff'), choices


def terrain_source(*, path, adapter):
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() not in AREA_SOURCE_SUFFIXES or not source.is_file():
        raise ValueError('Choose an existing local GeoTIFF or NetCDF elevation file')
    stamp = source_stamp(path=source)
    backend, choices = terrain_choices(path=source, adapter=adapter)
    return source, stamp, backend, choices


def coverage_on_map(*, grid):
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds(grid['crs'], 'EPSG:4326', *grid['bounds'], densify_pts=21)
    if not np.isfinite([west, south, east, north]).all():
        raise ValueError('The terrain footprint cannot be located on the map')
    if east < west:
        east += 360.
    return [[south, west], [north, east]]


def inspect_area_source(*, path, adapter):
    _, stamp, backend, choices = terrain_source(path=path, adapter=adapter)
    return dict(source=stamp, backend=backend, variables=[
        dict(name=item['name'], bounds=coverage_on_map(grid=item['grid']), cell_size=item['grid']['cell_size'],
             geographic=item['grid'].get('geographic', False), vertical_datum=item['grid']['vertical_datum'])
        for item in choices])


def projected_area(*, selection, crs):
    from rasterio.warp import transform_geom
    from shapely.geometry import shape

    if selection.get('type') != 'Polygon':
        raise ValueError('Draw a polygon on the map')
    polygon = shape(context=selection)
    if polygon.is_empty or not polygon.is_valid or not np.isfinite(polygon.bounds).all():
        raise ValueError('Draw a nonempty polygon without crossed edges')
    model = shape(context=transform_geom(src_crs='EPSG:4326', dst_crs=crs, geom=selection))
    if model.is_empty or not model.is_valid or not np.isfinite(model.bounds).all():
        raise ValueError('This selection cannot be projected onto the DEM grid')
    return model


def area_window(*, grid, area):
    from affine import Affine
    from rasterio.windows import Window, from_bounds

    affine = Affine(*grid['transform'][:6])
    native = from_bounds(*area.bounds, transform=affine)
    rows, columns = grid['shape']
    col0, row0 = max(0, math.floor(native.col_off)), max(0, math.floor(native.row_off))
    col1 = min(columns, math.ceil(native.col_off + native.width))
    row1 = min(rows, math.ceil(native.row_off + native.height))
    if row1 <= row0 or col1 <= col0:
        raise ValueError('The selected area is outside the DEM')
    return Window(col_off=col0, row_off=row0, width=col1 - col0, height=row1 - row0)


def check_area_memory(*, cells):
    try:
        available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, OSError, ValueError):
        return
    # Include the solver-ready arrays and preparation working copies.
    if available > 0 and cells * 256 > available:
        raise ValueError('This native-resolution selection exceeds available memory. Draw a smaller area')


def read_area_grid(*, source, backend, choice, window, adapter, directory):
    from affine import Affine
    from rasterio.windows import bounds, transform

    native = Affine(*choice['grid']['transform'][:6])
    window_transform = transform(window=window, transform=native)
    tiles = []
    if backend == 'nz_tiled_netcdf':
        target = directory / 'window.npy'
        tiles = adapter.map_terrain(path=source, bounds=bounds(window=window, transform=native), target=target)['tiles']
        values = np.load(file=target, allow_pickle=False)
        target.unlink()
    else:
        with open_local_raster(identifier=choice['identifier'], netcdf=backend == 'netcdf') as dataset:
            values = dataset.read(1, window=window, masked=True, out_dtype='float64').filled(np.nan)
            values *= dataset.scales[0]
            values += dataset.offsets[0]
    return values, window_transform, tiles


def projected_grid(*, selection, epsg, resolution_m):
    from affine import Affine
    from rasterio.crs import CRS

    if not isinstance(epsg, int) or not isinstance(resolution_m, (int, float)) or (
            not math.isfinite(resolution_m) or resolution_m <= 0.):
        raise ValueError('Choose a projected EPSG code and a positive model cell size in metres')
    crs = CRS.from_epsg(epsg)
    if not crs.is_projected or crs.linear_units != 'metre':
        raise ValueError('The selected model CRS must be projected in metres')
    area = projected_area(selection=selection, crs=crs)
    west, south, east, north = area.bounds
    cols = math.ceil((east-west)/resolution_m)
    rows = math.ceil((north-south)/resolution_m)
    check_area_memory(cells=rows * cols)
    return area, dict(crs=crs.to_wkt(), transform=Affine(resolution_m, 0., west, 0., -resolution_m, north),
                      width=cols, height=rows)


def read_projected_area(*, identifier, netcdf, grid):
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    with open_local_raster(identifier=identifier, netcdf=netcdf) as dataset:
        with WarpedVRT(src_dataset=dataset, **grid, resampling=Resampling.nearest, dtype='float64',
                       nodata=np.nan) as projected:
            values = projected.read(1, masked=True).filled(np.nan)
        values *= dataset.scales[0]
        values += dataset.offsets[0]
    return values


def prepare_area_source(*, path, stamp, variable, selection, vertical_datum, output_parent, adapter,
                        epsg=None, resolution_m=None):
    from rasterio.features import rasterize
    from shapely.geometry import box, mapping

    source, current_stamp, backend, choices = terrain_source(path=path, adapter=adapter)
    if stamp != current_stamp:
        raise ValueError('The terrain file changed. Open it on the map again')
    choice = next((item for item in choices if item['name'] == variable), None)
    if choice is None:
        raise ValueError('Choose an available elevation variable')
    grid = choice['grid']
    datum = vertical_datum.strip()
    if not datum or grid['vertical_datum'] and grid['vertical_datum'] != datum:
        raise ValueError('Enter the recorded DEM vertical datum, or use local when it is unrecorded')
    area = projected_area(selection=selection, crs=grid['crs'])
    window = area_window(grid=grid, area=area)
    outside = not box(*grid['bounds']).covers(area)
    target_grid = None
    if grid.get('geographic'):
        area, target_grid = projected_grid(selection=selection, epsg=epsg, resolution_m=resolution_m)
    else:
        check_area_memory(cells=int(window.width * window.height))
    parent = Path(output_parent).expanduser().resolve()
    if not parent.is_dir():
        raise ValueError('Choose an existing output parent directory')
    directory = Path(tempfile.mkdtemp(prefix='floodwarp-map-inputs-', dir=parent))
    try:
        if target_grid is None:
            values, transform, tiles = read_area_grid(source=source, backend=backend, choice=choice, window=window,
                                                     adapter=adapter, directory=directory)
            crs = grid['crs']
        else:
            values = read_projected_area(identifier=choice['identifier'], netcdf=backend == 'netcdf', grid=target_grid)
            transform, crs, tiles = target_grid['transform'], target_grid['crs'], []
        if source_stamp(path=source) != current_stamp:
            raise ValueError('The terrain file changed during extraction. Open it on the map again')
        selected = rasterize(shapes=[mapping(ob=area)], out_shape=values.shape, transform=transform,
                             fill=0, default_value=1, all_touched=False, dtype='uint8').astype(bool)
        active = selected & np.isfinite(values)
        if not active.any():
            raise ValueError('The selection contains no valid DEM cells')
        terrain = terrain_from_array(elevation=values, active=active, dx=transform.a, dy=-transform.e,
                                     row_order='north_to_south', crs=crs, vertical_datum=datum)
        terrain.metadata['transform'] = list(transform)
        dem = directory / 'terrain.tif'
        write_raster(path=dem, terrain=terrain, values=terrain.elevation, quantity='bed_elevation', nodata=np.nan)
        receipt = dict(source=current_stamp, backend=backend, variable=variable, vertical_datum=datum,
                       selection=selection, cell_size_m=[transform.a, -transform.e], source_tiles=tiles,
                       resampling='nearest' if target_grid is not None else 'native',
                       active_cells=int(active.sum()), missing_cells=int(np.count_nonzero(selected & ~active)),
                       extends_outside_source=outside,
                       dem_sha256=file_identity(path=dem)['sha256'])
        manifest = directory / 'terrain_source.json'
        write_json(path=manifest, value=receipt)
    except Exception:
        shutil.rmtree(path=directory)
        raise
    return dict(dem=str(dem), terrain_source_manifest=str(manifest), receipt=receipt)
