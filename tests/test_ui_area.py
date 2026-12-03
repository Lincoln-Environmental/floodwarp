"""Map-selected terrain keeps the native grid and recorded source identity."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import netcdf_file

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('shapely')
pytest.importorskip('pyogrio')
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from floodwarp.inputs import read_terrain
from floodwarp.ui_area import inspect_area_source, prepare_area_source
from floodwarp import ui_nz
from floodwarp.ui_runner import RunConfig, prepare_run


def write_cf_elevations(*, path, values, transform, epsg=2193):
    rows, columns = values.shape
    with netcdf_file(filename=path, mode='w') as dataset:
        dataset.Conventions = 'CF-1.8'
        dataset.createDimension('x', columns)
        dataset.createDimension('y', rows)
        axes = ('longitude', 'latitude') if epsg == 4326 else ('projection_x_coordinate', 'projection_y_coordinate')
        units = ('degrees_east', 'degrees_north') if epsg == 4326 else ('m', 'm')
        for name, count, first, spacing, standard_name, unit, axis in (
            ('x', columns, transform.c, transform.a, axes[0], units[0], 'X'),
            ('y', rows, transform.f, transform.e, axes[1], units[1], 'Y'),
        ):
            coordinate = dataset.createVariable(name, 'd', (name,))
            coordinate[:] = first + (np.arange(count) + .5) * spacing
            coordinate.standard_name = standard_name
            coordinate.units = unit
            coordinate.axis = axis
        mapping = dataset.createVariable('crs', 'i', ())
        mapping.spatial_ref = CRS.from_epsg(epsg).to_wkt()
        for name in ('height', 'alternate_height'):
            variable = dataset.createVariable(name, 'h', ('y', 'x'))
            variable.grid_mapping = 'crs'
            variable.units = 'm'
            variable._FillValue = np.int16(-9999)
            variable.scale_factor = .5
            variable.add_offset = 20.
            variable[:] = values


@pytest.mark.parametrize('kind', ['geotiff', 'netcdf'])
def test_map_selected_area_keeps_native_grid_and_source(tmp_path, kind):
    w, n = 1576400., 5165000.
    transform = from_origin(west=w, north=n, xsize=5., ysize=5.)
    values = np.arange(48, dtype=np.int16).reshape(6, 8)
    values[2, 2] = -9999
    if kind == 'geotiff':
        source = tmp_path / 'terrain.tif'
        with rasterio.open(fp=source, mode='w', driver='GTiff', width=8, height=6, count=1,
                           dtype='int16', transform=transform, crs='EPSG:2193', nodata=-9999) as target:
            target.write(values, 1)
            target.update_tags(vertical_datum='NZVD2016')
        variable = 'Elevation'
    else:
        source = tmp_path / 'terrain.nc'
        write_cf_elevations(path=source, values=values, transform=transform)
        variable = 'alternate_height'

    preview = inspect_area_source(path=str(source), adapter=None)
    assert preview['backend'] == kind
    assert preview['source']['modified_ns'] == str(source.stat().st_mtime_ns)
    assert variable in {item['name'] for item in preview['variables']}
    assert all(item['cell_size'] == [5., 5.] for item in preview['variables'])
    converter = Transformer.from_crs(crs_from=2193, crs_to=4326, always_xy=True)
    left, right, top, bottom = w+5.4, w+19.6, n-5.4, n-19.6
    ring = [converter.transform(xx=x, yy=y) for x, y in (
        (left, top), (right, top), (right, bottom), (left, bottom), (left, top))]
    selection = dict(type='Polygon', coordinates=[ring])
    result = prepare_area_source(path=str(source), stamp=preview['source'], variable=variable,
                                 selection=selection, vertical_datum='NZVD2016',
                                 output_parent=str(tmp_path), adapter=None)
    dem = Path(result['dem'])
    terrain = read_terrain(path=dem, vertical_datum='NZVD2016')
    native = values[1:4, 1:4][::-1]
    active = native != -9999
    np.testing.assert_array_equal(actual=terrain.active, desired=active)
    expected = native[active] if kind == 'geotiff' else native[active] * .5 + 20.
    np.testing.assert_array_equal(actual=terrain.elevation[active], desired=expected)
    assert terrain.metadata['transform'][:6] == [5., 0., w+5, 0., -5., n-5]
    assert result['receipt']['missing_cells'] == 1 and result['receipt']['active_cells'] == 8

    rain = tmp_path / 'rain.csv'
    rain.write_text('time_s,rainfall_m_s\n0,0.00001\n1,0\n')
    config = RunConfig(dem=str(dem), terrain_source_manifest=result['terrain_source_manifest'],
                       rainfall_csv=str(rain), output_parent=str(tmp_path), vertical_datum='NZVD2016',
                       rainfall_units='seconds_m_s', duration_s=2., device='cpu')
    prepared = prepare_run(config=config)
    assert prepared.summary['terrain_source']['source']['path'] == str(source)
    assert 'terrain_source_manifest' in prepared.summary['inputs']
    with pytest.raises(ValueError, match='changed'):
        prepare_area_source(
            path=str(source), stamp=dict(preview['source'], modified_ns=0),
            variable=variable, selection=selection, vertical_datum='NZVD2016',
            output_parent=str(tmp_path), adapter=None)
    with rasterio.open(fp=dem, mode='r+') as raster:
        raster.write(raster.read(1) + 1, 1)
    with pytest.raises(ValueError, match='prepared map terrain changed'):
        prepare_run(config=config)


def test_geographic_netcdf_requires_and_uses_a_metric_grid(tmp_path):
    source = tmp_path / 'latlon.nc'
    west, north = 172.72, -43.64
    transform = from_origin(west=west, north=north, xsize=.0001, ysize=.0001)
    write_cf_elevations(path=source, values=np.full((20, 20), 8, dtype=np.int16),
                        transform=transform, epsg=4326)
    preview = inspect_area_source(path=str(source), adapter=None)
    assert preview['variables'][0]['geographic']
    ring = [[west + x, north - y] for x,y in ((.0002,.0002), (.0016,.0002), (.0016,.0016),
                                             (.0002,.0016), (.0002,.0002))]
    options = dict(path=str(source), stamp=preview['source'], variable=preview['variables'][0]['name'],
                   selection=dict(type='Polygon', coordinates=[ring]), vertical_datum='local',
                   output_parent=str(tmp_path), adapter=None)
    with pytest.raises(ValueError, match='projected EPSG'):
        prepare_area_source(**options)
    selected = prepare_area_source(**options, epsg=2193, resolution_m=10.)
    terrain = read_terrain(path=Path(selected['dem']), vertical_datum='local')
    assert terrain.dx == terrain.dy == 10.
    assert CRS.from_wkt(terrain.metadata['crs']).to_epsg() == 2193
    np.testing.assert_array_equal(actual=terrain.elevation[terrain.active], desired=24.)
    assert selected['receipt']['resampling'] == 'nearest'


def test_tiled_nz_reader_passes_a_bounded_request(tmp_path, monkeypatch):
    source = tmp_path / 'terrain.nc'
    target = tmp_path / 'crop.npy'
    bounds = (1576400., 5165000., 1576500., 5165100.)

    def run_provider(*, args, capture_output, text, timeout, check):
        assert args[:3] == [str(tmp_path/'python'), '-I', '-m']
        assert args[3:5] == ['floodwarp.nz.worker', 'terrain']
        assert json.loads(args[-1]) == dict(path=str(source), bounds=list(bounds), target=str(target))
        return SimpleNamespace(returncode=0, stdout='{"tiles":["netcdf_tile_0000"]}', stderr='')

    monkeypatch.setattr(target=ui_nz.subprocess, name='run', value=run_provider)
    adapter = ui_nz.NZPreparation(python=tmp_path/'python')
    assert adapter.map_terrain(path=source, bounds=bounds, target=target) == dict(tiles=['netcdf_tile_0000'])
