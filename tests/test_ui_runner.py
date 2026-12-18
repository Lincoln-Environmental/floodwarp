"""Physical UI input, spatial boundary conditions and checkpoint recovery."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('pyogrio')
pytest.importorskip('shapely')
pytest.importorskip('pyproj')
pytest.importorskip('matplotlib')
from floodwarp.model import advance, create_model, diagnostics, load_checkpoint
from floodwarp.sampling import sample_targets
from floodwarp.ui_fields import boundary_template
from floodwarp.ui_maps import boundary_features, map_overlay
from floodwarp.ui_runner import RunConfig, create_run_model, execute_run, prepare_run


@pytest.fixture
def inputs(tmp_path):
    source = Path(__file__).parents[1] / 'src/floodwarp/ui_assets/example'
    # From an installed wheel, use its own packaged inputs instead.
    if not source.exists():
        import floodwarp

        source = Path(floodwarp.__file__).parent / 'ui_assets/example'
    rain = tmp_path / 'rain.csv'
    rain.write_text('time_h,rainfall_mm_h\n0,360\n0.0002777777777777778,0\n')
    return RunConfig(
        dem=str(source / 'dem.tif'),
        rainfall_csv=str(rain),
        output_parent=str(tmp_path),
        vertical_datum='local',
        duration_s=2.0,
        interval_s=5.0,
        device='cpu',
        boundary='closed',
    )


@pytest.mark.parametrize('method', ['fv1', 'fv1_hancock'])
def test_pump_input_review_run_and_saved_ledger(inputs, tmp_path, method):
    from floodwarp.ui_saved import inspect_saved_run

    terrain = prepare_run(config=inputs).terrain
    r, c = map(int, np.argwhere(terrain.active)[0])
    pump = dict(type='pump', id='drain', inlet_row=r, inlet_col=c, on_depth_m=0., off_depth_m=0.,
                outlet_stage_m=float(terrain.elevation[r, c])+1., head_flow_curve=[[0., .001], [2., 0.]])
    document = dict(vertical_datum='local', row_order='south_to_north', structures=[pump])
    path = tmp_path/'pumps.json'
    path.write_text(json.dumps(document))
    config = replace(inputs, pumps_json=str(path), solver_method=method)
    prepared = prepare_run(config=config)
    assert prepared.summary['pumps'] == [pump] and 'culverts' not in prepared.summary
    assert prepared.summary['inputs']['pumps_json']['bytes'] == path.stat().st_size
    output = tmp_path/'result'
    execute_run(config=config, output=output)
    row, = json.loads((output/'pump_diagnostics.json').read_text())
    assert row['id'] == 'drain' and row['net_volume_m3'] > 0.
    assert not (output/'culvert_diagnostics.json').exists()
    saved = inspect_saved_run(directory=output)['balance']
    assert saved['pump_outflow'][-1] == pytest.approx(row['net_volume_m3'])
    assert abs(saved['residual_m3'][-1]) < 1.e-10
    path.write_text(json.dumps(dict(document, vertical_datum='other')))
    with pytest.raises(ValueError, match='datum'):
        prepare_run(config=config)
    path.write_text(json.dumps(dict(document, structures=[pump, dict(pump, id='second')])))
    with pytest.raises(ValueError, match='distinct'):
        prepare_run(config=config)
    with pytest.raises(ValueError, match='FV1'):
        prepare_run(config=replace(config, solver_method='fv2'))


def write_field(*, path, config, values, shift=0.0, crs='EPSG:2193', nodata=None):
    from affine import Affine

    with rasterio.open(config.dem) as source:
        profile = source.profile.copy()
        profile.update(
            dtype='float64',
            nodata=nodata,
            crs=crs,
            transform=source.transform @ Affine.translation(xoff=shift, yoff=0.0),
        )
        with rasterio.open(path, 'w', **profile) as output:
            output.write(np.asarray(values, dtype=np.float64), 1)


def test_runner_direct_api_and_exact_final_time(inputs, tmp_path):
    duration = 23.0
    method = 'fv1_hancock'
    config = replace(inputs, duration_s=duration, solver_method=method)
    prepared = prepare_run(config=config)
    output = tmp_path / 'result'
    result = execute_run(config=config, output=output)
    # Construct independently through the ordinary API, with identical resolved inputs.
    direct = create_model(
        terrain=prepared.terrain,
        solver_method=config.solver_method,
        manning_n=config.manning_n,
        infiltration=config.infiltration_mm_h / 3.6e6,
        rainfall_series=(prepared.times_s, prepared.rates_m_s),
        boundary_qx=prepared.qx,
        boundary_qy=prepared.qy,
        device='cpu',
    )
    direct.solver.set_rainfall_spatial_multiplier(multiplier=prepared.multiplier)
    for target in sample_targets(duration=duration, interval=config.interval_s):
        advance(model=direct, end_time=float(target))
    assert result['actual_final_time_s'] == duration
    samples = json.loads((output / 'diagnostics.json').read_text())
    assert samples[-1]['time_s'] == duration
    assert abs(samples[-1]['residual_m3']) < 1.0e-11
    with rasterio.open(output / 'final_depth.tif') as actual, rasterio.open(config.dem) as dem:
        assert actual.crs == dem.crs and actual.transform == dem.transform
        assert actual.units == ('m',)
        assert actual.tags()['quantity'] == 'final_water_depth'
        np.testing.assert_array_equal(actual=actual.read_masks(1)[::-1] > 0, desired=prepared.terrain.active)
        np.testing.assert_array_equal(
            actual=actual.read(1)[::-1][prepared.terrain.active],
            desired=direct.solver.get_water_depth()[prepared.terrain.active],
        )
    with rasterio.open(output / 'maximum_depth.tif') as maximum:
        np.testing.assert_array_equal(
            actual=maximum.read(1)[::-1][prepared.terrain.active],
            desired=direct.solver.get_max_water_depth()[prepared.terrain.active],
        )
    fresh = create_run_model(prepared=prepared)
    load_checkpoint(model=fresh, path=output / 'checkpoint.npz')
    np.testing.assert_array_equal(
        actual=fresh.solver.get_water_depth(), desired=direct.solver.get_water_depth()
    )
    status = json.loads((output / 'status.json').read_text())
    assert status['state'] == 'completed'
    metrics = json.loads((output / 'metrics.json').read_text())
    assert metrics['solver'] == direct.solver.numerical_configuration()['solver_method']
    expected_power = 'float32'
    assert metrics['precision']['state_storage'] == 'float64'
    assert metrics['precision']['manning_depth_power'] == expected_power
    assert metrics['precision'] == result['resolved']['precision'] == samples[-1]['precision']
    assert metrics['accepted_steps'] == direct.solver.steps
    assert metrics['actual_time_s'] == duration
    assert metrics['dt_mean_s'] == pytest.approx(duration / direct.solver.steps)
    assert 0.0 < metrics['dt_min_s'] <= metrics['dt_mean_s'] <= metrics['dt_max_s']
    assert metrics['hydraulic_seconds'] <= metrics['advance_wall_seconds'] <= metrics['worker_wall_seconds']
    assert status['metrics']['accepted_steps'] == metrics['accepted_steps']
    assert metrics['complete']
    assert (output / 'runtime.csv').is_file()


def test_invalid_rasters(inputs, tmp_path):
    with rasterio.open(inputs.dem) as source:
        values = np.ones(source.shape)
    path = tmp_path / 'bad.tif'
    write_field(path=path, config=inputs, values=values, shift=(1.0), crs=('EPSG:2193'))
    config = replace(inputs, distribution='map', multiplier=str(path))
    with pytest.raises(ValueError):
        prepare_run(config=config)


def test_failure_preserves_last_checkpoint(inputs, tmp_path, monkeypatch):
    import floodwarp.ui_runner as runner

    original_advance = runner.advance

    def fail_after_first(*, model, end_time):
        if end_time > 1.0:
            raise RuntimeError('deliberate second-sample failure')
        return original_advance(model=model, end_time=end_time)

    monkeypatch.setattr(target=runner, name='advance', value=fail_after_first)
    output = tmp_path / 'failed'
    with pytest.raises(RuntimeError, match='deliberate'):
        execute_run(config=replace(inputs, interval_s=1.0), output=output)
    status = json.loads((output / 'status.json').read_text())
    assert status['state'] == 'failed' and status['time_s'] == 1.0
    metrics = json.loads((output / 'metrics.json').read_text())
    assert not metrics['complete'] and metrics['actual_time_s'] == 1.0
    assert 'deliberate' in status['error']
    fresh = create_run_model(prepared=prepare_run(config=replace(inputs, interval_s=1.0)))
    load_checkpoint(model=fresh, path=output / 'checkpoint.npz')
    assert fresh.solver.time == 1.0


@pytest.fixture
def spatial_inputs(tmp_path):
    from rasterio.transform import from_origin

    dem = tmp_path / 'dem.tif'
    elevation = np.zeros((4, 5))
    elevation[0] = -9999.0
    with rasterio.open(
        dem,
        'w',
        driver='GTiff',
        width=5,
        height=4,
        count=1,
        dtype='float64',
        crs='EPSG:2193',
        transform=from_origin(west=1574940.0, north=5167275.0, xsize=5.0, ysize=5.0),
        nodata=-9999.0,
    ) as target:
        target.write(elevation, 1)
        target.update_tags(vertical_datum='NZVD2016', units='m')
    rain = tmp_path / 'rain.csv'
    rain.write_text('time_s,rainfall_m_s\n0,0.001\n1,0.001\n')
    return RunConfig(
        dem=str(dem),
        rainfall_csv=str(rain),
        output_parent=str(tmp_path),
        vertical_datum='NZVD2016',
        rainfall_units='seconds_m_s',
        rainfall_end='finite_support',
        duration_s=2.3,
        interval_s=1.0,
        boundary='closed',
        device='cpu',
    )


def test_explicit_boundary_stage_and_map_coordinates(spatial_inputs, tmp_path):
    path = tmp_path / 'boundaries.csv'
    path.write_text('axis,row,col,type,stage_m\nqy,3,2,stage,0.02\nqx,0,0,free,\n')
    prepared = prepare_run(
        config=replace(
            spatial_inputs, boundary='custom', boundary_csv=str(path), boundary_stage_datum='NZVD2016'
        )
    )
    assert prepared.qy[3, 2] == 3
    assert prepared.qy[3, 1] == 1
    assert prepared.summary['stage_faces'] == 1
    model = create_run_model(prepared=prepared)
    advance(model=model, end_time=0.1)
    assert diagnostics(model=model)['boundary_inflow'] > 0.0
    assert abs(diagnostics(model=model)['residual_m3']) < 1.0e-11
    features = boundary_features(terrain=prepared.terrain, qx=prepared.qx, qy=prepared.qy)
    stage = next(feature for feature in features['features'] if feature['properties']['closure'] == 'stage')
    from pyproj import Transformer

    converter = Transformer.from_crs(crs_from='EPSG:2193', crs_to='EPSG:4326', always_xy=True)
    expected = converter.transform(xx=1574940.0 + 10.0, yy=5167275.0 - 5.0)
    np.testing.assert_allclose(
        actual=stage['geometry']['coordinates'][0], desired=expected, rtol=0.0, atol=1.0e-10
    )
    overlay = map_overlay(terrain=prepared.terrain, values=prepared.terrain.elevation, label='Terrain')
    assert overlay['shape'][0] <= 768 and overlay['shape'][1] <= 768
    assert overlay['bounds'][0][0] < overlay['bounds'][1][0]
    assert overlay['display_crs'] == 'EPSG:3857'
    assert 'axis,row,col,type,stage_m' in boundary_template(terrain=prepared.terrain)
