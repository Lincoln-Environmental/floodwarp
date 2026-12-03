"""Read-only run discovery and parity through the reviewed HTTP launch."""
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copytree
import threading
import time
from urllib.error import HTTPError

import numpy as np
import pytest

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('pyogrio')
pytest.importorskip('matplotlib')
pytest.importorskip('shapely')
pytest.importorskip('pyproj')

import floodwarp
from floodwarp.model import advance, checkpoint_identity, create_model, diagnostics
from floodwarp.ui import make_server
from floodwarp import ui_nz
from floodwarp.ui_nz import reviewed_plan
from floodwarp.ui_runner import RunConfig, prepare_run
from tests.test_ui_server import request_json


def wait_for_run(*, url, output):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = request_json(url=url + '/status')
        if status['state'] == 'completed':
            return status
        if status['state'] == 'failed':
            pytest.fail((output / 'run.log').read_text())
        time.sleep(0.05)
    pytest.fail('Reviewed UI run did not complete')


def test_reviewed_run_matches_direct_and_reopens_after_restart(tmp_path, monkeypatch):
    def missing_nz_dependency(module):
        return None

    monkeypatch.setattr(ui_nz, "find_spec", missing_nz_dependency)
    assets = Path(floodwarp.__file__).parent / 'ui_assets/example'
    rainfall = tmp_path / 'rainfall.csv'
    rainfall.write_text('time_s,rainfall_m_s\n0,0.01\n1,0\n')
    config = RunConfig(
        dem=str(assets / 'dem.tif'), domain=str(assets / 'domain.tif'), domain_mode='raster',
        multiplier=str(assets / 'multiplier.tif'), distribution='map', rainfall_csv=str(rainfall),
        rainfall_units='seconds_m_s', duration_s=2, interval_s=1, boundary='closed',
        output_parent=str(tmp_path), vertical_datum='local', device='cpu',
    )
    server = make_server(port=0, initial_directory=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        boot = request_json(url=url + '/bootstrap')
        assert not boot['nz_available']
        preview = request_json(url=url + '/validate', data=asdict(config), token=boot['token'])
        assert preview['summary']['solver'] == 'fv1_hancock'
        assert preview['boundary_geojson']['counts']['closed'] > 0
        launch = request_json(url=url + '/run-reviewed', token=boot['token'],
                              data=dict(review_id=preview['review_id']))
        output = Path(launch['output'])
        wait_for_run(url=url, output=output)
        assert not (output / 'viewer').exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    prepared = prepare_run(config=config)
    direct = create_model(terrain=prepared.terrain, solver_method='fv1_hancock',
                          rainfall_series=(prepared.times_s, prepared.rates_m_s),
                          manning_n=prepared.roughness, infiltration=prepared.infiltration,
                          boundary_qx=prepared.qx, boundary_qy=prepared.qy, device='cpu')
    direct.solver.set_rainfall_spatial_multiplier(multiplier=prepared.multiplier)
    # Include the local-UI input identity on the independent direct model.
    ui_identity = checkpoint_identity(model=direct)
    with np.load(file=output / 'checkpoint.npz', allow_pickle=False) as archive:
        worker_identity = json.loads(str(archive['_direct_manifest']))['identity']
    for field in ('active', 'bx', 'by', 'sx', 'sy'):
        assert worker_identity['fields'][field] == ui_identity['fields'][field]
    assert worker_identity['forcing'] == ui_identity['forcing']
    assert worker_identity['numerical'] == ui_identity['numerical']
    for end in (1., 2.):
        advance(model=direct, end_time=end)
    with rasterio.open(fp=output / 'maximum_depth.tif') as raster:
        active = raster.read_masks(1)[::-1] > 0
        np.testing.assert_array_equal(actual=active, desired=prepared.terrain.active)
        np.testing.assert_array_equal(actual=raster.read(1)[::-1][active],
                                      desired=direct.solver.get_max_water_depth()[active])
    actual = json.loads((output / 'diagnostics.json').read_text())[-1]
    expected = diagnostics(model=direct)
    for field in ('rain', 'infiltration', 'storage_m3', 'residual_m3', 'boundary_inflow', 'boundary_outflow'):
        assert actual[field] == expected[field]

    legacy = tmp_path / 'older-run'
    copytree(src=output, dst=legacy)
    (legacy / 'map.json').unlink()
    (legacy / 'metrics.json').unlink()
    legacy_record = json.loads((legacy / 'run_config.json').read_text())
    legacy_record['config'].pop('solver_method')
    legacy_record.pop('numerical')
    legacy_record['resolved'].pop('solver')
    (legacy / 'run_config.json').write_text(json.dumps(legacy_record))
    server = make_server(port=0, initial_directory=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        token = request_json(url=url + '/bootstrap')['token']
        catalogue = request_json(url=url + '/runs/catalogue', data=dict(parent=str(tmp_path)), token=token)
        assert {feature['properties']['directory'] for feature in catalogue['features']} == {str(output), str(legacy)}
        result = request_json(url=url + '/runs/open', data=dict(directory=str(legacy)), token=token)
        assert result['summary']['solver_method'] == 'fv1'
        assert result['summary']['duration_s'] == 2
        assert result['viewer_available']
        assert result['maps']['maximum']['png'] and result['maps']['final']['png']
        assert result['hydrograph']['time_s'] == [1, 2]
        assert result['balance']['rain'][-1] == expected['rain']
        extent = request_json(url=url + '/runs/inundation',
                              data=dict(id=result['id'], threshold_m=0.001), token=token)
        wet = prepared.terrain.active & (direct.solver.get_max_water_depth() >= 0.001)
        assert extent['cells'] == int(np.count_nonzero(wet))
        assert extent['area_m2'] == extent['cells'] * prepared.terrain.dx * prepared.terrain.dy
        with pytest.raises(HTTPError):
            request_json(url=url + f'/runs/file?id={result["id"]}&name=../rainfall.csv')
        assert request_json(url=url + '/status')['state'] == 'idle'
        assert server.app.process is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_nz_plan_uses_current_defaults_and_retains_exported_identifiers(tmp_path):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(
        model_hash='fixture', coverage=dict(terrain_missing_active_cells=0),
        source_manifest=dict(vertical_datum='NZVD2016'),
        boundary_assumption='Closed divides and FREE receiving outlet',
        config=dict(dem='terrain.tif', rainfall_csv='storm.csv', output_parent='/old',
                    vertical_datum='NZVD2016', numerical_profile='nz_dry_wet',
                    boundary='custom', boundary_csv='faces.csv', boundary_series_json='levels.json',
                    culverts_json=''),
    )))
    config, context = reviewed_plan(path=plan, output_parent=tmp_path, device='cpu')
    assert config.solver_method == 'fv1_hancock'
    assert config.numerical_profile == 'ordinary'
    assert config.boundary_csv == 'faces.csv' and config.boundary_series_json == 'levels.json'
    assert context['boundary_assumption'] == 'Closed divides and FREE receiving outlet'
    assert context['preparation_source']['sha256']
    assert context['source_manifest']['vertical_datum'] == 'NZVD2016'
