"""Recorded depth frame identity and read-only historical snapshots."""
import gzip
import json
from pathlib import Path
import threading
from urllib.request import urlopen

import numpy as np
import pytest

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('pyogrio')
pytest.importorskip('matplotlib')
pytest.importorskip('shapely')
pytest.importorskip('pyproj')

import floodwarp
from floodwarp.ui import make_server
from floodwarp.ui_runner import RunConfig, execute_run
from tests.test_ui_server import request_json


@pytest.mark.parametrize('record_frames', [False, True])
def test_saved_viewer_uses_recorded_depths_or_final_snapshot(tmp_path, record_frames):
    assets = Path(floodwarp.__file__).parent / 'ui_assets/example'
    rainfall = tmp_path / 'rainfall.csv'
    rainfall.write_text('time_s,rainfall_m_s\n0,0.01\n1,0\n')
    output = tmp_path / 'saved'
    config = RunConfig(dem=str(assets / 'dem.tif'), rainfall_csv=str(rainfall),
        rainfall_units='seconds_m_s', duration_s=2, interval_s=1, boundary='closed',
        output_parent=str(tmp_path), vertical_datum='local', device='cpu', record_frames=record_frames)
    execute_run(config=config, output=output)
    if not record_frames:
        (output / 'terrain.tif').unlink()
        path = output / 'run_config.json'
        record = json.loads(path.read_text())
        record['config']['dem'] = str(tmp_path / 'moved-dem.tif')
        path.write_text(json.dumps(record))
    before = {path.relative_to(output) for path in output.rglob('*')}
    assert (output / 'viewer').exists() == record_frames
    server = make_server(port=0, initial_directory=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        token = request_json(url=url + '/bootstrap')['token']
        run = request_json(url=url + '/runs/open', data=dict(directory=str(output)), token=token)
        assert run['viewer_available']
        viewer = request_json(url=url + '/viewer/open', data=dict(id=run['id']), token=token)
        assert not viewer['local_nz_imagery']
        base = url + viewer['url'].removesuffix('index.html')
        with urlopen(url=url + viewer['url'], timeout=10) as response:
            assert b'Saved run in 3D' in response.read()
        manifest = request_json(url=base + 'data/manifest.json')
        assert manifest['solver_method'] == 'fv1_hancock'
        assert manifest['snapshot_only'] is (not record_frames)
        assert [frame['time_s'] for frame in manifest['frames']] == ([0, 1, 2] if record_frames else [2])
        resource = manifest['frames'][-1]
        with urlopen(url=base + resource['path'], timeout=10) as response:
            payload = gzip.decompress(response.read())
        with rasterio.open(fp=output / 'final_depth.tif') as final:
            depth = final.read(1, masked=True).filled(0)[::-1].astype('<f4')
            displayed = np.frombuffer(payload, dtype='<f4', count=depth.size).reshape(depth.shape)
            np.testing.assert_array_equal(actual=displayed, desired=depth)
        coords = request_json(url=base + 'api/map-coordinates')
        assert coords['available']
        assert coords['metadata']['shape'] == [*manifest['grid']['shape'], 2]
        assert not request_json(url=base + 'api/imagery')['available']
        assert {path.relative_to(output) for path in output.rglob('*')} == before
        assert server.app.process is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
