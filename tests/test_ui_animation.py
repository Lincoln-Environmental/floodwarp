"""Recorded depth frame identity and read-only historical snapshots."""
import gzip
import json
from pathlib import Path
from shutil import copyfile
import threading
from urllib.error import HTTPError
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
from floodwarp import ui_runner
from floodwarp.model import model_time
from floodwarp.ui_runner import RunConfig, execute_run
from tests.test_ui_server import request_json


@pytest.mark.parametrize('record_frames', [False, True])
def test_saved_viewer_uses_recorded_depths_or_final_snapshot(tmp_path, record_frames, monkeypatch):
    assets = Path(floodwarp.__file__).parent / 'ui_assets/example'
    original = tmp_path / 'dem.tif'
    copyfile(src=assets / 'dem.tif', dst=original)
    rainfall = tmp_path / 'rainfall.csv'
    rainfall.write_text('time_s,rainfall_m_s\n0,0.01\n1,0\n')
    output = tmp_path / 'saved'
    config = RunConfig(dem=str(original), rainfall_csv=str(rainfall),
        rainfall_units='seconds_m_s', duration_s=2, interval_s=1, boundary='closed',
        output_parent=str(tmp_path), vertical_datum='local', device='cpu', record_frames=record_frames,
        animation_interval_s=0.4 if record_frames else None, checkpoint_interval_s=1.5 if record_frames else 0.)
    save_checkpoint = ui_runner.save_checkpoint
    checkpoint_times = []

    def record_checkpoint(*, model, path):
        checkpoint_times.append(model_time(model=model))
        save_checkpoint(model=model, path=path)

    monkeypatch.setattr(target=ui_runner, name='save_checkpoint', value=record_checkpoint)
    execute_run(config=config, output=output)
    assert checkpoint_times == ([0, 1.5, 2] if record_frames else [0, 1, 2])
    assert [row['time_s'] for row in json.loads((output / 'diagnostics.json').read_text())] == [1, 2]
    with rasterio.open(fp=original) as dem:
        saved_elevation_range = [float(dem.read(1, masked=True).min()), float(dem.read(1, masked=True).max())]
    if not record_frames:
        (output / 'terrain.tif').unlink()
        path = output / 'run_config.json'
        record = json.loads(path.read_text())
        # This run predates the independent terrain.tif receipt.
        record.pop('terrain_identity')
        path.write_text(json.dumps(record))
        with rasterio.open(fp=original, mode='r+') as dem:
            dem.write(dem.read(1) + 10, 1)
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
        assert run['recorded_animation'] is record_frames
        viewer = request_json(url=url + '/viewer/open', data=dict(id=run['id']), token=token)
        assert not viewer['local_nz_imagery']
        base = url + viewer['url'].removesuffix('index.html')
        with urlopen(url=url + viewer['url'], timeout=10) as response:
            assert b'Saved run in 3D' in response.read()
        manifest = request_json(url=base + 'data/manifest.json')
        assert run['terrain_provenance'] == manifest['terrain_provenance'] == 'checksum_verified'
        assert run['maps']['terrain']['range'] == saved_elevation_range
        assert manifest['elevation_range_m'] == saved_elevation_range
        assert manifest['solver_method'] == 'fv1_hancock'
        assert manifest['snapshot_only'] is (not record_frames)
        assert [frame['time_s'] for frame in manifest['frames']] == pytest.approx(
            [0, 0.4, 0.8, 1.2, 1.6, 2] if record_frames else [2])
        if record_frames:
            assert manifest['animation_interval_s'] == 0.4
            assert manifest['diagnostics']['time_s'] == [frame['time_s'] for frame in manifest['frames']]
            assert run['viewer_issue'] is None
        else:
            assert manifest['animation_issue'] == run['viewer_issue'] == '3D frame recording was off for this run.'
            assert run['hydrograph']['time_s'] == [1, 2]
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
        if not record_frames:
            # Corrupt the checkpoint bed under the original recorded hashes.
            checkpoint = output / 'checkpoint.npz'
            with np.load(file=checkpoint, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in saved.files}
            arrays['bed'] += 5
            np.savez(file=checkpoint, **arrays)
            depth_only = request_json(url=url + '/runs/open', data=dict(directory=str(output)), token=token)
            assert {'maximum', 'final'}.issubset(depth_only['maps'])
            assert 'terrain' not in depth_only['maps']
            assert depth_only['terrain_provenance'] == 'unavailable'
            assert depth_only['balance'] and not depth_only['viewer_available']
            assert 'checkpoint bed checksum differs' in depth_only['terrain_issue']
            assert 'DEM checksum differs' in depth_only['terrain_issue']
            assert 'verified terrain is unavailable' in depth_only['viewer_issue']
            with pytest.raises(HTTPError):
                request_json(url=url + '/viewer/open', data=dict(id=depth_only['id']), token=token)

            copyfile(src=assets / 'dem.tif', dst=original)
            verified = request_json(url=url + '/runs/open', data=dict(directory=str(output)), token=token)
            assert verified['maps']['terrain']['range'] == saved_elevation_range
            assert verified['viewer_available']

            # An early archive can retain the model bed without any receipt.
            archive = output / 'terrain.tif'
            copyfile(src=original, dst=archive)
            checkpoint.unlink()
            record['resolved']['inputs']['dem'].pop('sha256')
            path.write_text(json.dumps(record))
            with rasterio.open(fp=original, mode='r+') as dem:
                dem.write(dem.read(1) + 10, 1)
            legacy = request_json(url=url + '/runs/open', data=dict(directory=str(output)), token=token)
            assert legacy['terrain_provenance'] == 'archived_unverified'
            assert 'could not be verified' in legacy['terrain_issue']
            assert legacy['maps']['terrain']['range'] == saved_elevation_range
            assert legacy['balance'] and legacy['viewer_available']
            viewer = request_json(url=url + '/viewer/open', data=dict(id=legacy['id']), token=token)
            manifest = request_json(url=url + viewer['url'].removesuffix('index.html') + 'data/manifest.json')
            assert manifest['terrain_provenance'] == 'archived_unverified'
            assert manifest['terrain_warning'] == legacy['terrain_issue']
            assert manifest['elevation_range_m'] == saved_elevation_range
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
