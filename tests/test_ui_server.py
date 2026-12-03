"""Local HTTP controls; physical browser execution is recorded separately."""
from dataclasses import asdict
import json
from pathlib import Path
from signal import SIGSEGV
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

pytest.importorskip('pyogrio')
pytest.importorskip('matplotlib')
from floodwarp.ui import make_server
from floodwarp.ui_runner import RunConfig, create_run_model, prepare_run
from floodwarp.ui_worker import run_request


def request_json(*, url, data=None, token=None, host=None):
    headers = {}
    if token is not None:
        headers['X-FloodWarp-Token'] = token
    if host is not None:
        headers['Host'] = host
    payload = None if data is None else json.dumps(data).encode()
    request = Request(url=url, data=payload, headers=headers)
    with urlopen(url=request, timeout=30.) as response:
        return json.load(fp=response)


@pytest.mark.parametrize(("submitted_method", "bed", "bound", "revision"), [
    ("fv1", "limited_linear", "trace_envelope", 2),
    (None, "constant", "doubled", 0),
])
def test_local_requests_and_duplicate_start(tmp_path, monkeypatch, submitted_method, bed, bound, revision):
    import floodwarp.ui as ui
    import floodwarp.ui_worker as worker
    import floodwarp
    assets = Path(floodwarp.__file__).parent/'ui_assets/example'
    server = make_server(port=0, initial_directory=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'

    class RunningProcess:
        def __init__(self):
            from io import BytesIO
            self.stdin = BytesIO()
            self.exited = threading.Event()
            self.stop_count = 0
            self.exit_code = -15

        def poll(self):
            return self.exit_code if self.exited.is_set() else None

        def terminate(self):
            self.stop_count += 1

        def wait(self, *, timeout=None):
            assert self.exited.wait(timeout=timeout)
            return self.poll()

    def launch_process(*, args, stdin, stdout, stderr, start_new_session):
        assert args[1:5] == ['-X', 'faulthandler', '-m', 'floodwarp.ui_worker']
        return RunningProcess()

    def verify_worker(*, config, output, expected_inputs, expected_signature, managed_worker):
        prepared = prepare_run(config=config)
        assert prepared.summary['inputs'] == expected_inputs
        if expected_signature is not None:
            assert prepared.summary['prepared_signature'] == expected_signature
        solver = create_run_model(prepared=prepared).solver
        assert solver.numerical_configuration()['solver_method'] == 'fv1'
        assert solver.cfl == 0.4
        assert solver.bed_reconstruction == bed
        assert solver.cfl_depth_bound == bound
        assert solver.cfl_trace_revision == revision

    monkeypatch.setattr(target=ui.subprocess, name='Popen', value=launch_process)
    monkeypatch.setattr(target=worker, name='execute_run', value=verify_worker)
    try:
        boot = request_json(url=url+'/bootstrap')
        assert boot['defaults']['manning_n'] == .03
        assert boot['defaults']['solver_method'] == 'fv1_hancock'
        with pytest.raises(HTTPError):
            request_json(url=url+'/browse', data=dict(path=str(tmp_path)))
        with pytest.raises(HTTPError):
            request_json(url=url+'/bootstrap', host='untrusted.example')
        config = RunConfig(dem=str(assets/'dem.tif'), rainfall_csv=str(assets/'rainfall.csv'),
            output_parent=str(tmp_path), vertical_datum='local', device='cpu', solver_method='fv1')
        request = asdict(config)
        for name in ('bed_reconstruction', 'cfl_depth_bound', 'cfl_trace_revision'):
            del request[name]
        if submitted_method is None:
            del request['solver_method']
        expected = dict(bed_reconstruction=bed, cfl_depth_bound=bound, cfl_trace_revision=revision)
        preview = request_json(url=url+'/validate', data=request, token=boot['token'])
        assert preview['summary']['solver'] == 'fv1'
        settings = preview['summary']['numerical_defaults']
        assert settings['cfl'] == 0.4
        assert {name: settings[name] for name in expected} == expected
        assert preview['domain_geojson']['type'] in ('Polygon', 'MultiPolygon')
        assert set(preview['review_layers']) == {'roughness', 'rainfall', 'infiltration'}
        with pytest.raises(HTTPError):
            request_json(url=url+'/run-reviewed', data=dict(review_id='expired'), token=boot['token'])
        first = request_json(url=url+'/run', data=request, token=boot['token'])
        request_path = Path(first['output'])/'request.json'
        saved = json.loads(request_path.read_text())
        assert saved['config']['solver_method'] == 'fv1'
        assert {name: saved['config'][name] for name in expected} == expected
        run_request(request_path=request_path)
        if submitted_method is None:
            legacy_path = tmp_path/'legacy_request.json'
            legacy_path.write_text(json.dumps(dict(config=request, inputs=saved['inputs'])))
            run_request(request_path=legacy_path)
        assert first['state'] == 'running'
        with pytest.raises(HTTPError):
            request_json(url=url+'/run', data=request, token=boot['token'])
        assert len(list(tmp_path.glob('floodwarp-*'))) == 1
        (Path(first['output'])/'checkpoint.npz.incomplete.npz').write_bytes(b'incomplete')
        assert 'checkpoint.npz.incomplete.npz' not in request_json(url=url+'/status')['files']
        assert request_json(url=url+'/status')['output'] == first['output']
        assert request_json(url=url+'/bootstrap')['validated'] is not None

        output = Path(first['output'])
        checkpoint = output/'checkpoint.npz'
        checkpoint.write_bytes(b'previous complete checkpoint')
        (output/'maximum_depth.tif').write_bytes(b'interrupted final output')
        process = server.app.process
        with pytest.raises(HTTPError):
            request_json(url=url+'/stop', data=dict(output=str(output)))
        with pytest.raises(HTTPError):
            request_json(url=url+'/stop', data=dict(output=str(tmp_path/'previous')), token=boot['token'])
        assert process.stop_count == 0
        try:
            for _ in range(2):
                stopping = request_json(url=url+'/stop', data=dict(output=str(output)), token=boot['token'])
                assert stopping['state'] == 'stopping'
                assert not stopping['can_stop']
            assert process.stop_count == 1
        finally:
            process.exited.set()
        stopped = request_json(url=url+'/status')
        assert stopped['state'] == 'stopped' and stopped['error'] is None
        assert json.loads((output/'status.json').read_text())['state'] == 'stopped'
        assert checkpoint.read_bytes() == b'previous complete checkpoint'
        assert 'checkpoint.npz' in stopped['files']
        assert 'maximum_depth.tif' not in stopped['files']
        assert request_json(url=url+'/stop', data=dict(output=str(output)), token=boot['token'])['state'] == 'stopped'
        assert request_json(url=url+'/run', data=request, token=boot['token'])['output'] != str(output)
        crashed = server.app.process
        (server.app.output/'maximum_depth.tif').write_bytes(b'partial')
        crashed.exit_code = -SIGSEGV
        crashed.exited.set()
        failure = request_json(url=url+'/status')
        assert 'maximum_depth.tif' not in failure['files']
        assert failure['state'] == 'failed' and 'SIGSEGV' in failure['error'] and 'run.log' in failure['error']
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.)


def test_ide_launch_resolves_project_root_and_rejects_empty_archive(tmp_path):
    from floodwarp.ui import LocalApplication
    from floodwarp.ui_presets import find_orton_archive
    project = tmp_path/'project'
    source = project/'src/floodwarp'
    source.mkdir(parents=True)
    (source/'ui.py').write_text('# source marker\n')
    (project/'pyproject.toml').write_text('[project]\nname="floodwarp"\n')
    archive = project/'outputs/release/orton_bradley_v0.1.0'
    (archive/'inputs').mkdir(parents=True)
    (archive/'outputs').mkdir()
    (archive/'inputs/inputs_f64.bin').write_bytes(b'packet marker')
    (archive/'outputs/orton_bradley_dem_5m.tif').write_bytes(b'terrain marker')
    app = LocalApplication(initial_directory=source)
    assert app.initial_directory == project
    assert app.default_output_parent == project/'outputs'
    assert find_orton_archive(directory=source) == str(archive)
    with pytest.raises(ValueError, match='Choose the extracted'):
        app.load_orton(directory='', output_parent=str(project/'outputs'))


def test_wrong_archive_directory_has_actionable_error(tmp_path):
    from floodwarp.ui_presets import convert_orton_inputs
    with pytest.raises(ValueError, match='not the Python source folder'):
        convert_orton_inputs(directory=tmp_path, output=tmp_path/'converted', expected_digests={'DATA_LICENSE.md':'expected'})
    assert not (tmp_path/'converted').exists()


def test_server_close_reaps_workers_and_restart_hides_partial_results(tmp_path, monkeypatch):
    """Exercise close with both worker types live and an unpublished depth raster."""
    import subprocess
    import sys
    import floodwarp
    from floodwarp.ui_nz import NZPreparation
    from floodwarp.ui_saved import saved_status

    server = make_server(port=0, initial_directory=tmp_path, nz_python=sys.executable)
    assets = Path(floodwarp.__file__).parent / 'ui_assets/example'
    config = RunConfig(dem=str(assets/'dem.tif'), rainfall_csv=str(assets/'rainfall.csv'),
                       output_parent=str(tmp_path), vertical_datum='local', device='cpu')

    def wait_for_stop(self, *, action, arguments):
        return [sys.executable, '-c', 'import time; time.sleep(90)']

    monkeypatch.setattr(target=NZPreparation, name='worker_arguments', value=wait_for_stop)
    try:
        server.app.nz.start(request=dict(action='prepare', root=str(tmp_path), output_parent=str(tmp_path)))
        server.app.start(config=config)
        output = server.app.output
        (output/'maximum_depth.tif').write_bytes(b'incomplete')
    finally:
        server.server_close()
    assert isinstance(server.app.process, subprocess.Popen)
    assert server.app.process.poll() is not None
    assert server.app.nz.job['process'].poll() is not None
    assert json.loads((server.app.nz.job['directory']/'status.json').read_text())['state'] == 'stopped'
    assert json.loads((output/'status.json').read_text())['state'] == 'stopped'
    with make_server(port=0, initial_directory=tmp_path) as restarted:
        assert restarted.app.status()['state'] == 'idle'
        with pytest.raises(ValueError, match='completed'):
            saved_status(directory=output)
