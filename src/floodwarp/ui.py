"""Single-user localhost interface. Launch with python -m floodwarp.ui."""
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import mimetypes
import os
from pathlib import Path
import secrets
import signal
import shutil
from signal import SIGSEGV
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from floodwarp.ui_runner import (RunConfig, available_devices, create_run_directory,
    prepare_run, resolved_run_config, write_json)
from floodwarp.ui_fields import boundary_template
from floodwarp.ui_area import AREA_SOURCE_SUFFIXES, inspect_area_source, prepare_area_source
from floodwarp.ui_review import preparation_review
from floodwarp.ui_nz import NZPreparation, nz_setup_error, nz_review_context, reviewed_plan
from floodwarp.ui_saved import PRODUCTS, SavedRuns, completed_runs, inundation_result, read_document, run_product
from floodwarp.ui_animation import SavedViewers, viewer_resource
from floodwarp.viewer_maps import viewer_map_coordinates
from floodwarp.ui_presets import (
    ORTON_NATIVE_RESOLUTION_M, find_orton_archive, prepare_orton_bradley, preset_catalog, ui_start_directory,
)


STOP_TIMEOUT_S = 5
STOPPED_PRODUCTS = ('checkpoint.npz', 'water_balance.csv', 'boundary_flow.csv', 'runtime.csv',
                    'diagnostics.json', 'metrics.json', 'run_config.json', 'preparation.json', 'run.log')


class LocalApplication:
    def __init__(self, *, initial_directory, nz_python=None, nz_aerial=None):
        initial_directory = ui_start_directory(directory=initial_directory)
        self.token = secrets.token_urlsafe(32)
        self.initial_directory = initial_directory
        self.default_output_parent = initial_directory/'outputs' if (initial_directory/'outputs').is_dir() else initial_directory
        self.lock = threading.RLock()
        self.closed = False
        self.process = None
        self.stop_requested = False
        self.output = None
        self.started = None
        self.validated = None
        self.default_config = None
        self.orton_resolution_m = ORTON_NATIVE_RESOLUTION_M
        self.template = None
        self.saved_runs = SavedRuns()
        self.viewers = SavedViewers()
        self.nz_setup_error = None if nz_python else nz_setup_error()
        self.nz = None if self.nz_setup_error else NZPreparation(python=nz_python or sys.executable)
        self.nz_aerial = Path(nz_aerial).expanduser().resolve() if nz_aerial else None

    def validate(self, *, config):
        with self.lock:
            return self.validate_locked(config=config)

    def validate_locked(self, *, config, context=None):
        prepared = prepare_run(config=config)
        if context is not None and 'nz_execution' in context:
            context = nz_review_context(context=context, prepared=prepared)
        result = preparation_review(prepared=prepared, context=context)
        result['review_id'] = secrets.token_urlsafe(18)
        self.template = boundary_template(terrain=prepared.terrain)
        if context is None:
            self.default_config = asdict(config)
        self.validated = dict(config=asdict(config), result=result, context=context)
        return result

    def launch_reviewed(self, *, identifier):
        with self.lock:
            if self.validated is None or self.validated['result']['review_id'] != identifier:
                raise ValueError('Review the current model before launching')
            return self.start(config=RunConfig(**self.validated['config']))

    def nz_adapter(self):
        if self.closed:
            raise ValueError('The local server is closing')
        if self.nz is None:
            raise ValueError(self.nz_setup_error)
        return self.nz

    def load_orton(self, *, directory, output_parent, resolution_m=ORTON_NATIVE_RESOLUTION_M):
        with self.lock:
            if not directory.strip():
                raise ValueError('Choose the extracted Orton Bradley v0.1.0 archive directory using Browse')
            source, parent = Path(directory).expanduser().resolve(), Path(output_parent).expanduser().resolve()
            if not parent.is_dir():
                raise ValueError('Choose an existing output parent directory for the prepared input set')
            # An explicit reload verifies checksums even when the form was
            # previously loaded. Existing prepared fields are not decoded again.
            result = prepare_orton_bradley(directory=source, output_parent=parent, resolution_m=resolution_m)
            self.orton_resolution_m = resolution_m
            self.default_config = result['config']
            return result

    def start(self, *, config):
        with self.lock:
            if self.closed:
                raise ValueError('The local server is closing')
            if self.process is not None:
                if self.process.poll() is None:
                    raise ValueError('A run is already active; wait for it to finish')
                self.status()
            if self.validated is None or self.validated['config'] != asdict(config):
                self.validate(config=config)
            summary = self.validated['result']['summary']
            inputs = summary['inputs']
            self.output = create_run_directory(parent=Path(config.output_parent).expanduser())
            self.started = time.monotonic()
            self.stop_requested = False
            options = resolved_run_config(config=config, summary=summary)
            options['device'] = summary['device']
            write_json(path=self.output/'request.json', value=dict(
                config=options, inputs=inputs, prepared_signature=summary['prepared_signature']))
            if self.validated['context'] is not None:
                write_json(path=self.output/'preparation.json', value=self.validated['context'])
            write_json(path=self.output/'status.json', value=dict(state='running', time_s=0.,
                end_time_s=config.duration_s, elapsed_s=0., output=str(self.output), error=None))
            self.process = None
            try:
                with (self.output/'run.log').open('wb') as log:
                    self.process = subprocess.Popen(args=[sys.executable, '-X', 'faulthandler', '-m', 'floodwarp.ui_worker',
                        str(self.output/'request.json'), '--owned'], stdin=subprocess.PIPE, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            except Exception as error:
                write_json(path=self.output/'status.json', value=dict(state='failed', error=str(error),
                    output=str(self.output), time_s=0., end_time_s=config.duration_s, elapsed_s=0.))
                raise
            threading.Thread(target=self.watch_exit, kwargs=dict(process=self.process), daemon=True).start()
            return self.status()

    def watch_exit(self, *, process):
        """Persist a native exit even when the browser has disconnected.

        :param process: Hydraulic subprocess originally launched for this run.
        """
        process.wait()
        with self.lock:
            if self.process is process:
                self.status()
        process.stdin.close()

    def close(self):
        """Stop and reap the workers before the server releases their records."""
        with self.lock:
            self.closed = True
            if self.process is not None:
                if self.process.poll() is None:
                    self.stop_requested = True
                    self.process.terminate()
                    self.wait_for_stop(process=self.process)
                self.status()
            if self.nz is not None:
                self.nz.close()

    def stop(self, *, output):
        with self.lock:
            if self.output is None or output != str(self.output):
                raise ValueError('This Stop request does not match the current run')
            status = self.status()
            if not status['can_stop']:
                return status
            self.process.terminate()
            self.stop_requested = True
            threading.Thread(target=self.wait_for_stop, kwargs=dict(process=self.process), daemon=True).start()
            return self.status()

    def wait_for_stop(self, *, process):
        try:
            process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        with self.lock:
            if self.process is process:
                self.status()

    def status(self):
        with self.lock:
            if self.output is None:
                return dict(state='idle')
            path = self.output/'status.json'
            code = self.process.poll() if self.process is not None else None
            status = json.loads(path.read_text())
            if self.process is not None:
                if code is None:
                    status['elapsed_s'] = time.monotonic() - self.started
                    if self.stop_requested and status['state'] in ('running', 'finishing'):
                        status['state'] = 'stopping'
                elif status['state'] in ('running', 'finishing') or (code and status['state'] == 'completed'):
                    if code == 0 and status['state'] == 'finishing':
                        status['state'] = 'completed'
                    elif self.stop_requested:
                        status.update(state='stopped', elapsed_s=time.monotonic() - self.started, error=None)
                    else:
                        reason = 'crashed with SIGSEGV' if code == -SIGSEGV else f'exited with code {code}'
                        status.update(state='failed', error=f'Worker {reason}. See run.log for details.')
                    write_json(path=path, value=status)
            if status['state'] == 'finishing':
                status['state'] = 'running'
            status['can_stop'] = status['state'] == 'running' and self.process is not None
            # A worker stopped during final output can leave unpublished rasters.
            products = PRODUCTS if status['state'] == 'completed' else STOPPED_PRODUCTS
            status['files'] = [name for name in products if (self.output/name).is_file()]
            return status


def directory_listing(*, path):
    directory = path.expanduser().resolve()
    if not directory.is_dir():
        directory = directory.parent
    entries = []
    for child in directory.iterdir():
        if not child.name.startswith('.') and (child.is_dir() or child.suffix.lower() in (*AREA_SOURCE_SUFFIXES, '.gpkg', '.geojson', '.csv')):
            entries.append(dict(name=child.name, path=str(child), directory=child.is_dir()))
    return dict(path=str(directory), parent=str(directory.parent), entries=sorted(entries, key=entry_key))


def entry_key(entry):
    return (not entry['directory'], entry['name'].lower())


class LocalHandler(BaseHTTPRequestHandler):
    def respond(self, *, status=200, data, content_type='application/json', download=None, viewer_document=False):
        body = json.dumps(data).encode() if content_type == 'application/json' else data
        self.send_response(code=status)
        self.send_header(keyword='Content-Type', value=content_type)
        self.send_header(keyword='Content-Length', value=str(len(body)))
        self.send_header(keyword='Cache-Control', value='no-store')
        self.send_header(keyword='X-Content-Type-Options', value='nosniff')
        ancestors = "'self'" if viewer_document else "'none'"
        self.send_header(keyword='Content-Security-Policy',
            value="default-src 'self'; img-src 'self' data: https://tile.openstreetmap.org; "
                  "connect-src 'self' https://tile.openstreetmap.org; style-src 'self' 'unsafe-inline'; "
                  f"script-src 'self'; frame-ancestors {ancestors}")
        if download:
            self.send_header(keyword='Content-Disposition', value=f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, *, path, attachment=True):
        self.send_response(code=200)
        self.send_header(keyword='Content-Type', value=mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header(keyword='Content-Length', value=str(path.stat().st_size))
        self.send_header(keyword='Cache-Control', value='no-store')
        self.send_header(keyword='X-Content-Type-Options', value='nosniff')
        if attachment and path.suffix != '.png':
            self.send_header(keyword='Content-Disposition', value=f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open('rb') as stream:
            shutil.copyfileobj(fsrc=stream, fdst=self.wfile)

    def viewer_get(self, *, path, assets):
        identifier, _, relative = path.removeprefix('/viewer/').partition('/')
        app = self.server.app
        session = app.viewers.session(identifier=identifier)
        if relative == 'api/map-coordinates':
            with app.viewers.lock:
                self.respond(data=viewer_map_coordinates(output=session['temporary']))
        elif relative == 'api/imagery':
            try:
                metadata = read_document(path=viewer_resource(session=session, relative='data/aerial.json'))
            except ValueError:
                metadata = None
            self.respond(data=dict(available=bool(metadata), metadata=metadata))
        elif relative.startswith('data/'):
            self.send_file(path=viewer_resource(session=session, relative=relative), attachment=False)
        else:
            assets = assets / 'viewer'
            resource = (assets / (relative or 'index.html')).resolve()
            if not resource.is_relative_to(assets.resolve()) or not resource.is_file():
                raise ValueError('Unknown viewer asset')
            self.respond(data=resource.read_bytes(),
                         content_type=mimetypes.guess_type(resource.name)[0] or 'application/octet-stream',
                         viewer_document=resource.name == 'index.html')

    def check_local(self):
        expected = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != expected:
            raise ValueError('Use the printed 127.0.0.1 URL')
        origin = self.headers.get('Origin')
        if origin and origin != 'http://' + expected:
            raise ValueError('Cross-origin requests are disabled')

    def do_GET(self):
        try:
            self.check_local()
            parsed = urlsplit(self.path)
            app = self.server.app
            assets = Path(__file__).with_name('ui_assets')
            if parsed.path in ('/', '/app.js', '/style.css', '/map.js', '/area.js', '/results.js', '/nz.js',
                               '/leaflet.js', '/leaflet.css'):
                name = 'index.html' if parsed.path == '/' else parsed.path[1:]
                self.respond(data=(assets/name).read_bytes(), content_type=mimetypes.guess_type(name)[0])
            elif parsed.path == '/bootstrap':
                defaults = asdict(RunConfig(dem='', rainfall_csv='', output_parent=str(app.default_output_parent), vertical_datum='local'))
                ordinary_defaults = dict(defaults)
                if app.default_config is not None:
                    defaults = app.default_config
                example = assets/'example'
                self.respond(data=dict(token=app.token, directory=str(app.initial_directory),
                    defaults=defaults, ordinary_defaults=ordinary_defaults, devices=available_devices(),
                    nz_available=app.nz is not None, nz_setup_message=app.nz_setup_error, map_area_available=True, has_configuration=app.default_config is not None,
                    orton_directory=find_orton_archive(directory=app.initial_directory), orton_catalog=preset_catalog(),
                    orton_resolution_m=app.orton_resolution_m,
                    validated=None if app.validated is None else app.validated['result'],
                    example=dict(dem=str(example/'dem.tif'), domain=str(example/'domain.tif'),
                        rainfall_csv=str(example/'rainfall.csv'), multiplier=str(example/'multiplier.tif'))))
            elif parsed.path == '/boundary-template':
                if app.template is None:
                    raise ValueError('Validate the terrain/domain before downloading its face template')
                self.respond(data=app.template.encode(), content_type='text/csv', download='boundary_faces.csv')
            elif parsed.path == '/status':
                self.respond(data=app.status())
            elif parsed.path == '/nz/coastline':
                app.nz_adapter()
                from floodwarp.nz.coastal import coastline_viewport

                query = parse_qs(parsed.query)
                bounds = [float(value) for value in query.get('bounds', [''])[0].split(',')]
                self.respond(data=coastline_viewport(root=query.get('root', [''])[0], bounds=bounds))
            elif parsed.path.startswith('/nz/hillshade/'):
                app.nz_adapter()
                from floodwarp.nz.hillshade import hillshade_tile

                parts = parsed.path.split('/')
                if len(parts) != 7 or not parts[6].endswith('.png'):
                    raise ValueError('Invalid NZ hillshade tile URL')
                root = Path(parse_qs(parsed.query).get('root', [''])[0]).expanduser().resolve()
                data = hillshade_tile(root=root, cache_root=app.default_output_parent/'nz_map_cache'/'hillshade',
                                      resolution=float(parts[3]), z=int(parts[4]), x=int(parts[5]), y=int(parts[6][:-4]))
                self.respond(data=data, content_type='image/png')
            elif parsed.path == '/nz/job':
                with app.lock:
                    identifier = parse_qs(parsed.query).get('job_id', [None])[0]
                    self.respond(data=app.nz_adapter().status(identifier=identifier))
            elif parsed.path == '/runs/file':
                query = parse_qs(parsed.query)
                directory = app.saved_runs.directory(identifier=query.get('id', [''])[0])
                self.send_file(path=run_product(directory=directory, name=query.get('name', [''])[0]))
            elif parsed.path.startswith('/viewer/'):
                self.viewer_get(path=parsed.path, assets=assets)
            elif parsed.path == '/example.csv':
                self.respond(data=(assets/'rainfall.csv').read_bytes(), content_type='text/csv', download='rainfall.csv')
            elif parsed.path == '/result':
                name = parse_qs(parsed.query).get('name', [''])[0]
                files = app.status().get('files', [])
                if name not in files or Path(name).name != name:
                    raise ValueError('Result unavailable')
                self.send_file(path=app.output/name)
            else:
                self.respond(status=404, data=dict(error='Not found'))
        except (ValueError, OSError) as error:
            self.respond(status=400, data=dict(error=str(error)))

    def do_POST(self):
        try:
            self.check_local()
            if not secrets.compare_digest(self.headers.get('X-FloodWarp-Token', ''), self.server.app.token):
                raise ValueError('Invalid local request token; reload the page')
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 65536:
                raise ValueError('Invalid request size')
            request = json.loads(self.rfile.read(length))
            app = self.server.app
            if self.path == '/browse':
                result = directory_listing(path=Path(request['path']))
            elif self.path == '/area/source':
                result = inspect_area_source(path=request['path'], adapter=app.nz)
            elif self.path == '/area/prepare':
                result = prepare_area_source(path=request['path'], stamp=request['source'],
                    variable=request['variable'], selection=request['selection'], output_parent=request['output_parent'],
                    vertical_datum=request['vertical_datum'], adapter=app.nz,
                    epsg=request.get('epsg'), resolution_m=request.get('resolution_m'))
            elif self.path == '/preset/orton':
                result = app.load_orton(directory=request['directory'], output_parent=request['output_parent'],
                                        resolution_m=request.get('resolution_m', ORTON_NATIVE_RESOLUTION_M))
            elif self.path == '/validate':
                result = self.server.app.validate(config=RunConfig.from_submission(options=request))
            elif self.path == '/run':
                result = app.start(config=RunConfig.from_submission(options=request))
            elif self.path == '/run-reviewed':
                result = app.launch_reviewed(identifier=request['review_id'])
            elif self.path == '/stop':
                result = app.stop(output=request['output'])
            elif self.path == '/runs/open':
                result = app.saved_runs.open(directory=request['directory'])
            elif self.path == '/viewer/open':
                identifier = request['id']
                directory = app.saved_runs.directory(identifier=identifier)
                app.viewers.open(identifier=identifier, directory=directory)
                result = dict(url=f'/viewer/{identifier}/index.html',
                              local_nz_imagery=app.nz_aerial is not None)
            elif self.path == '/viewer/aerial':
                session = app.viewers.session(identifier=request['viewer_id'])
                if app.nz_aerial is None:
                    raise ValueError('No local NZ aerial cache was configured')
                with app.viewers.lock:
                    from floodwarp.nz.imagery import local_aerial
                    result = local_aerial(session=session['temporary'], tiles=app.nz_aerial,
                                          resolution=float(request['resolution_m']))
            elif self.path == '/runs/catalogue':
                result = completed_runs(parent=Path(request['parent']).expanduser().resolve())
            elif self.path == '/runs/inundation':
                directory = app.saved_runs.directory(identifier=request['id'])
                result = inundation_result(directory=directory, threshold_m=float(request['threshold_m']))
            elif self.path == '/nz/bootstrap':
                result = app.nz_adapter().bootstrap(root=request['root'], output_parent=request['output_parent'])
            elif self.path == '/nz/elevation':
                app.nz_adapter()
                from floodwarp.nz.hillshade import elevation_at

                result = elevation_at(root=Path(request['root']).expanduser().resolve(),
                    resolution=float(request['resolution_m']), longitude=float(request['longitude']),
                    latitude=float(request['latitude']))
            elif self.path == '/nz/task':
                with app.lock:
                    result = app.nz_adapter().start(request=request)
            elif self.path == '/nz/cancel':
                with app.lock:
                    result = app.nz_adapter().cancel(identifier=request.get('job_id'))
            elif self.path in ('/nz/review', '/nz/open-prepared'):
                with app.lock:
                    if self.path == '/nz/review':
                        config, context = app.nz_adapter().prepared(identifier=request['job_id'])
                    else:
                        path = Path(request['directory']).expanduser().resolve() / 'plan.json'
                        config, context = reviewed_plan(path=path,
                            output_parent=Path(request['output_parent']).expanduser().resolve(),
                            device=request['device'], request=request)
                    if 'record_frames' in request:
                        config = replace(config, record_frames=request['record_frames'])
                    result = app.validate_locked(config=config, context=context)
            else:
                self.respond(status=404, data=dict(error='Not found'))
                return
            self.respond(data=result)
        except Exception as error:
            self.respond(status=400, data=dict(error=f'{type(error).__name__}: {error}'))


class LocalServer(ThreadingHTTPServer):

    def server_close(self):
        if hasattr(self, 'app'):
            self.app.close()
        super().server_close()
        if hasattr(self, 'app'):
            self.app.viewers.close()


def make_server(*, port, initial_directory, nz_python=None, nz_aerial=None):
    for module in ('rasterio', 'matplotlib', 'pyogrio', 'shapely', 'pyproj'):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(
                f"Missing {module}. Install the [ui] extra from your FloodWarp wheel "
                "or run python -m pip install '.[ui]' in the source checkout."
            )
    server = LocalServer(server_address=('127.0.0.1', port), RequestHandlerClass=LocalHandler)
    server.app = LocalApplication(initial_directory=initial_directory, nz_python=nz_python, nz_aerial=nz_aerial)
    return server


def serve(*, port, initial_directory, nz_python=None, nz_aerial=None):
    server = make_server(port=port, initial_directory=initial_directory, nz_python=nz_python, nz_aerial=nz_aerial)
    print(f'FloodWarp local interface: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def terminate_server(signum, frame):
    """Unwind the serving loop so SIGTERM follows normal worker cleanup."""
    raise SystemExit(0)


def main():
    """Serve the local UI until interrupted, then stop its workers."""
    signal.signal(signal.SIGTERM, terminate_server)
    port = 8765
    initial_directory = Path.cwd()
    nz_aerial = os.environ.get('FLOODWARP_NZ_AERIAL_DIRECTORY')
    try:
        serve(port=port, initial_directory=initial_directory, nz_aerial=nz_aerial)
    except (RuntimeError, OSError) as error:
        raise SystemExit(f"Cannot start FloodWarp UI: {error}") from error


if __name__ == "__main__":
    main()
