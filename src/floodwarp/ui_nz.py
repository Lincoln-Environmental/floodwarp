"""NZ preparation requests and shared review in the FloodWarp local interface."""
from dataclasses import fields
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from threading import Thread
import time

from floodwarp.nz.dependency import INSTALL, verify_dependency
from floodwarp.nz.export_identity import review_export
from floodwarp.solver_defaults import DEFAULT_SOLVER_METHOD
from floodwarp.ui_runner import RunConfig, file_identity, output_targets, read_hyetograph, write_json
from floodwarp.ui_saved import read_document


NZ_DEPENDENCIES = ('floodfm_terrain', 'floodfm_data', 'geopandas', 'netCDF4', 'pyarrow', 'sklearn')
NZ_SETUP_MESSAGE = INSTALL
ACTIONS = ('snap', 'delineate', 'prepare')
CONFIG_FIELDS = {field.name for field in fields(RunConfig)}
# Conservative construction/array allowances including face workspaces and
# scheduling buffers. Hancock has separate FP64 predictor, slopes and fluxes.
NZ_ALLOCATION_BYTES_PER_CELL = {'fv1': 512, 'fv1_hancock': 1024}
NZ_BACKEND_RESERVE_BYTES = 256 * 1024**2
DEMO_EXECUTION_FIELDS = (
    'numerical_profile', 'background_animation', 'fv1_execution_mode', 'fv1_compact_boundaries',
    'fv1_compact_parameters', 'fv1_dry_skipping', 'fv1_optimize_flux', 'fv1_packed_worklists',
    'fv1_memory_policy', 'fv1_packed_tile_size',
)


def stop_job(*, job, message):
    process = job['process']
    if process.poll() is not None:
        return
    job['stopped'] = message
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def watch_selection(*, job, timeout):
    try:
        job['process'].wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_job(job=job, message='The NZ stream search or delineation exceeded its time limit')


def nz_execution_settings(*, request, defaults=None):
    settings = dict(defaults or {})
    settings.update({name: request[name] for name in (
        'solver_method', 'recession_s', 'interval_s', 'checkpoint_interval_s', 'routing_resolution_m',
        'record_frames', 'animation_interval_s',
    ) if name in request})
    method = settings.setdefault('solver_method', DEFAULT_SOLVER_METHOD)
    if method not in NZ_ALLOCATION_BYTES_PER_CELL:
        raise ValueError('Choose corrected FV1 or adaptive MUSCL–Hancock')
    for name, label, zero_allowed in (
        ('recession_s', 'Recession', True), ('interval_s', 'Diagnostic interval', False),
        ('checkpoint_interval_s', 'Checkpoint interval', True), ('animation_interval_s', 'Animation interval', False),
    ):
        if name in settings and (name != 'animation_interval_s' or settings[name] is not None):
            value = float(settings[name])
            if not math.isfinite(value) or value < 0. or (not zero_allowed and value == 0.):
                raise ValueError(f'{label} must be finite and {"non-negative" if zero_allowed else "positive"}')
            settings[name] = value
    return settings


def nz_allocation(*, method):
    return dict(bytes_per_cell=NZ_ALLOCATION_BYTES_PER_CELL[method], reserve_bytes=NZ_BACKEND_RESERVE_BYTES,
                basis='Conservative current-solver array and workspace budget')


def nz_review_context(*, context, prepared):
    summary = prepared.summary
    manifest = context.get('export_manifest')
    if manifest and manifest['files'] != {role: item['sha256'] for role, item in summary['inputs'].items()}:
        raise ValueError('Prepared fields differ from the verified NZ export')
    context['reviewed_field_signature'] = summary['prepared_signature']
    settings = context['nz_execution']
    allocation = nz_allocation(method=summary['solver'])
    requested_resolution = settings.pop('model_resolution_m', None)
    if requested_resolution is not None and summary['cell_size_m'] != [requested_resolution] * 2:
        raise ValueError('Prepared terrain resolution differs from the selected hydraulic grid')
    rainfall = settings.get('rainfall_duration_s', float(prepared.times_s[-1]))
    settings.update(hydraulic_cell_size_m=summary['cell_size_m'], solver_method=summary['solver'],
                    rainfall_duration_s=rainfall, recession_s=summary['duration_s'] - rainfall,
                    interval_s=summary['interval_s'], checkpoint_interval_s=summary['checkpoint_interval_s'],
                    record_frames=summary['record_frames'], animation_interval_s=summary['animation_interval_s'])
    cells = math.prod(summary['shape'])
    context['resource_estimate'] = dict(
        solver_method=summary['solver'], device=summary['device'], grid_shape=summary['shape'],
        memory_bytes=cells * allocation['bytes_per_cell'] + allocation['reserve_bytes'],
        memory_basis=allocation['basis'], runtime_s=None, runtime_note='No matching runtime measurement')
    if summary['record_frames']:
        frames = 1 + sum('animation' in products for _, products in output_targets(summary=summary))
        # The viewer retains 17 + 9 terrain bytes and 5 + 8 depth bytes
        # per grid cell before compression (display products and native arrays).
        context['resource_estimate'].update(
            animation_frames=frames, animation_uncompressed_array_bytes=cells * (26 + 13 * frames))
    return context


def reviewed_plan(*, path, output_parent, device, request=None):
    plan = read_document(path=path)
    if not plan or not plan.get('config') or not plan.get('model_hash'):
        raise ValueError('Choose a completed NZ preparation plan')
    provenance = review_export(plan=plan)
    options = dict(plan['config'])
    # The demo configuration describes exported inputs. The executing
    # FloodWarp version owns numerical, precision and scheduling defaults.
    for name in DEMO_EXECUTION_FIELDS:
        options.pop(name, None)
    settings = nz_execution_settings(request=request or {}, defaults=plan.get('execution_settings'))
    options.update(output_parent=str(output_parent), solver_method=settings['solver_method'], device=device)
    if 'recession_s' in settings:
        times, _ = read_hyetograph(path=Path(options['rainfall_csv']), duration_s=math.inf,
                                  units=options.get('rainfall_units', 'hours_mm_h'), end_behavior='finite_support')
        settings['rainfall_duration_s'] = float(times[-1])
        options['duration_s'] = settings['rainfall_duration_s'] + settings['recession_s']
    for name in ('interval_s', 'checkpoint_interval_s', 'record_frames', 'animation_interval_s'):
        if name in settings:
            options[name] = settings[name]
    if options.get('boundary_series_json') and settings['solver_method'] == 'fv1':
        raise ValueError('Choose adaptive MUSCL–Hancock for NZ time-varying stage boundaries')
    unsupported = options.keys() - CONFIG_FIELDS
    if unsupported:
        raise ValueError('Unsupported NZ preparation options: ' + ', '.join(sorted(unsupported)))
    config = RunConfig.from_submission(options=options)
    context = {key: plan[key] for key in (
        'event', 'coverage', 'soil', 'conditioning', 'culverts', 'channel_roughness', 'boundary_assumption', 'coastal_boundary',
        'lake_boundary', 'contributing_geojson', 'outlet_line_geojson', 'culvert_geojson', 'qualification', 'qa_warnings',
        'source_manifest', 'selection',
    ) if key in plan}
    context.update(provenance)
    context['preparation_source'] = file_identity(path=path)
    context['nz_execution'] = settings
    return config, context


def nz_setup_error():
    """Explain which locally installed provider dependency cannot be used."""
    missing = [module for module in NZ_DEPENDENCIES if find_spec(module) is None]
    if missing:
        return f'Missing {", ".join(missing)}. {INSTALL}'
    try:
        verify_dependency()
    except (ValueError, OSError) as error:
        return str(error)
    return None


class NZPreparation:
    def __init__(self, *, python):
        # Do not dereference a virtualenv's Python symlink.
        self.python = Path(python).expanduser().absolute()
        self.job = None

    def worker_arguments(self, *, action, arguments):
        return [str(self.python), '-I', '-m', 'floodwarp.nz.worker', action, *arguments]

    def bootstrap(self, *, root, output_parent):
        if not root.strip():
            raise ValueError('Choose the local NZ dataset directory')
        parent = Path(output_parent).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError('Choose an existing output directory')
        with tempfile.TemporaryDirectory(prefix='nz-catalogue-', dir=parent) as workspace:
            result_path = Path(workspace) / 'dataset.json'
            completed = subprocess.run(args=self.worker_arguments(action='bootstrap', arguments=[
                                           root, str(result_path), str(parent/'nz_map_cache')]),
                                       cwd=parent, capture_output=True, text=True, timeout=120)
            if completed.returncode:
                message = completed.stderr.strip().splitlines() or ['NZ catalogue failed']
                raise ValueError(message[-1])
            return read_document(path=result_path)

    def map_terrain(self, *, path, bounds=None, target=None):
        """Read tiled NZ metadata or a single native window in the provider environment."""
        request = dict(path=str(path))
        if bounds is not None:
            request.update(bounds=bounds, target=str(target))
        try:
            completed = subprocess.run(args=self.worker_arguments(action='terrain', arguments=[json.dumps(request)]),
                                       capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired as error:
            raise ValueError('The NZ terrain read timed out. Try a smaller selection') from error
        if completed.returncode:
            message = completed.stderr.strip().splitlines() or ['NZ terrain read failed']
            raise ValueError(message[-1])
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def start(self, *, request):
        if self.job and self.job['process'].poll() is None:
            raise ValueError('An NZ preparation task is already running')
        action = request['action']
        if action not in ACTIONS:
            raise ValueError('Choose a supported NZ preparation task')
        settings = nz_execution_settings(request=request,
            defaults=dict(recession_s=0., interval_s=300., checkpoint_interval_s=3600.))
        if action != 'snap' and settings['solver_method'] == 'fv1' and request.get('coastal_boundary_mode') == 'time_series':
            raise ValueError('Choose adaptive MUSCL–Hancock for NZ time-varying stage boundaries')
        resolution = float(request.get('model_resolution_m', 10.))
        if resolution not in (5., 10.):
            raise ValueError('Choose a 5 m or 10 m hydraulic resolution')
        parent = Path(request['output_parent']).expanduser().resolve()
        root = Path(request['root']).expanduser().resolve()
        if not parent.is_dir() or not root.is_dir():
            raise ValueError('Choose existing dataset and output directories')
        timeout = float(request.get('delineation_timeout_s', 90))
        if not 10 <= timeout <= 600:
            raise ValueError('Stream search and delineation limit must be 10–600 seconds')
        directory = Path(tempfile.mkdtemp(prefix='nz-job-', dir=parent))
        request = dict(request, root=str(root), output_parent=str(parent), model_resolution_m=resolution)
        request.update(settings, allocation=nz_allocation(method=settings['solver_method']))
        write_json(path=directory / 'request.json', value=request)
        status_path = directory / 'status.json'
        write_json(path=status_path, value=dict(state='running', message='Starting local NZ preparation'))
        environment = dict(os.environ, FLOODWARP_PREP_STATUS=str(status_path))
        with (directory / 'worker.log').open('wb') as stream:
            process = subprocess.Popen(args=self.worker_arguments(action='job', arguments=[str(directory)]),
                                       cwd=parent, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        identifier = secrets.token_urlsafe(18)
        self.job = dict(id=identifier, process=process, directory=directory, action=action, started=time.monotonic(),
                        parent=parent, device=request.get('device', 'auto'))
        if action != 'prepare':
            Thread(target=watch_selection, kwargs=dict(job=self.job, timeout=timeout), daemon=True).start()
        return dict(state='running', job_id=identifier)

    def check_job(self, *, identifier):
        if identifier is not None and (self.job is None or self.job['id'] != identifier):
            raise ValueError('This NZ preparation job was superseded')

    def status(self, *, identifier=None):
        self.check_job(identifier=identifier)
        if self.job is None:
            return dict(state='idle')
        job = self.job
        directory = job['directory']
        status = read_document(path=directory / 'status.json')
        elapsed = time.monotonic() - job['started']
        if job.get('stopped'):
            return dict(state='failed', message=job['stopped'])
        if job['process'].poll() is None:
            return dict(status, state='running', elapsed_s=elapsed)
        response = read_document(path=directory / 'response.json')
        if job['process'].returncode == 0 and status.get('state') == 'completed' and response:
            return dict(state='completed', job_id=job['id'], action=job['action'], result=response)
        return dict(state='failed', message=status.get('message', 'NZ preparation failed'), log=str(directory / 'worker.log'))

    def prepared(self, *, identifier):
        if self.status(identifier=identifier).get('state') != 'completed' or self.job['action'] != 'prepare':
            raise ValueError('Complete NZ preparation before requesting a review')
        return reviewed_plan(path=self.job['directory'] / 'plan.json', output_parent=self.job['parent'],
                             device=self.job['device'])

    def cancel(self, *, identifier=None, message='NZ preparation cancelled'):
        self.check_job(identifier=identifier)
        if self.job:
            stop_job(job=self.job, message=message)
        return dict(state='failed', message=message)
