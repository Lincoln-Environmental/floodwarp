"""Subprocess bridge to an independently installed NZ preparation environment."""
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
from threading import Thread
import time

from floodwarp.solver_defaults import DEFAULT_SOLVER_METHOD
from floodwarp.ui_runner import RunConfig, file_identity, output_targets, read_hyetograph, write_json
from floodwarp.ui_saved import read_document


# These calls execute in the NZ environment, which owns the source catalogue
# and all geographic preparation. Isolated mode keeps the main checkout out.
BOOTSTRAP_COMMAND = """
import json
from pathlib import Path
import sys

from floodwarp.nz_demo.ui import bootstrap_dataset

if __name__ == "__main__":
    root = Path(sys.argv[1]).expanduser().resolve()
    output = Path(sys.argv[2])
    if root.is_file():
        if root.name not in ("merge_nz_lidar_scaled.nc", "merged_8m_dem_scaled.nc", "merged_10m_lidar_gapfilled.nc"):
            raise ValueError("Choose the NZ dataset directory, or open this terrain using the map area picker")
        root = root.parent
    dataset = bootstrap_dataset(root=str(root))
    dataset["dataset_root"] = str(root)
    if dataset.get("source_mode") == "national":
        dataset["hydraulic_resolutions_m"] = [5, 10]
    else:
        from floodwarp.nz_demo.manifest import load_manifest

        resolution = load_manifest(root=Path(root).expanduser().resolve())["resolution_m"]
        dataset["hydraulic_resolutions_m"] = [resolution] if resolution in (5, 10) else []
    output.write_text(json.dumps(dataset, allow_nan=False), encoding="utf-8")
"""
TILED_TERRAIN_COMMAND = """
import json
from pathlib import Path
import sys

import numpy as np
from floodfm_terrain.store import NetCDFStore
from netCDF4 import Dataset


def read_terrain_store(*, request):
    path = Path(request["path"])
    with Dataset(path, mode="r") as dataset:
        if not {"elevation_scaled", "dx", "dy", "ulx", "lry"}.issubset(dataset.variables):
            raise ValueError("This file is not a tiled New Zealand DEM")
        if "topology only" in str(getattr(dataset, "source_role", "")).lower():
            raise ValueError("This file is marked as routing terrain only. Choose a hydraulic DEM")
        dx = abs(float(dataset["dx"][...]))
        datum = getattr(dataset, "vertical_datum", None)
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("Invalid spacing in the tiled DEM")
    with NetCDFStore(path=path, expected_resolution_m=dx) as store:
        west, south = float(store.ulx.min()), float(store.lry.min())
        east, north = float(store.right.max()), float(store.top.max())
        for origins in ((store.ulx - west) / dx, (north - store.top) / store.dy):
            if not np.allclose(origins, np.rint(origins), rtol=0, atol=1e-7):
                raise ValueError("Tiled DEM cells do not share one grid origin")
        if "bounds" in request:
            window = store.read_window(bounds=request["bounds"])
            np.save(file=request["target"], arr=window.elevation, allow_pickle=False)
            return dict(tiles=list(window.source_ids))
        return dict(crs="EPSG:2193", bounds=[west, south, east, north],
                    shape=[round((north-south)/store.dy), round((east-west)/dx)],
                    transform=[dx, 0, west, 0, -store.dy, north, 0, 0, 1],
                    cell_size=[dx, store.dy], vertical_datum=datum)


if __name__ == "__main__":
    request = json.loads(sys.argv[1])
    print(json.dumps(read_terrain_store(request=request), allow_nan=False))
"""
# The supported NZ provider exports geographic inputs through its existing jobs.
# Adapt its original UI defaults within this isolated process only.
JOB_COMMAND = """
import json
from pathlib import Path
import sys

from floodwarp.nz_demo import domain, jobs, resources, timings, ui


def configure_preparation(*, request):
    prepare_selection = ui.prepare_selection
    delineate_domain = domain.delineate_domain
    preflight_grid = resources.preflight_grid
    recession = request["recession_s"]
    allocation = request["allocation"]

    def prepare_with_recession(**options):
        options["recession_s"] = recession
        plan = prepare_selection(**options)
        plan["execution_settings"] = {name: request[name] for name in (
            "solver_method", "recession_s", "interval_s", "checkpoint_interval_s", "routing_resolution_m",
            "model_resolution_m", "record_frames", "animation_interval_s",
        ) if name in request}
        return plan

    def delineate_with_recession(**options):
        if options.get("preview"):
            options["event_duration_s"] += recession
        return delineate_domain(**options)

    def preflight_current_solver(**options):
        options.update(benchmark=None, allow_conditional_estimate=False)
        result = preflight_grid(**options)
        # Preserve independent NZ native terrain and routing checks.
        reasons = [reason for reason in result["rejection_reasons"]
                   if reason.startswith(("Hydraulic terrain preparation:", "Native 1 m preparation budget"))]
        required = allocation["bytes_per_cell"] * result["allocated_cells"] + allocation["reserve_bytes"]
        if required > result["available_device_bytes"]:
            reasons.append("Current solver allocation estimate exceeds available memory")
        for name in ("memory", "solver_budget_bytes"):
            result.pop(name, None)
        result.update(estimated_vram_bytes=required, memory_basis=allocation["basis"],
                      solver_method=request["solver_method"], runtime_note="No matching runtime measurement",
                      rejection_reasons=reasons, accepted=not reasons)
        return result

    def no_retained_timing(*args, **kwargs):
        return None

    ui.prepare_selection = prepare_with_recession
    domain.delineate_domain = delineate_with_recession
    domain.preflight_grid = resources.preflight_grid = preflight_current_solver
    timings.matched_timing = no_retained_timing


def run_job(*, directory):
    request = json.loads((directory / "request.json").read_text())
    if request["action"] != "snap":
        configure_preparation(request=request)
    jobs.execute_job(directory=directory)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    run_job(directory=directory)
"""
AERIAL_COMMAND = """
import json
from pathlib import Path
import sys

from floodwarp.nz_demo.aerial import viewer_aerial

if __name__ == "__main__":
    session = Path(sys.argv[1])
    local_tiles = Path(sys.argv[2])
    resolution = float(sys.argv[3])
    target = session / "imagery-response.json"
    result = viewer_aerial(output=session, root=local_tiles, resolution=resolution)
    target.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
"""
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
    options = dict(plan['config'])
    # The demo configuration describes exported inputs. The executing
    # FloodWarp version owns numerical, precision and scheduling defaults.
    for name in DEMO_EXECUTION_FIELDS:
        options.pop(name, None)
    if options.pop('culverts_json', ''):
        raise ValueError('This preparation contains optional NZ culverts. Prepare without culverts for this UI.')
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
        'event', 'coverage', 'soil', 'conditioning', 'boundary_assumption', 'coastal_boundary',
        'lake_boundary', 'contributing_geojson', 'model_hash', 'qualification', 'qa_warnings',
        'source_manifest', 'selection', 'input_fingerprint',
    ) if key in plan}
    context['preparation_source'] = file_identity(path=path)
    context['nz_execution'] = settings
    return config, context


class NZPreparation:
    def __init__(self, *, python):
        # Do not dereference a virtualenv's Python symlink.
        self.python = Path(python).expanduser().absolute()
        self.job = None

    def bootstrap(self, *, root, output_parent):
        if not root.strip():
            raise ValueError('Choose the local NZ dataset directory')
        parent = Path(output_parent).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError('Choose an existing output directory')
        with tempfile.TemporaryDirectory(prefix='nz-catalogue-', dir=parent) as workspace:
            result_path = Path(workspace) / 'dataset.json'
            completed = subprocess.run(args=[str(self.python), '-I', '-c', BOOTSTRAP_COMMAND,
                                              root, str(result_path)],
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
            completed = subprocess.run(args=[str(self.python), '-I', '-c', TILED_TERRAIN_COMMAND, json.dumps(request)],
                                       capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired as error:
            raise ValueError('The NZ terrain read timed out. Try a smaller selection') from error
        if completed.returncode:
            message = completed.stderr.strip().splitlines() or ['NZ terrain read failed']
            raise ValueError(message[-1])
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def aerial(self, *, session, tiles, resolution):
        if resolution not in (1.0, 5.0):
            raise ValueError('Choose 1 m or 5 m for local aerial coverage')
        if not (session / 'viewer/native/terrain.npz').is_file():
            raise ValueError('This 3D view has no retained native terrain mask for imagery coverage')
        completed = subprocess.run(args=[str(self.python), '-I', '-c', AERIAL_COMMAND,
                                          str(session), str(tiles), str(resolution)],
                                   cwd=session, capture_output=True, text=True, timeout=120)
        if completed.returncode:
            message = completed.stderr.strip().splitlines() or ['Local imagery preparation failed']
            raise ValueError(message[-1])
        return read_document(path=session / 'imagery-response.json')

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
            process = subprocess.Popen(args=[str(self.python), '-I', '-c', JOB_COMMAND, str(directory)],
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
