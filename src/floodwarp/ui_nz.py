"""Subprocess bridge to an independently installed NZ preparation environment."""
from dataclasses import fields
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
from threading import Thread
import time

from floodwarp.solver_defaults import DEFAULT_SOLVER_METHOD
from floodwarp.ui_runner import RunConfig, file_identity, write_json
from floodwarp.ui_saved import read_document


# These calls execute in the NZ environment, which owns the source catalogue
# and all geographic preparation. Isolated mode keeps the main checkout out.
BOOTSTRAP_COMMAND = """
import json
from pathlib import Path
import sys

from floodwarp.nz_demo.ui import bootstrap_dataset

if __name__ == "__main__":
    root = sys.argv[1]
    output = Path(sys.argv[2])
    dataset = bootstrap_dataset(root=root)
    output.write_text(json.dumps(dataset, allow_nan=False), encoding="utf-8")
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


def reviewed_plan(*, path, output_parent, device):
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
    options.update(output_parent=str(output_parent), solver_method=DEFAULT_SOLVER_METHOD, device=device)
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
        parent = Path(request['output_parent']).expanduser().resolve()
        root = Path(request['root']).expanduser().resolve()
        if not parent.is_dir() or not root.is_dir():
            raise ValueError('Choose existing dataset and output directories')
        timeout = float(request.get('delineation_timeout_s', 90))
        if not 10 <= timeout <= 600:
            raise ValueError('Stream search and delineation limit must be 10–600 seconds')
        directory = Path(tempfile.mkdtemp(prefix='nz-job-', dir=parent))
        write_json(path=directory / 'request.json', value=dict(request, root=str(root), output_parent=str(parent)))
        status_path = directory / 'status.json'
        write_json(path=status_path, value=dict(state='running', message='Starting local NZ preparation'))
        environment = dict(os.environ, FLOODWARP_PREP_STATUS=str(status_path))
        with (directory / 'worker.log').open('wb') as stream:
            process = subprocess.Popen(args=[str(self.python), '-I', '-m', 'floodwarp.nz_demo.jobs', str(directory)],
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
