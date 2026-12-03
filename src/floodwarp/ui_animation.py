"""Save opt-in instantaneous depth frames or create a read-only final-state view."""
from pathlib import Path
import tempfile
from threading import Lock

import numpy as np

from floodwarp.ui_saved import (
    ARCHIVED_TERRAIN_WARNING, animation_unavailable_reason, depth_terrain, result_summary, saved_record, saved_status, saved_terrain, verified_capture,
)
from floodwarp.viewer_data import terrain_payload, depth_payload, write_binary, relative_record


VIEWER_WET_THRESHOLD_M = 0.001


class AnimationRecorder:
    def __init__(self, *, root, terrain, duration_s, title, solver=None, snapshot=False, interval_s=None):
        from pyproj import CRS

        self.root = root
        self.active = terrain.active
        self.area = float(self.active.sum() * terrain.dx * terrain.dy)
        self.frames = []
        self.diagnostics = dict(time_s=[], rainfall_mm_h=[], discharge_m3_s=[])
        self.previous = None
        grid = dict(shape=list(self.active.shape), dx=terrain.dx, dy=terrain.dy,
                    active_cells=int(self.active.sum()), transform=terrain.metadata.get('transform'))
        payload, error = terrain_payload(dem=terrain.elevation, valid=self.active, active=self.active, grid=grid)
        record = self.binary_record(path=root / 'data/terrain.bin.gz', payload=payload)
        # The optional imagery provider uses the native active mask for coverage.
        native = root / 'native'
        native.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file=native / 'terrain.npz', dem=terrain.elevation, active=self.active)
        crs = terrain.metadata.get('crs')
        active_dem = terrain.elevation[self.active]
        self.manifest = dict(
            schema=1, title=title, solver_method=solver, duration_s=float(duration_s),
            animation_interval_s=interval_s,
            grid=grid, terrain=record, elevation_range_m=[float(active_dem.min()), float(active_dem.max())],
            maximum_display_dem_error_m=error, array_row_order='south_to_north',
            crs=CRS.from_user_input(crs).to_string() if crs else None,
            vertical_datum=terrain.metadata['vertical_datum'], snapshot_only=snapshot,
            interpretation=('Final snapshot from the saved final-depth raster.'
                            if snapshot else 'Recorded instantaneous depths at the saved sample times.'),
            attribution='See the run record for terrain and forcing provenance.',
        )

    def binary_record(self, *, path, payload):
        record = write_binary(path=path, payload=payload, compression_level=1)
        return relative_record(record=record, output=self.root)

    def append(self, *, seconds, depth, ledger=None):
        seconds = float(seconds)
        if self.frames and seconds <= self.frames[-1]['time_s']:
            raise ValueError('Recorded sample times must increase')
        depth = np.where(self.active, depth, 0.0)
        index = len(self.frames)
        payload, error, wet = depth_payload(depth=depth, active=self.active, wet_threshold=VIEWER_WET_THRESHOLD_M)
        record = self.binary_record(path=self.root / 'data/frames' / f'{index:06d}.bin.gz', payload=payload)
        if not self.manifest['snapshot_only']:
            np.savez_compressed(file=self.root / 'native' / f'{index:06d}.npz', time_s=seconds, depth=depth)
        self.frames.append(dict(record, time_s=seconds, maximum_display_depth_error_m=error,
                                wet_cells=wet, native_maximum_depth_m=float(depth.max())))
        if ledger is not None:
            rain = discharge = 0.0
            if self.previous is not None:
                elapsed = seconds - self.previous['time']
                rain = (ledger['rain'] - self.previous['rain']) / elapsed / self.area * 3.6e6
                net = ledger['boundary_outflow'] - ledger['boundary_inflow']
                discharge = (net - self.previous['net']) / elapsed
            self.previous = dict(time=seconds, rain=ledger['rain'],
                                 net=ledger['boundary_outflow'] - ledger['boundary_inflow'])
            self.diagnostics['time_s'].append(seconds)
            self.diagnostics['rainfall_mm_h'].append(rain)
            self.diagnostics['discharge_m3_s'].append(discharge)

    def publish(self):
        from floodwarp.ui_runner import write_json

        has_history = bool(self.diagnostics['time_s'])
        manifest = dict(
            self.manifest, complete=True, frames=self.frames, total_frames=len(self.frames),
            initial_frame=int(np.argmax(self.diagnostics['discharge_m3_s'])) if has_history else 0,
            peak_inundation_frame=int(np.argmax([frame['wet_cells'] for frame in self.frames])),
            maximum_display_depth_error_m=max(frame['maximum_display_depth_error_m'] for frame in self.frames),
            configuration=dict(wet_threshold_m=VIEWER_WET_THRESHOLD_M,
                               depth_maximum_m=max(0.01, max(frame['native_maximum_depth_m'] for frame in self.frames))),
            diagnostics_available=has_history, diagnostics=self.diagnostics,
        )
        write_json(path=self.root / 'data/manifest.json', value=manifest)
        return manifest


def final_snapshot(*, directory, root, record, status, final, animation_issue):
    if final is None:
        raise ValueError('Saved final depth is unavailable for a 3D snapshot')
    terrain, provenance = saved_terrain(directory=directory, record=record, grid=final)
    summary = result_summary(directory=directory, status=status, record=record)
    seconds = float(summary['duration_s'] or 0.0)
    recorder = AnimationRecorder(root=root, terrain=terrain, duration_s=seconds, title=directory.name,
                                 solver=summary['solver_method'], snapshot=True)
    recorder.manifest['terrain_provenance'] = provenance
    recorder.manifest['animation_issue'] = animation_issue
    if provenance == 'archived_unverified':
        recorder.manifest['terrain_warning'] = ARCHIVED_TERRAIN_WARNING
    recorder.append(seconds=seconds, depth=final.elevation)
    return recorder.publish()


class SavedViewers:
    def __init__(self):
        self.workspace = tempfile.TemporaryDirectory(prefix='floodwarp-viewers-')
        self.sessions = {}
        self.lock = Lock()

    def close(self):
        self.workspace.cleanup()

    def open(self, *, identifier, directory):
        with self.lock:
            if identifier in self.sessions:
                return self.sessions[identifier]
            status = saved_status(directory=directory)
            record = saved_record(directory=directory)
            temporary = Path(self.workspace.name) / identifier
            source = directory / 'viewer'
            scratch = temporary / 'viewer'
            final_path = directory / 'final_depth.tif'
            final = depth_terrain(path=final_path, config=record.get('config', {})) if final_path.is_file() else None
            animation_error = None
            try:
                manifest = verified_capture(directory=directory, grid=final)
            except (OSError, ValueError, KeyError, EOFError) as error:
                animation_error = error
                manifest = None
            if manifest is not None:
                (scratch / 'data').mkdir(parents=True, exist_ok=True)
                from floodwarp.ui_runner import write_json

                manifest['terrain_provenance'] = 'checksum_verified'
                write_json(path=scratch / 'data/manifest.json', value=manifest)
                native = source / 'native/terrain.npz'
                if native.is_file():
                    (scratch / 'native').mkdir()
                    (scratch / 'native/terrain.npz').symlink_to(native)
            else:
                manifest = final_snapshot(directory=directory, root=scratch, record=record, status=status, final=final,
                    animation_issue=animation_unavailable_reason(record=record, error=animation_error))
            session = dict(source=source, scratch=scratch, temporary=temporary, manifest=manifest)
            self.sessions[identifier] = session
            return session

    def session(self, *, identifier):
        if identifier not in self.sessions:
            raise ValueError('Open the saved 3D view from the run browser')
        return self.sessions[identifier]


def viewer_resource(*, session, relative):
    name = Path(relative)
    if not (name.parts and name.parts[0] == 'data') or '..' in name.parts:
        raise ValueError('Unknown saved viewer resource')
    for root in (session['scratch'], session['source']):
        path = (root / name).resolve()
        if path.is_relative_to(root.resolve()) and path.is_file():
            return path
    raise ValueError('Saved viewer resource unavailable')
