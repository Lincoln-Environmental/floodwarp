"""FloodWarp FV1 implementation of FloodFM's hydraulic diagnostic protocol.

The channel rule uses the existing accepted FV1 signed face-volume counters.
This adapter does not derive channels, route water, or modify recovery rules.
Absolute transport and peak face discharge are collected after every accepted
step without changing the hydraulic equations. Production preparation uses the
existing exact-window variant; no LI/FV1 channel equivalence is assumed.
"""

import numpy as np
import warp as wp
from floodwarp import boundary_conditions
from floodwarp.grid_metrics import face_span
from floodwarp.full_swe_solver import FullSWESolver


@wp.kernel
def accepted_face_diagnostics(
    flux: wp.array(dtype=wp.vec3d),
    ctrl: wp.array(dtype=wp.float64),
    width: wp.float64,
    absolute: wp.array(dtype=wp.float64),
    peak: wp.array(dtype=wp.float64),
    metrics: wp.array(dtype=wp.vec3d), nx: int, axis: int,
):
    i = wp.tid()
    if ctrl[7] != wp.float64(0.0):
        return
    discharge = wp.abs(flux[i][0])
    absolute[i] += discharge * ctrl[2] * face_span(metrics, i, nx, axis, width)
    peak[i] = wp.max(peak[i], discharge)


class DiagnosticSolver(FullSWESolver):
    def __init__(self, **parameters):
        super().__init__(**parameters)
        self.face_absolute = {}
        self.face_peak = {}
        for axis in ('x', 'y'):
            size = self._fields['volume_' + axis].size
            self.face_absolute[axis] = wp.zeros(shape=size, dtype=wp.float64, device=self.device)
            self.face_peak[axis] = wp.zeros(shape=size, dtype=wp.float64, device=self.device)

    def _load_extra_step_modules(self):
        super()._load_extra_step_modules()
        wp.load_module(device=self.device)

    def _enqueue_step(self):
        super()._enqueue_step()
        for axis, width in (('x', self._dy), ('y', self._dx)):
            flux = self._fields['flux_' + axis]
            absolute = self.face_absolute[axis]
            peak = self.face_peak[axis]
            wp.launch(
                kernel=accepted_face_diagnostics,
                dim=absolute.size,
                inputs=[flux, self.ctrl, width, absolute, peak, self._metrics, self.nx, int(axis == "y")],
                device=self.device,
            )


class BoundaryView:
    def __init__(self, solver, axis, shape):
        self.solver = solver
        self.axis = axis
        self.shape = shape

    def numpy(self):
        return self.solver._fields['types_' + self.axis].numpy().reshape(self.shape).copy()


class FV1Diagnostic:
    boundary_constants = boundary_conditions

    def __init__(
        self,
        *,
        ny,
        nx,
        dx,
        dy,
        bed_elevation,
        manning_n,
        active_mask,
        device,
        maximum_dt,
        adaptive_dt_growth_factor,
        accounting_interval,
        infiltration_method,
        track_cumulative_face_volumes,
        track_absolute_face_volumes,
        track_diagnostic_max_depth,
        optimize_flux=True,
        memory_policy='auto',
    ):
        self.solver = DiagnosticSolver(
            ny=ny,
            nx=nx,
            dx=dx,
            dy=dy,
            bed_elevation=bed_elevation,
            manning_n=manning_n,
            active_mask=active_mask,
            device=device,
            maximum_dt=maximum_dt,
        )
        from floodwarp.inputs import terrain_from_array, boundary_faces

        terrain = terrain_from_array(
            elevation=bed_elevation,
            active=active_mask,
            dx=dx,
            dy=dy,
            row_order='south_to_north',
            vertical_datum='local',
        )
        qx, qy = boundary_faces(terrain=terrain)
        self.solver.set_boundary_type_qx(boundary_type=qx)
        self.solver.set_boundary_type_qy(boundary_type=qy)
        self.boundary_type_qx = BoundaryView(solver=self.solver, axis='x', shape=(ny, nx + 1))
        self.boundary_type_qy = BoundaryView(solver=self.solver, axis='y', shape=(ny + 1, nx))
        self._device_loop_dt_sum_s = 0.0
        self._device_loop_dt_min_s = np.inf
        self._device_loop_dt_max_s = 0.0
        self.current_dt = 0.0

    @property
    def simulation_time(self):
        return self.solver.time

    def set_boundary_type_qx(self, values):
        self.solver.set_boundary_type_qx(boundary_type=values)

    def set_boundary_type_qy(self, values):
        self.solver.set_boundary_type_qy(boundary_type=values)

    def set_source_rates(self, *, rain):
        self.solver.set_source_rates(rain=rain)

    def get_hydraulic_diagnostic_scalars(self):
        depth = self.solver.get_water_depth()
        activity = max(
            float(np.max(np.abs(self.solver.get_qx()))), float(np.max(np.abs(self.solver.get_qy())))
        )
        return dict(
            activity_m2_per_s=activity,
            surface_volume_m3=self.solver._integrate(depth),
            peak_discharge_m2_per_s=self._peak_discharge(),
        )

    def _peak_discharge(self):
        return max(float(np.max(field.numpy())) for field in self.solver.face_peak.values())

    def run_device_loop(self, *, duration, sync_interval, on_progress, progress_interval_s):
        result = self.solver.run_device_loop(duration=duration)
        backend = 'cuda_graph' if result['cuda_graph'] else ('cuda' if self.solver.device.is_cuda else 'cpu')
        result['execution'] = f'floodwarp_fv1_{backend}'
        self._device_loop_dt_sum_s = result['dt_mean_s'] * result['steps']
        self._device_loop_dt_min_s = result['dt_min_s']
        self._device_loop_dt_max_s = result['dt_max_s']
        self.current_dt = result['dt_mean_s']
        if on_progress is not None:
            on_progress(result['steps'], self.simulation_time, result['execution'])
        return result

    def get_cumulative_face_volumes(self):
        faces = self.solver.get_cumulative_face_volumes()
        return dict(
            cumulative_net_qx_volume_m3=faces['qx'],
            cumulative_net_qy_volume_m3=faces['qy'],
            cumulative_abs_qx_volume_m3=self.solver.face_absolute['x']
            .numpy()
            .reshape(faces['qx'].shape)
            .copy(),
            cumulative_abs_qy_volume_m3=self.solver.face_absolute['y']
            .numpy()
            .reshape(faces['qy'].shape)
            .copy(),
            peak_discharge_m2_per_s=self._peak_discharge(),
            diagnostic_max_depth_m=self.solver.get_max_water_depth(),
        )

    def cumulative_accounting(self):
        return dict(self.solver.cumulative_accounting(), other_sources=0.0)

    def get_water_depth(self):
        return self.solver.get_water_depth()
