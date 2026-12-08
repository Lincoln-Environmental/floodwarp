"""GPU-native, independent first-order FP64 full shallow-water solver.

Hydraulic state is cell-centred (h, hu, hv), with south-to-north rows. Face
discharge getters return the last accepted HLL mass flux (m²/s), rather than
interpolated momentum. This solver has no SGS or local-inertial dependency.
"""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp import full_swe_kernels as kernels
from floodwarp.solver_defaults import (
    DEFAULT_FULL_SWE_FLUX, FV1_ENDPOINT_FLUXES, THIN_FILM_FLUX_REVISION,
    full_swe_precision, fv1_cfl_options, require_thin_film_flux_revision,
)


class FullSWESolver:
    def __init__(self, *, ny, nx, dx, dy, bed_elevation, manning_n, active_mask,
                 device="cpu", gravity=9.81, dry_depth=1.e-4, cfl=.4,
                 maximum_dt=1., minimum_dt=0., stage_boundary_momentum='velocity_extrapolation',
                 flux_scheme=DEFAULT_FULL_SWE_FLUX, execution_mode='sparse', tile_size=8,
                 dense_fraction=.65, structures=(), bed_reconstruction="constant",
                 cfl_depth_bound=None, cfl_trace_revision=None,
                 thin_film_flux_revision=THIN_FILM_FLUX_REVISION, surface_evaporation=False, align_step_clock=False, compensated_water=False):
        """Prescribed stages use an explicitly selected ghost momentum closure.

        :param compensated_water: Accumulate depths, sources and face transfers with FP64 high and low parts.
        :param align_step_clock: Apply sources and fluxes over the representable
            clock increment bounded by the CFL estimate, useful for long runs.

        Finite-velocity extrapolation is the default. Historical discharge
        extrapolation remains explicit; velocity mode keeps both components finite as exterior depth
        shrinks. It changes the stage boundary's HLL flux, including inflow;
        it is not a relaxation of the CFL bound or a reservoir-velocity model.

        Experimental characteristic mode prescribes stage and the outgoing
        invariant, uses critical free drainage and transparent supercritical
        outflow, and assumes zero external tangential velocity on inflow.
        Supercritical inflow and wet-stage inundation of dry boundary cells
        are rejected because their external momentum is unspecified.

        contact_hll retains endpoint HLL mass/normal fluxes and upwinds the
        transverse velocity. legacy_hll selects the historical contact treatment;
        star_hll and star_contact_hll are explicit diagnostic alternatives.
        roe and hllc are experimental fluxes with a conservative HLL fallback.

        Exact-zero sparse execution with 8x8 tiles is the default. Select
        execution_mode='dense' for the retained dense reference. Scheduling
        does not change the uniform grid, FP64 state, sources or CFL policy.

        Optional structures are disjoint circular culverts with conservative
        post-surface exchange and zero resolved inlet jet momentum. Geometry,
        hydraulic parameters and flow history participate in checkpoint identity.

        :param bed_reconstruction: Use "constant" for historical FV1 or
            "limited_linear" for limited bed and surface traces with
            backward-Euler Manning drag.
        :param cfl_depth_bound: Use "trace_envelope" for a source-aware
            bound with limited-linear FV1 or "doubled" for the original
            FV1 timestep selection. The default depends on the bed reconstruction.
        :param cfl_trace_revision: Use 1 to replay an endpoint-only trace
            checkpoint. New trace envelopes include the dry-side fan (2).
        :param thin_film_flux_revision: Assert the recorded surface flux
            revision when reconstructing a solver from its configuration.
        """
        require_thin_film_flux_revision(recorded=thin_film_flux_revision, expected=THIN_FILM_FLUX_REVISION)
        modes = ('discharge_extrapolation','velocity_extrapolation','characteristic')
        if stage_boundary_momentum not in modes:
            raise ValueError('stage_boundary_momentum must be one of '+', '.join(modes))
        self.stage_boundary_momentum=stage_boundary_momentum
        self._stage_momentum_mode=modes.index(stage_boundary_momentum)
        flux_schemes = ('legacy_hll','contact_hll','star_hll','star_contact_hll','roe','hllc','low_froude_hll')
        if flux_scheme not in flux_schemes:
            raise ValueError('flux_scheme must be one of '+', '.join(flux_schemes))
        self.flux_scheme = flux_scheme
        self._flux_mode = -1 if flux_scheme == "low_froude_hll" else flux_schemes.index(flux_scheme)
        if bed_reconstruction not in ("constant", "limited_linear"):
            raise ValueError("FV1 bed_reconstruction requires constant or limited_linear")
        self.bed_reconstruction = bed_reconstruction
        self._linear_bed = int(bed_reconstruction == "limited_linear")
        if self._linear_bed and (flux_scheme not in FV1_ENDPOINT_FLUXES or getattr(self, "method_name", "fv1") != "fv1"):
            raise ValueError("Limited-linear bed reconstruction requires uniform FV1 with an endpoint HLL flux")
        self.cfl_depth_bound, self.cfl_trace_revision = fv1_cfl_options(
            bed_reconstruction=bed_reconstruction, cfl_depth_bound=cfl_depth_bound,
            cfl_trace_revision=cfl_trace_revision,
        )
        if not np.isfinite([nx, ny, dx, dy, gravity, dry_depth, cfl, maximum_dt, minimum_dt]).all():
            raise ValueError("Finite numerical parameters required")
        if nx < 1 or ny < 1 or min(dx, dy, gravity, maximum_dt) <= 0:
            raise ValueError("Positive grid dimensions, spacing, gravity and timestep required")
        if not 0 < cfl <= .45 or dry_depth <= 0 or not 0 <= minimum_dt <= maximum_dt:
            raise ValueError("Require 0 < CFL <= 0.45, positive dry threshold and nonnegative minimum_dt")
        self.ny, self.nx = int(ny), int(nx)
        self.dx, self.dy = float(dx), float(dy)
        self.gravity, self.dry_depth = float(gravity), float(dry_depth)
        self.cfl, self.maximum_dt, self.minimum_dt = float(cfl), float(maximum_dt), float(minimum_dt)
        self.device = wp.get_device(device)
        self.time = 0.
        self.initial_volume = 0.
        self.steps = 0
        self._graph = None
        self.last_cuda_graph = None
        self._sparse_execution = None
        self._fields = {}
        if not isinstance(compensated_water, bool):
            raise ValueError('compensated_water must be an explicit boolean')
        self.compensated_water = False
        self._water_remainder = wp.zeros(shape=(0, 0), dtype=wp.float64, device=self.device)
        if compensated_water and structures:
            raise ValueError('compensated water requires ordinary FV1 faces without culverts')
        if compensated_water:
            self.enable_compensated_water()
        if not isinstance(surface_evaporation, bool):
            raise ValueError('surface_evaporation must be an explicit boolean')
        if surface_evaporation and (flux_scheme != 'contact_hll' or stage_boundary_momentum != 'velocity_extrapolation'):
            raise ValueError('surface evaporation currently qualifies contact_hll with velocity_extrapolation only')
        if not isinstance(align_step_clock, bool):
            raise ValueError('align_step_clock must be an explicit boolean')
        self.align_step_clock = align_step_clock
        self.surface_evaporation = surface_evaporation
        shape = (self.ny, self.nx)
        self._shape = shape
        mask = np.asarray(active_mask, dtype=bool)
        if mask.shape != shape or not mask.any():
            raise ValueError("A nonempty active mask matching the grid is required")
        self._active = mask.copy()
        self._allocate(name="active", values=mask.astype(np.int32), dtype=wp.int32)
        self._allocate(name="bed", values=self._field(values=bed_elevation, nonnegative=False))
        self._allocate(name="manning", values=self._field(values=manning_n))
        for name in ("maximum", "soil", "rain_sum", "inflow", "outflow", "rain", "infil", "f0", "conductivity"):
            self._allocate(name=name, values=np.zeros(shape))
        for name in ("fd", "multiplier", "theta"):
            self._allocate(name=name, values=np.ones(shape))
        if self.surface_evaporation:
            from floodwarp.fv1_evaporation import evaporate_with_remainder
            self._evaporation_kernel = evaporate_with_remainder
            for name in ('evaporation', 'evaporation_sum'):
                self._allocate(name=name, values=np.zeros(shape))
        self.q = wp.zeros(self.nx * self.ny, dtype=wp.vec3d, device=self.device)
        self._source_depths = (
            wp.empty(self.q.size, dtype=wp.vec2d, device=self.device)
            if self.cfl_depth_bound == "trace_envelope" else None
        )
        self._fields["q"] = self.q
        self._fields["dt_histogram"] = wp.zeros(64, dtype=wp.int64, device=self.device)
        for axis, face_shape in (("x", (self.ny, self.nx + 1)), ("y", (self.ny + 1, self.nx))):
            self._allocate(name="types_" + axis, values=np.zeros(face_shape, dtype=np.int32), dtype=wp.int32)
            self._allocate(name="stages_" + axis, values=np.zeros(face_shape))
            self._allocate(name="volume_" + axis, values=np.zeros(face_shape))
            self._fields["flux_" + axis] = wp.zeros(int(np.prod(face_shape)), dtype=wp.vec3d, device=self.device)
            self._fields["pressure_" + axis] = wp.zeros(int(np.prod(face_shape)), dtype=wp.vec2d, device=self.device)
        self.ctrl = wp.zeros(20 if self._flux_mode >= 4 else 15, dtype=wp.float64, device=self.device)
        self.condition = wp.ones(1, dtype=wp.int32, device=self.device)
        self.set_rainfall_hyetograph(times_s=np.array([0., 1.e100]), rates_m_s=np.zeros(2))
        self.configure_execution(mode=execution_mode, tile_size=tile_size, dense_fraction=dense_fraction)
        self._culverts = None
        if structures:
            from floodwarp.full_swe_culverts import FV1Culverts
            self._culverts = FV1Culverts(solver=self, structures=structures)

    def _field(self, *, values, nonnegative=True):
        array = np.broadcast_to(np.asarray(values, dtype=np.float64), self._shape).copy()
        if not np.isfinite(array[self._active]).all() or (nonnegative and np.any(array[self._active] < 0)):
            raise ValueError("Fields must be finite, and rates/depth/roughness nonnegative")
        return np.where(self._active, array, 0.)

    def _allocate(self, *, name, values, dtype=wp.float64):
        self._fields[name] = wp.array(np.asarray(values).ravel(), dtype=dtype, device=self.device)

    def _assign(self, *, name, values):
        self._fields[name].assign(np.asarray(values).ravel())

    def enable_compensated_water(self):
        """Start low-part accumulation from the current FP64 water state and recorded fluxes.

        Existing totals and time are preserved. A newly enabled solver has no
        information about incremental roundoff before this physical checkpoint.
        """
        if self.compensated_water:
            return
        if getattr(self, '_culverts', None) is not None:
            raise ValueError('compensated water requires ordinary FV1 faces without culverts')
        width = max(self.ny*(self.nx+1), (self.ny+1)*self.nx)
        self._water_remainder = wp.zeros(shape=(8, width), dtype=wp.float64, device=self.device)
        self._fields['water_remainder'] = self._water_remainder
        self.compensated_water = True
        self._graph = None

    def set_water_depth(self, *, depth):
        if self.steps:
            raise ValueError("Use a complete checkpoint to replace an evolved state")
        q = self.q.numpy()
        q[:, 0] = self._field(values=depth).ravel()
        q[q[:, 0] <= self.dry_depth, 1:] = 0.
        self.q.assign(q)
        self._assign(name="maximum", values=q[:, 0])
        self.initial_volume = float(q[:, 0].sum() * self.dx * self.dy)

    def set_momentum(self, *, hu, hv):
        if self.steps:
            raise ValueError("Initial momentum can only be set before stepping")
        q = self.q.numpy()
        q[:, 1] = self._field(values=hu, nonnegative=False).ravel()
        q[:, 2] = self._field(values=hv, nonnegative=False).ravel()
        if np.any((q[:, 0] <= self.dry_depth) & np.any(q[:, 1:] != 0., axis=1)):
            raise ValueError("Nonzero initial momentum in a dry cell")
        self.q.assign(q)

    def set_source_rates(self, *, rain=None, infil=None):
        for name, values in (("rain", rain), ("infil", infil)):
            if values is not None:
                self._assign(name=name, values=self._field(values=values))

    def set_uniform_rainfall_rate(self, *, rainfall_rate):
        self.set_rainfall_hyetograph(times_s=np.array([0., 1.e100]), rates_m_s=np.full(2, rainfall_rate))

    def set_evaporation_rate(self, *, rate_m_s):
        """Offer nonnegative surface demand; actual removal is supply limited."""
        if not self.surface_evaporation:
            raise ValueError('construct with surface_evaporation=True before staging evaporation')
        self._assign(name='evaporation', values=self._field(values=rate_m_s))

    def cumulative_evaporation_m(self):
        if not self.surface_evaporation:
            return np.zeros(self._shape)
        return self._fields['evaporation_sum'].numpy().reshape(self._shape).copy()

    def set_rainfall_spatial_multiplier(self, *, multiplier):
        self._assign(name="multiplier", values=self._field(values=multiplier))

    def set_rainfall_hyetograph(self, *, times_s, rates_m_s):
        times, rates = np.asarray(times_s, dtype=np.float64), np.asarray(rates_m_s, dtype=np.float64)
        if times.ndim != 1 or times.size < 2 or rates.shape != times.shape:
            raise ValueError("At least two matching PWL rainfall nodes required")
        if not np.isfinite(times).all() or not np.isfinite(rates).all() or times[0] > self.time or np.any(np.diff(times) <= 0) or np.any(rates < 0):
            raise ValueError("Finite, increasing forcing times and nonnegative rain required")
        self._times, self._rates = times.copy(), rates.copy()
        self._rain_times = wp.array(times, dtype=wp.float64, device=self.device)
        self._rain_rates = wp.array(rates, dtype=wp.float64, device=self.device)
        self._graph = None

    def set_exponential_infiltration(self, *, f0, fd, conductivity):
        fields = {name: self._field(values=value) for name, value in (("f0", f0), ("fd", fd), ("conductivity", conductivity))}
        if np.any(fields["fd"][self._active] <= 0) or np.any(fields["f0"] < fields["conductivity"]):
            raise ValueError("Require positive decay depth and f0 >= conductivity")
        fields["fd"][~self._active] = 1.
        for name, values in fields.items():
            self._assign(name=name, values=values)

    def _boundary(self, *, axis, values, stage):
        shape = (self.ny, self.nx + 1) if axis == "x" else (self.ny + 1, self.nx)
        array = np.asarray(values)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Boundary array shape or values invalid")
        if stage:
            self._assign(name="stages_" + axis, values=array)
            return
        if np.any(array != array.astype(np.int32)) or not np.isin(array, np.arange(12)).all():
            raise ValueError("Unsupported boundary code")
        array = array.astype(np.int32)
        # Existing orientation-specific mask codes reduce to the same ghost law.
        array = np.where(np.isin(array, [4, 5, 10, 11]), 3, array)
        array = np.where(np.isin(array, [6, 7, 8, 9]), 2, array)
        padded = np.pad(self._active, ((0, 0), (1, 1)) if axis == "x" else ((1, 1), (0, 0)))
        left, right = (padded[:, :-1], padded[:, 1:]) if axis == "x" else (padded[:-1], padded[1:])
        if np.any((array != 0) & (left == right)):
            raise ValueError("Boundary types must occur on active/exterior interfaces")
        self._assign(name="types_" + axis, values=array)

    def set_boundary_type_qx(self, *, boundary_type):
        self._boundary(axis="x", values=boundary_type, stage=False)

    def set_boundary_type_qy(self, *, boundary_type):
        self._boundary(axis="y", values=boundary_type, stage=False)

    def set_boundary_stage_qx(self, *, stage):
        self._boundary(axis="x", values=stage, stage=True)

    def set_boundary_stage_qy(self, *, stage):
        self._boundary(axis="y", values=stage, stage=True)

    def configure_execution(self, *, mode, tile_size=8, dense_fraction=.65):
        """Choose dense or exact-zero sparse uniform execution.

        This changes scheduling only, so checkpoints remain portable between
        execution modes. Dense state, sources and the full CFL scan are retained.
        """
        if mode not in ('dense', 'sparse'):
            raise ValueError("FV1 execution mode must be 'dense' or 'sparse'")
        if mode == 'sparse':
            from floodwarp.sparse_fv1 import SparseFV1Execution
            self._sparse_execution = SparseFV1Execution(
                solver=self, tile_size=tile_size, dense_fraction=dense_fraction)
        else:
            self._sparse_execution = None
        self.execution_mode = mode
        self._graph = None

    def execution_diagnostics(self):
        if self._sparse_execution is not None:
            return self._sparse_execution.diagnostics(solver=self)
        return dict(execution='dense_uniform', storage='dense', resolution='uniform',
                    evaluated_cells=self.nx * self.ny,
                    evaluated_faces_x=self.ny * (self.nx + 1),
                    evaluated_faces_y=(self.ny + 1) * self.nx, scheduling_bytes=0)

    def _enqueue_sources(self):
        f = self._fields
        wp.launch(kernels.begin_step, dim=1, inputs=[self.ctrl, self._rain_times, self._rain_rates, len(self._times)], device=self.device)
        if self._source_depths is None or self._stage_momentum_mode == 2:
            # Keep the original characteristic ghost signal on unforced
            # stage faces, where the later source safeguard does not run.
            linear_bed = self._linear_bed if self._source_depths is None else 0
            wp.launch(kernels.cfl_reduce, dim=self.q.size,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["bed"], f["types_x"], f["types_y"], f["stages_x"], f["stages_y"], self.nx, self.ctrl, self.dx, self.dy, self.gravity, self.dry_depth, self.cfl,self._stage_momentum_mode,linear_bed], device=self.device)
        if self._source_depths is not None:
            from floodwarp import fv1_cfl

            wp.launch(kernel=fv1_cfl.source_depth_intervals, dim=self.q.size,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["infil"],
                        f["f0"], f["fd"], f["conductivity"], f["soil"], self.ctrl, self._source_depths],
                device=self.device)
            wp.launch(kernel=fv1_cfl.reduce_trace_cfl, dim=self.q.size,
                inputs=[self.q, f["active"], self._source_depths, f["bed"], f["types_x"],
                        f["types_y"], f["stages_x"], f["stages_y"], self.nx, self.ny, self.ctrl,
                        self.dx, self.dy, self.gravity, self.dry_depth, self.cfl, self._stage_momentum_mode,
                        self.cfl_trace_revision],
                device=self.device)
        if self._flux_mode >= 2:
            wp.launch(kernels.star_cfl_reduce,dim=self.nx*self.ny,
                inputs=[self.q,f['active'],f['bed'],f['rain'],f['multiplier'],f['infil'],f['f0'],f['fd'],
                    f['conductivity'],f['soil'],f['types_x'],f['types_y'],f['stages_x'],f['stages_y'],self.nx,self.ny,
                    self.ctrl,self.dx,self.dy,self.gravity,self.dry_depth,self.cfl,self._stage_momentum_mode],device=self.device)
        if self._stage_momentum_mode == 2:
            wp.launch(kernels.characteristic_source_bound, dim=self.nx*self.ny,
                inputs=[self.q, f['active'], f['rain'], f['multiplier'], f['infil'], f['f0'],
                    f['types_x'], f['types_y'], f['stages_x'], f['stages_y'], f['bed'], self.nx,
                    self.ctrl, self.dx, self.dy, self.gravity, self.dry_depth, self.cfl], device=self.device)
            wp.launch(kernels.validate_characteristic, dim=self.nx*self.ny,
                inputs=[self.q, f['active'], f['rain'], f['multiplier'], f['infil'], f['f0'], f['fd'],
                    f['conductivity'], f['soil'], f['bed'], f['types_x'], f['types_y'], f['stages_x'],
                    f['stages_y'], self.nx, self.ctrl, self.gravity, self.dry_depth], device=self.device)
        if self.align_step_clock:
            wp.launch(kernel=kernels.align_source_clock, dim=1, inputs=[self.ctrl], device=self.device)
        if self._sparse_execution is not None and getattr(self._sparse_execution, '_fuse_activity', False):
            self._sparse_execution.enqueue_sources(solver=self)
        else:
            wp.launch(kernels.apply_sources, dim=self.nx * self.ny,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["infil"], f["f0"], f["fd"], f["conductivity"], f["soil"], f["rain_sum"], self.ctrl, self._water_remainder], device=self.device)
        if self.surface_evaporation:
            wp.launch(kernel=self._evaporation_kernel, dim=self.nx*self.ny,
                inputs=[self.q, f['active'], f['evaporation'], f['evaporation_sum'], self.ctrl, self._water_remainder], device=self.device)

    def _enqueue_hydraulics(self):
        if self._sparse_execution is not None:
            self._sparse_execution.enqueue(solver=self)
            return
        f = self._fields
        common = [self.nx, self.ny]
        for axis, index in (("x", 0), ("y", 1)):
            wp.launch(kernels.faces, dim=f["flux_" + axis].size,
                inputs=[self.q, f["bed"], f["active"], f["types_" + axis], f["stages_" + axis], f["flux_" + axis], f["pressure_" + axis], *common, index, self.gravity, self.dry_depth,self._stage_momentum_mode,self.ctrl,self._flux_mode,self._linear_bed], device=self.device)
        wp.launch(kernels.draining, dim=self.nx * self.ny,
            inputs=[self.q, f["flux_x"], f["flux_y"], f["theta"], self.ctrl, self.nx, self.dx, self.dy], device=self.device)
        for axis, index, width in (("x", 0, self.dy), ("y", 1, self.dx)):
            wp.launch(kernels.limit_faces, dim=f["flux_" + axis].size,
                inputs=[f["flux_" + axis], f["theta"], f["active"], f["volume_" + axis], self.ctrl, *common, index, width, self._water_remainder], device=self.device)
        wp.launch(kernels.update, dim=self.nx * self.ny,
            inputs=[self.q, f["flux_x"], f["flux_y"], f["pressure_x"], f["pressure_y"], f["active"], f["manning"], f["maximum"], f["inflow"], f["outflow"], self.ctrl, *common, self.dx, self.dy, self.gravity, self.dry_depth,self._linear_bed, self._water_remainder], device=self.device)

    def _enqueue_step(self):
        if self._culverts is not None:
            self._culverts.snapshot(solver=self)
        self._enqueue_sources()
        self._enqueue_hydraulics()
        if self._culverts is not None:
            self._culverts.enqueue(solver=self)
        wp.launch(kernels.finish_step, dim=1,
            inputs=[self.ctrl, self.condition, self._fields["dt_histogram"], self.minimum_dt], device=self.device)

    def _load_extra_step_modules(self):
        """Preload extension kernels before graph capture and timing."""
        if self._source_depths is not None:
            from floodwarp import fv1_cfl

            wp.load_module(module=fv1_cfl, device=self.device)

    def _extra_loop_statistics(self, *, control):
        return {}

    def run_device_loop(self, *, duration, use_cuda_graph=None, max_steps=10000000, track_flux=False):
        """Run to an exact requested time; CUDA uses a device conditional loop.

        No CFL/state readback occurs inside a CUDA graph. CPU fallback steps
        the identical kernels with host orchestration. Minimum dt is a failure
        threshold, never a floor that overrides the stability bound. Tracking
        counts nonzero-depth Roe/HLLC face evaluations in this call only and
        adds device atomics. Leave it disabled when measuring runtime.
        """
        if not np.isfinite(duration) or duration < 0 or max_steps < 1:
            raise ValueError("Finite nonnegative duration and positive step budget required")
        if track_flux and self._flux_mode < 4:
            raise ValueError('Flux outcome counts are available for roe and hllc')
        target = self.time + duration
        if duration == 0:
            return dict(steps=0, time_s=self.time, loop_seconds=0., compilation_seconds=0., graph_capture_seconds=0.)
        ctrl = np.zeros(self.ctrl.size, dtype=np.float64)
        ctrl[0:3] = [self.time, target, 0.]
        ctrl[3] = self.steps
        ctrl[4:7] = [np.inf, 0., 0.]
        ctrl[7:9] = [0., self.maximum_dt]
        ctrl[10] = 0.
        ctrl[13] = self.steps + max_steps
        ctrl[14] = self.maximum_dt
        if track_flux:
            ctrl[15] = 1.
        self.ctrl.assign(ctrl)
        self.condition.fill_(1)
        began = perf_counter()
        wp.load_module(module=kernels, device=self.device)
        if self._sparse_execution is not None:
            from floodwarp import sparse_fv1_kernels
            wp.load_module(module=sparse_fv1_kernels, device=self.device)
        if self._culverts is not None:
            from floodwarp import full_swe_culverts
            wp.load_module(module=full_swe_culverts, device=self.device)
        self._load_extra_step_modules()
        compilation = perf_counter() - began
        capture_seconds = 0.
        graph = use_cuda_graph is not False and self.device.is_cuda
        if graph:
            with wp.ScopedDevice(device=self.device):
                supported=wp.is_conditional_graph_supported()
            if not supported and use_cuda_graph is True:
                raise ValueError('CUDA conditional graphs are not supported on this device')
            graph=supported
        if graph and self._graph is None:
            began = perf_counter()
            with wp.ScopedCapture(device=self.device, force_module_load=True) as body:
                self._enqueue_step()
            with wp.ScopedCapture(device=self.device) as loop:
                wp.capture_while(self.condition, while_body=body.graph)
            self._graph = loop.graph
            capture_seconds = perf_counter() - began
        began = perf_counter()
        if graph:
            wp.capture_launch(graph=self._graph)
            ctrl = self.ctrl.numpy()
        else:
            syncs = 0
            while True:
                self._enqueue_step()
                ctrl = self.ctrl.numpy()
                syncs += 1
                if ctrl[0] >= target or ctrl[3] >= ctrl[13] or ctrl[7]:
                    break
        elapsed = perf_counter() - began
        done = int(ctrl[3]) - self.steps
        self.time, self.steps = float(ctrl[0]), int(ctrl[3])
        if ctrl[7] < 0:
            raise ArithmeticError('Characteristic stage boundary requires incoming momentum data for supercritical or dry-land inflow')
        if ctrl[14] < self.minimum_dt:
            raise ArithmeticError("FV1 stable timestep below configured failure threshold")
        if ctrl[7] or self.time != target:
            raise ArithmeticError(f"FV1 invalid state or step budget exhausted: t={self.time}, target={target}, errors={ctrl[7]}")
        self.last_cuda_graph = bool(graph)
        stats = dict(steps=done, time_s=self.time, loop_seconds=elapsed, compilation_seconds=compilation,
                    graph_capture_seconds=capture_seconds, dt_min_s=float(ctrl[4]), dt_max_s=float(ctrl[5]),
                    dt_mean_s=duration / done, dt_rms_s=float(np.sqrt(ctrl[6] / done)),
                    host_state_syncs=1 if graph else syncs, cuda_graph=bool(graph),
                    **self._extra_loop_statistics(control=ctrl))
        if track_flux:
            stats['flux_outcomes'] = dict(zip(('faces', 'shallow_hll', 'inadmissible_hll', 'entropy_corrected'),
                                             map(int, ctrl[16:20]), strict=True))
        return stats

    def step(self, *, remaining_time=None, fixed_dt=None):
        # A requested fixed dt remains a cap; never override velocity CFL.
        cap = self.maximum_dt if fixed_dt is None else float(fixed_dt)
        if remaining_time is not None:
            cap = min(cap, remaining_time)
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("Positive step duration required")
        ctrl = np.zeros(self.ctrl.size, dtype=np.float64)
        ctrl[0:3] = [self.time, self.time + cap, 0.]
        ctrl[3:9] = [self.steps, np.inf, 0., 0., 0., min(cap, self.maximum_dt)]
        ctrl[10], ctrl[13] = 0., self.steps + 1
        ctrl[14] = self.maximum_dt
        self.ctrl.assign(ctrl)
        self._enqueue_step()
        ctrl = self.ctrl.numpy()
        self.time, self.steps = float(ctrl[0]), int(ctrl[3])
        if ctrl[7] < 0:
            raise ArithmeticError('Characteristic stage boundary requires incoming momentum data for supercritical or dry-land inflow')
        if ctrl[14] < self.minimum_dt:
            raise ArithmeticError("FV1 stable timestep below configured failure threshold")
        if ctrl[7]:
            raise ArithmeticError("Invalid finite-volume step")
        self.last_cuda_graph = False
        return float(ctrl[2])

    def get_conservative_state(self):
        return self.q.numpy().reshape(self.ny, self.nx, 3).copy()

    def get_water_depth(self):
        return self.get_conservative_state()[..., 0]

    def get_momentum(self):
        state = self.get_conservative_state()
        return state[..., 1], state[..., 2]

    def get_qx(self):
        return self._fields["flux_x"].numpy()[:, 0].reshape(self.ny, self.nx + 1).copy()

    def get_qy(self):
        return self._fields["flux_y"].numpy()[:, 0].reshape(self.ny + 1, self.nx).copy()

    def get_max_water_depth(self):
        return self._fields["maximum"].numpy().reshape(self._shape).copy()

    def cumulative_infiltration_m(self):
        return self._fields["soil"].numpy().reshape(self._shape).copy()

    def get_timestep_histogram(self):
        """Exact accepted-step counts in powers-of-two seconds; end bins open."""
        edges = [2.**(index - 32) for index in range(65)]
        edges[0], edges[-1] = 0., None
        return dict(edges_s=edges, counts=self._fields["dt_histogram"].numpy().tolist())

    def cumulative_accounting(self):
        area = self.dx * self.dy
        result = {key: float(self._fields[name].numpy().sum() * factor) for key, name, factor in
            (("rain", "rain_sum", area), ("infiltration", "soil", area), ("boundary_inflow", "inflow", 1.), ("boundary_outflow", "outflow", 1.))}
        result["storage"] = float(self.get_water_depth().sum() * area)
        result["residual"] = self.initial_volume + result["rain"] + result["boundary_inflow"] - result["infiltration"] - result["boundary_outflow"] - result["storage"]
        if self.surface_evaporation:
            result['evaporation'] = float(self.cumulative_evaporation_m().sum()*area)
            result['residual'] -= result['evaporation']
        return result

    def get_cumulative_face_volumes(self):
        return dict(qx=self._fields["volume_x"].numpy().reshape(self.ny, self.nx + 1).copy(),
                    qy=self._fields["volume_y"].numpy().reshape(self.ny + 1, self.nx).copy())

    def _configuration(self):
        configuration = dict(nx=self.nx, ny=self.ny, dx=self.dx, dy=self.dy, gravity=self.gravity,
                    dry_depth=self.dry_depth, cfl=self.cfl, maximum_dt=self.maximum_dt, minimum_dt=self.minimum_dt,
                    stage_boundary_momentum=self.stage_boundary_momentum,flux_scheme=self.flux_scheme,
                    thin_film_flux_revision=THIN_FILM_FLUX_REVISION)
        if self._linear_bed:
            configuration["bed_reconstruction"] = self.bed_reconstruction
        if self._source_depths is not None:
            configuration["cfl_depth_bound"] = self.cfl_depth_bound
            if self.cfl_trace_revision == 2:
                configuration["cfl_trace_revision"] = self.cfl_trace_revision
        if self._culverts is not None:
            configuration['culverts'] = dict(version='fv1_disjoint_circular_v1', sha256=self._culverts.identity,
                momentum='proportional_withdrawal_zero_jet_mixing', splitting='after_surface',
                accepted_maximum='composed_step')
        if self.compensated_water:
            configuration['compensated_water'] = True
        if self.align_step_clock:
            configuration['align_step_clock'] = True
        if self.surface_evaporation:
            configuration['surface_evaporation'] = dict(version=1, source_order='rain_infiltration_evaporation',
                momentum='proportional_withdrawal')
        return configuration

    def get_structure_diagnostics(self):
        return [] if self._culverts is None else self._culverts.diagnostics()

    def numerical_configuration(self):
        """Resolved boundary semantics, including when the argument was omitted."""
        return dict(solver_method='fv1',**self._configuration())

    def numerical_precision(self):
        """Return the resolved state storage and operator arithmetic."""
        return full_swe_precision(
            manning_precision=getattr(self, "manning_precision", "fp64"),
            flux_precision=getattr(self, "flux_precision", "fp64"),
            predictor_precision=getattr(self, "predictor_precision", "fp64"),
        )

    @property
    def rainfall_event_times_s(self):
        """Return a host copy of the current hyetograph knots in seconds."""
        return self._times.copy()

    def capture_interval_state(self, *, workspace=None):
        """Save mutable routing arrays on the device for same-forcing replays.

        :param workspace: Optional buffer table returned by a previous call on this solver.
        :returns: Reusable device checkpoint and the host inputs for the interval rain audit.
        """
        mutable = ('q', 'maximum', 'soil', 'rain_sum', 'inflow', 'outflow', 'rain', 'infil',
            'dt_histogram', 'volume_x', 'volume_y', 'flux_x', 'flux_y', 'pressure_x', 'pressure_y',
            'water_remainder', 'evaporation', 'evaporation_sum', 'fv2_cfl_predictor')
        fields = {name: self._fields[name] for name in mutable if name in self._fields}
        if self._culverts is not None:
            raise ValueError('interval replay requires ordinary FV1 faces without culverts')
        if (workspace is None or workspace['owner'] is not self
                or workspace['arrays'].keys() != fields.keys()):
            workspace = dict(owner=self, arrays={name: wp.empty_like(src=array) for name, array in fields.items()},
                control=wp.empty_like(src=self.ctrl))
        for name, field in fields.items():
            wp.copy(dest=workspace['arrays'][name], src=field)
        wp.copy(dest=workspace['control'], src=self.ctrl)
        workspace.update(time=self.time, steps=self.steps, initial_volume=self.initial_volume, rainfall=self._times)
        names = ['rain', 'soil', 'multiplier']
        if self.surface_evaporation:
            names.append('evaporation_sum')
        inputs = {name: self._fields[name].numpy().copy() for name in names}
        inputs['active'] = self._active.ravel().copy()
        return workspace, dict(time=self.time, rain_times=self._times.copy(), rain_rates=self._rates.copy(), arrays=inputs)

    def restore_interval_state(self, *, workspace):
        """Restore a device checkpoint under the same routing model and hyetograph.

        :param workspace: Current device checkpoint from :meth:`capture_interval_state`.
        """
        if workspace['owner'] is not self or workspace['rainfall'] is not self._times:
            raise ValueError('interval checkpoint requires its original solver and rainfall')
        for name, array in workspace['arrays'].items():
            wp.copy(dest=self._fields[name], src=array)
        wp.copy(dest=self.ctrl, src=workspace['control'])
        self.time, self.steps, self.initial_volume = workspace['time'], workspace['steps'], workspace['initial_volume']
        self.last_cuda_graph = None
        if self._sparse_execution is not None:
            self._sparse_execution.invalidate()

    def capture_state(self):
        state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                    initial_volume=self.initial_volume, arrays={key: value.numpy().copy() for key, value in self._fields.items()},
                    rain_times=self._times.copy(), rain_rates=self._rates.copy(), control=self.ctrl.numpy().copy())
        if self.flux_scheme == 'hllc':
            state['hllc_revision'] = 2
        return state

    def restore_state(self, *, state, reuse_graph_if_compatible=False):
        """Restore all state while optionally reusing compatible CUDA allocations.

        :param state: Complete FV1 checkpoint.
        :param reuse_graph_if_compatible: Retain the graph when forcing arrays coincide.
        """
        if 'numerical_method' in state and state['numerical_method'] != self._checkpoint_method():
            raise ValueError('Checkpoint configuration mismatch. Select the recorded method, limiter and flux.')
        recorded=dict(state['configuration'])
        require_thin_film_flux_revision(recorded=recorded.get("thin_film_flux_revision"),
                                        expected=THIN_FILM_FLUX_REVISION)
        # Before this option existed there was exactly one FV1 ghost law.
        # Its absence identifies legacy discharge extrapolation, never the new law.
        recorded.setdefault('stage_boundary_momentum','discharge_extrapolation')
        recorded.setdefault('flux_scheme','legacy_hll')
        if recorded['flux_scheme'] == 'hllc' and state.get('hllc_revision') != 2:
            raise ValueError('Checkpoint configuration uses the superseded experimental HLLC flux')
        if recorded != self._configuration() or set(state["arrays"]) != set(self._fields):
            raise ValueError("Checkpoint configuration/field set mismatch")
        for name, array in state["arrays"].items():
            if array.shape != self._fields[name].numpy().shape or not np.isfinite(array).all():
                raise ValueError("Checkpoint shape/nonfinite field: " + name)
        q = state["arrays"]["q"]
        if np.any(q[:, 0] < 0) or not np.array_equal(state["arrays"]["active"].astype(bool), self._active.ravel()):
            raise ValueError("Invalid checkpoint depths/mask")
        if self.surface_evaporation and any(np.any(state['arrays'][name] < 0.)
                for name in ('evaporation', 'evaporation_sum')):
            raise ValueError('Invalid checkpoint evaporation demand/loss')
        immutable = ['bed', 'manning']
        if self._culverts is not None:
            immutable.extend(['culvert_cells', 'culvert_parameters'])
        for name in immutable:
            if not np.array_equal(state["arrays"][name], self._fields[name].numpy()):
                raise ValueError("Checkpoint physical input mismatch: " + name)
        same_rain = (np.array_equal(self._times, state['rain_times'])
            and np.array_equal(self._rates, state['rain_rates']))
        if not (reuse_graph_if_compatible and same_rain):
            self.set_rainfall_hyetograph(times_s=state["rain_times"], rates_m_s=state["rain_rates"])
        for name, values in state["arrays"].items():
            self._fields[name].assign(values)
        self.ctrl.assign(state["control"])
        self.time, self.steps, self.initial_volume = state["time"], state["steps"], state["initial_volume"]
        self.last_cuda_graph = None
        if self._sparse_execution is not None:
            self._sparse_execution.invalidate()

    def _checkpoint_method(self):
        config = self.numerical_configuration()
        return dict(solver_method=config["solver_method"], limiter=config.get("limiter"),
                    integration=config.get("integration", "forward_euler"), flux_scheme=self.flux_scheme)

    def save_checkpoint(self, *, path: Path):
        state = self.capture_state()
        metadata = {name: value for name, value in state.items() if name not in ("arrays", "rain_times", "rain_rates", "control")}
        arrays = dict(state["arrays"], rain_times=state["rain_times"], rain_rates=state["rain_rates"], control=state["control"])
        metadata["numerical_method"] = self._checkpoint_method()
        resolved = dict(precision=self.numerical_precision(), execution_mode=self.execution_mode,
                        cuda_graph=self.last_cuda_graph)
        if metadata["numerical_method"]["solver_method"] == "fv1":
            resolved.update(bed_reconstruction=self.bed_reconstruction,
                            cfl_depth_bound=self.cfl_depth_bound, cfl_trace_revision=self.cfl_trace_revision)
        metadata["resolved_numerical"] = resolved
        metadata["sha256"] = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        with temporary.open("wb") as stream:
            np.savez(file=stream, metadata=json.dumps(metadata, sort_keys=True), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target=path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def load_checkpoint(self, *, path: Path):
        with np.load(file=path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            arrays = {name: saved[name].copy() for name in metadata["sha256"]}
        for name, digest in metadata.pop("sha256").items():
            if hashlib.sha256(arrays[name].tobytes()).hexdigest() != digest:
                raise ValueError("Checkpoint checksum failure: " + name)
        state = dict(metadata, rain_times=arrays.pop("rain_times"), rain_rates=arrays.pop("rain_rates"), control=arrays.pop("control"), arrays=arrays)
        self.restore_state(state=state)
