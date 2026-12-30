"""GPU-native, independent first-order FP64 full shallow-water solver.

Hydraulic state is cell-centred (h, hu, hv), with south-to-north rows. Face
discharge getters return the last accepted HLL mass flux (m²/s), rather than
interpolated momentum. This solver has no SGS or local-inertial dependency.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from floodwarp.grid_metrics import upload
from floodwarp.refinement import spacing, cell_area

from floodwarp import full_swe_kernels as kernels
from floodwarp import _swe_readback as readback
from floodwarp._transport_api import NativeTransportAPI
from floodwarp.solver_defaults import (
    DEFAULT_FULL_SWE_FLUX, FV1_ENDPOINT_FLUXES, THIN_FILM_FLUX_REVISION,
    full_swe_precision, fv1_cfl_options, require_thin_film_flux_revision,
)


class FullSWESolver(NativeTransportAPI):
    def __init__(self, *, ny, nx, dx, dy, bed_elevation, manning_n, active_mask,
                 device="cpu", gravity=9.81, dry_depth=1.e-4, cfl=.4,
                 maximum_dt=1., minimum_dt=0., stage_boundary_momentum='velocity_extrapolation',
                 flux_scheme=DEFAULT_FULL_SWE_FLUX, execution_mode='sparse', tile_size=8,
                 dense_fraction=.65, structures=(), bed_reconstruction="constant",
                 cfl_depth_bound=None, cfl_trace_revision=None,
                 thin_film_flux_revision=THIN_FILM_FLUX_REVISION, surface_evaporation=False,
                 align_step_clock=False, intake_cells=None):
        """Prescribed stages use an explicitly selected ghost momentum closure.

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

        Optional structures include pumps and disjoint circular culverts with conservative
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
        :param surface_evaporation: Offer finite-supply evaporation after
            infiltration and before FV1 flux assembly. Disabled by default.
        :param align_step_clock: Use representable clock increments for
            source and hydraulic updates. Opt in for long FV1 runs.
        :param intake_cells: Optional distinct south-first (row, column)
            locations for explicit surface-water withdrawals between steps.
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
        if not isinstance(surface_evaporation, bool):
            raise ValueError("surface_evaporation must be an explicit boolean")
        if surface_evaporation and (type(self) is not FullSWESolver or flux_scheme != "contact_hll"
                                    or stage_boundary_momentum != "velocity_extrapolation"):
            raise ValueError("Surface evaporation currently qualifies FV1 contact_hll with velocity_extrapolation only")
        self.surface_evaporation = surface_evaporation
        if not isinstance(align_step_clock, bool) or (align_step_clock and type(self) is not FullSWESolver):
            raise ValueError("align_step_clock must be a boolean and requires FV1")
        self.align_step_clock = align_step_clock
        if self.align_step_clock:
            from floodwarp.fv1_evaporation import align_source_clock

            self._clock_kernel = align_source_clock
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
        if not np.isfinite([nx, ny, gravity, dry_depth, cfl, maximum_dt, minimum_dt]).all():
            raise ValueError("Finite numerical parameters required")
        if nx < 1 or ny < 1 or min(gravity, maximum_dt) <= 0:
            raise ValueError("Positive grid dimensions, spacing, gravity and timestep required")
        if not 0 < cfl <= .45 or dry_depth <= 0 or not 0 <= minimum_dt <= maximum_dt:
            raise ValueError("Require 0 < CFL <= 0.45, positive dry threshold and nonnegative minimum_dt")
        self.ny, self.nx = int(ny), int(nx)
        self.dx = spacing(dx, self.nx, "dx")
        self.dy = spacing(dy, self.ny, "dy")
        self._dx, self._dy = float(np.min(self.dx)), float(np.min(self.dy))
        self.gravity, self.dry_depth = float(gravity), float(dry_depth)
        self.cfl, self.maximum_dt, self.minimum_dt = float(cfl), float(maximum_dt), float(minimum_dt)
        self.device = wp.get_device(device)
        self._metrics = upload(self.dx, self.dy, self.nx, self.ny, self.device)
        self.time = 0.
        self.initial_volume = 0.
        self.steps = 0
        self._graph = None
        self.last_cuda_graph = None
        self._transport_recording = False
        self._transport_source_amounts = None
        self._transport_after_sources = None
        self._transport_rejected_trials = 0
        self._sparse_execution = None
        self._fields = {}
        shape = (self.ny, self.nx)
        self._shape = shape
        mask = np.asarray(active_mask, dtype=bool)
        if mask.shape != shape or not mask.any():
            raise ValueError("A nonempty active mask matching the grid is required")
        self._active = mask.copy()
        self._all_active = bool(mask.all())
        self._allocate(name="active", values=mask.astype(np.int32), dtype=wp.int32)
        self._allocate(name="bed", values=self._field(values=bed_elevation, nonnegative=False))
        self._allocate(name="manning", values=self._field(values=manning_n))
        for name in ("maximum", "soil", "rain_sum", "inflow", "outflow", "rain", "infil", "f0", "conductivity"):
            self._allocate(name=name, values=np.zeros(shape))
        if self.surface_evaporation:
            from floodwarp.fv1_evaporation import evaporate

            self._evaporation_kernel = evaporate
            for name in ("evaporation", "evaporation_sum"):
                self._allocate(name=name, values=np.zeros(shape))
        for name in ("fd", "multiplier", "theta"):
            self._allocate(name=name, values=np.ones(shape))
        self.q = wp.zeros(self.nx * self.ny, dtype=wp.vec3d, device=self.device)
        self._intakes = None
        self._distribution = None
        if intake_cells is not None:
            if type(self) is not FullSWESolver:
                raise ValueError("Surface intakes require the FV1 solver")
            from floodwarp.fv1_intakes import FV1Intakes
            self._intakes = FV1Intakes(solver=self, cells=intake_cells)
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
        self._pumps = None
        if structures:
            from floodwarp.full_swe_pumps import split_structures
            structures, self._pumps = split_structures(self, structures)
        if structures:
            from floodwarp.full_swe_culverts import FV1Culverts
            self._culverts = FV1Culverts(solver=self, structures=structures)

    def _field(self, *, values, nonnegative=True):
        array = np.broadcast_to(np.asarray(values, dtype=np.float64), self._shape)
        # Inactive cells may contain nodata. Mask once before validation.
        array = array.copy() if self._all_active else np.where(self._active, array, 0.)
        if not np.isfinite(array).all() or (nonnegative and np.any(array < 0)):
            raise ValueError("Fields must be finite, and rates/depth/roughness nonnegative")
        return array

    def _allocate(self, *, name, values, dtype=wp.float64):
        self._fields[name] = wp.array(np.asarray(values).ravel(), dtype=dtype, device=self.device)

    def _assign(self, *, name, values):
        self._fields[name].assign(np.asarray(values).ravel())

    def set_water_depth(self, *, depth):
        if self.steps or (self._intakes is not None and np.any(self._fields["abstraction_m3"].numpy())):
            raise ValueError("Use a complete checkpoint to replace an evolved state")
        q = self.q.numpy()
        q[:, 0] = self._field(values=depth).ravel()
        q[q[:, 0] <= self.dry_depth, 1:] = 0.
        self.q.assign(q)
        self._assign(name="maximum", values=q[:, 0])
        self.initial_volume = self._integrate(q[:, 0])

    def _integrate(self, depth):
        if not self._metrics.size:
            return float(depth.sum() * self.dx * self.dy)
        return float(np.sum(depth.reshape(self._shape) * cell_area(self.dx, self.dy, self._shape)))

    def set_momentum(self, *, hu, hv):
        if self.steps:
            raise ValueError("Initial momentum can only be set before stepping")
        # On CPU q.numpy() aliases the live hydraulic state.
        x = self._field(values=hu, nonnegative=False).ravel()
        y = self._field(values=hv, nonnegative=False).ravel()
        q = self.q.numpy()
        if np.any((q[:, 0] <= self.dry_depth) & ((x != 0.) | (y != 0.))):
            raise ValueError("Nonzero initial momentum in a dry cell")
        q[:, 1], q[:, 2] = x, y
        self.q.assign(q)

    def set_source_rates(self, *, rain=None, infil=None):
        prepared = {}
        for name, values in (("rain", rain), ("infil", infil)):
            if values is None:
                continue
            if np.isscalar(values):
                rate = float(values)
                if not np.isfinite(rate) or rate < 0.:
                    raise ValueError("Fields must be finite, and rates/depth/roughness nonnegative")
                if self._all_active or rate == 0.:
                    prepared[name] = rate
                    continue
            prepared[name] = self._field(values=values)
        for name, field in prepared.items():
            if np.isscalar(field):
                self._fields[name].fill_(field)
            else:
                self._assign(name=name, values=field)

    @property
    def intake_cells(self):
        """Configured intake cells in receipt order."""
        return () if self._intakes is None else self._intakes.cells

    def withdraw_surface_water(self, *, requested_m3, min_depth_m):
        """Remove available water at the current clock and return a volume receipt.

        Supply vectors in intake order. Only existing water above each minimum
        depth is eligible. This operation keeps velocity until the dry threshold.
        Capture state before a trial and restore it before replaying the trial.
        """
        if self._distribution is not None:
            raise ValueError("Cannot mix an instantaneous withdrawal with metered intakes")
        if self._intakes is None:
            raise ValueError("Construct FV1 with intake_cells before abstracting surface water")
        return self._intakes.apply(solver=self, requested_m3=requested_m3, min_depth_m=min_depth_m)

    def configure_intake_distribution(self, *, intake_groups, delivery_cells, delivery_groups):
        """Bind a metered intake network before the first trial. Returns its forcing and receipt API."""
        if (self._intakes is None or self._distribution is not None or self.steps
                or np.any(self._fields["abstraction_m3"].numpy())):
            raise ValueError("Configure metered distribution once on a fresh FV1 solver with intake_cells")
        from floodwarp.fv1_intakes import IntakeDistribution
        self._distribution = IntakeDistribution(solver=self, intake_groups=intake_groups,
            delivery_cells=delivery_cells, delivery_groups=delivery_groups)
        self._graph = None
        return self._distribution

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
        self._rain_times = wp.array(times, dtype=wp.float64, device=self.q.device)
        self._rain_rates = wp.array(rates, dtype=wp.float64, device=self.q.device)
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
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["bed"], f["types_x"], f["types_y"], f["stages_x"], f["stages_y"], self.nx, self.ctrl, self._dx, self._dy, self.gravity, self.dry_depth, self.cfl,self._stage_momentum_mode,linear_bed, self._metrics], device=self.device)
        if self._source_depths is not None:
            from floodwarp import fv1_cfl

            wp.launch(kernel=fv1_cfl.source_depth_intervals, dim=self.q.size,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["infil"],
                        f["f0"], f["fd"], f["conductivity"], f["soil"], self.ctrl, self._source_depths],
                device=self.device)
            wp.launch(kernel=fv1_cfl.reduce_trace_cfl, dim=self.q.size,
                inputs=[self.q, f["active"], self._source_depths, f["bed"], f["types_x"],
                        f["types_y"], f["stages_x"], f["stages_y"], self.nx, self.ny, self.ctrl,
                        self._dx, self._dy, self.gravity, self.dry_depth, self.cfl, self._stage_momentum_mode,
                        self.cfl_trace_revision, self._metrics],
                device=self.device)
        if self._flux_mode >= 2:
            wp.launch(kernels.star_cfl_reduce,dim=self.nx*self.ny,
                inputs=[self.q,f['active'],f['bed'],f['rain'],f['multiplier'],f['infil'],f['f0'],f['fd'],
                    f['conductivity'],f['soil'],f['types_x'],f['types_y'],f['stages_x'],f['stages_y'],self.nx,self.ny,
                    self.ctrl,self._dx,self._dy,self.gravity,self.dry_depth,self.cfl,self._stage_momentum_mode, self._metrics],device=self.device)
        if self._stage_momentum_mode == 2:
            wp.launch(kernels.characteristic_source_bound, dim=self.nx*self.ny,
                inputs=[self.q, f['active'], f['rain'], f['multiplier'], f['infil'], f['f0'],
                    f['types_x'], f['types_y'], f['stages_x'], f['stages_y'], f['bed'], self.nx,
                    self.ctrl, self._dx, self._dy, self.gravity, self.dry_depth, self.cfl, self._metrics], device=self.device)
            wp.launch(kernels.validate_characteristic, dim=self.nx*self.ny,
                inputs=[self.q, f['active'], f['rain'], f['multiplier'], f['infil'], f['f0'], f['fd'],
                    f['conductivity'], f['soil'], f['bed'], f['types_x'], f['types_y'], f['stages_x'],
                    f['stages_y'], self.nx, self.ctrl, self.gravity, self.dry_depth], device=self.device)
        if self._distribution is not None:
            self._distribution.bound_step(self)
        if self.align_step_clock:
            wp.launch(kernel=self._clock_kernel, dim=1, inputs=[self.ctrl], device=self.device)
        if self._transport_recording:
            wp.launch(kernels.apply_sources_recorded, dim=self.nx * self.ny,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["infil"], f["f0"],
                        f["fd"], f["conductivity"], f["soil"], f["rain_sum"], self.ctrl,
                        self._transport_source_amounts, self._transport_after_sources],
                device=self.device)
            if self._sparse_execution is not None and self._sparse_execution._fuse_activity:
                from floodwarp import sparse_fv1_kernels
                execution = self._sparse_execution
                execution.flags.zero_()
                wp.launch(sparse_fv1_kernels.mark_tiles, dim=self.nx * self.ny,
                    inputs=[self.q, f["active"], f["bed"], f["types_x"], f["types_y"],
                            f["stages_x"], f["stages_y"], execution.flags, self.nx,
                            execution.tile_size, execution.tiles_x], device=self.device)
        elif self._sparse_execution is not None and getattr(self._sparse_execution, '_fuse_activity', False):
            self._sparse_execution.enqueue_sources(solver=self)
        else:
            wp.launch(kernels.apply_sources, dim=self.nx * self.ny,
                inputs=[self.q, f["active"], f["rain"], f["multiplier"], f["infil"], f["f0"], f["fd"], f["conductivity"], f["soil"], f["rain_sum"], self.ctrl], device=self.device)

        if self.surface_evaporation:
            wp.launch(kernel=self._evaporation_kernel, dim=self.nx*self.ny,
                      inputs=[self.q, f["active"], f["evaporation"], f["evaporation_sum"], self.ctrl],
                      device=self.device)

    def _enqueue_hydraulics(self):
        if self._sparse_execution is not None:
            self._sparse_execution.enqueue(solver=self)
            return
        f = self._fields
        common = [self.nx, self.ny]
        for axis, index in (("x", 0), ("y", 1)):
            wp.launch(kernels.faces, dim=f["flux_" + axis].size,
                inputs=[self.q, f["bed"], f["active"], f["types_" + axis], f["stages_" + axis], f["flux_" + axis], f["pressure_" + axis], *common, index, self.gravity, self.dry_depth,self._stage_momentum_mode,self.ctrl,self._flux_mode,self._linear_bed, self._metrics], device=self.device)
        wp.launch(kernels.grid_draining, dim=self.nx * self.ny,
            inputs=[self.q, f["flux_x"], f["flux_y"], f["theta"], self.ctrl, self.nx, self._dx, self._dy, self._metrics], device=self.device)
        for axis, index, width in (("x", 0, self._dy), ("y", 1, self._dx)):
            wp.launch(kernels.limit_faces, dim=f["flux_" + axis].size,
                inputs=[f["flux_" + axis], f["theta"], f["active"], f["volume_" + axis], self.ctrl, *common, index, width, self._metrics], device=self.device)
        wp.launch(kernels.update, dim=self.nx * self.ny,
            inputs=[self.q, f["flux_x"], f["flux_y"], f["pressure_x"], f["pressure_y"], f["active"], f["manning"], f["maximum"], f["inflow"], f["outflow"], self.ctrl, *common, self._dx, self._dy, self.gravity, self.dry_depth,self._linear_bed, self._metrics], device=self.device)

    def _enqueue_step(self):
        if self._pumps is not None:
            self._pumps.snapshot(self)
        if self._culverts is not None:
            self._culverts.snapshot(solver=self)
        self._enqueue_sources()
        if self._distribution is not None:
            self._distribution.draw(self)
        self._enqueue_hydraulics()
        if self._culverts is not None:
            self._culverts.enqueue(solver=self)
        if self._pumps is not None:
            self._pumps.enqueue(self)
        if self._distribution is not None:
            self._distribution.distribute(self)
        wp.launch(kernels.finish_step, dim=1,
            inputs=[self.ctrl, self.condition, self._fields["dt_histogram"], self.minimum_dt], device=self.device)

    def _load_step_module(self, module):
        # Warp 1.17 CPU launches use block_dim=1. Match it on preload
        # so the first hydraulic step does not compile a second module.
        wp.load_module(module=module, device=self.device, block_dim=1 if self.device.is_cpu else None)

    def _load_extra_step_modules(self):
        """Preload extension kernels before graph capture and timing."""
        self._load_step_module(kernels)
        if self._source_depths is not None:
            from floodwarp import fv1_cfl

            self._load_step_module(fv1_cfl)

    def _extra_loop_statistics(self, *, control):
        return {}

    def run_device_loop(self, *, duration, use_cuda_graph=None, max_steps=10000000, track_flux=False,
                        on_accepted_step=None, use_cpu_graph=False):
        """Run to an exact requested time; CUDA uses a device conditional loop.

        By default CPU uses the host loop. Set use_cpu_graph=True to record
        and replay the native steps in a Warp CPU conditional graph. Capture
        is per call and process-wide. Do not overlap it with other Warp work
        or use it with Python hooks. Minimum dt is a failure
        threshold, never a floor that overrides the stability bound. Tracking
        counts nonzero-depth Roe/HLLC face evaluations in this call only and
        adds device atomics. Leave it disabled when measuring runtime.

        on_accepted_step(start_time, dt, end_time) observes committed states
        in the host loop, including the final step. Solver clock attributes
        are only published on return. A Python callback precludes graph capture.
        """
        if not isinstance(use_cpu_graph, bool):
            raise ValueError("use_cpu_graph must be a boolean")
        if use_cpu_graph:
            if not self.device.is_cpu or on_accepted_step is not None or use_cuda_graph:
                raise ValueError("CPU graph replay requires CPU execution without step callbacks")
            # A subclass may change inputs in Python on every trial. Capturing
            # it just once can silently freeze that forcing for the whole run.
            from floodwarp.fv2_solver import FV2Solver, HancockSolver, MUSCLEulerSolver

            if type(self) not in (FullSWESolver, FV2Solver, HancockSolver, MUSCLEulerSolver):
                raise ValueError("CPU graph replay requires a native raster solver")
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
        if self._sparse_execution is not None:
            from floodwarp import sparse_fv1_kernels
            self._load_step_module(sparse_fv1_kernels)
        if self._culverts is not None:
            from floodwarp import full_swe_culverts
            self._load_step_module(full_swe_culverts)
        if self._distribution is not None:
            from floodwarp import fv1_intakes
            self._load_step_module(fv1_intakes)
        if self._pumps is not None:
            from floodwarp import full_swe_pumps
            self._load_step_module(full_swe_pumps)
        self._load_extra_step_modules()
        compilation = perf_counter() - began
        capture_seconds = 0.
        if on_accepted_step is not None and use_cuda_graph is True:
            raise ValueError("Step callbacks require the host loop")
        graph = on_accepted_step is None and use_cuda_graph is not False and self.device.is_cuda
        if graph:
            with wp.ScopedDevice(device=self.device):
                supported=wp.is_conditional_graph_supported()
            if not supported and use_cuda_graph is True:
                raise ValueError('CUDA conditional graphs are not supported on this device')
            graph=supported
        if graph and self._graph is None:
            began = perf_counter()
            # Both native Hancock schedules preload their own kernels and
            # tile sizes. A custom step may still need additional modules.
            from floodwarp.fv2_solver import HancockSolver
            preload_all = type(self) is not HancockSolver and not getattr(self, "compact_step", False)
            if getattr(self, "_pressure", None) is not None:
                # A graph containing the pressure iteration cannot be a child
                # graph. Capture the two conditional loops inline instead.
                with wp.ScopedCapture(device=self.device, force_module_load=False) as loop:
                    wp.capture_while(self.condition, while_body=self._enqueue_step)
            else:
                with wp.ScopedCapture(device=self.device, force_module_load=preload_all) as body:
                    self._enqueue_step()
                with wp.ScopedCapture(device=self.device) as loop:
                    wp.capture_while(self.condition, while_body=body.graph)
            self._graph = loop.graph
            capture_seconds = perf_counter() - began
        if use_cpu_graph:
            began = perf_counter()
            with wp.ScopedCapture(device=self.device, force_module_load=False) as cpu_loop:
                wp.capture_while(self.condition, while_body=self._enqueue_step)
            capture_seconds = perf_counter() - began
        began = perf_counter()
        if graph or use_cpu_graph:
            wp.capture_launch(graph=self._graph if graph else cpu_loop.graph)
            ctrl = self.ctrl.numpy()
        else:
            syncs = 0
            accepted = self.steps
            start = self.time
            while True:
                self._enqueue_step()
                ctrl = self.ctrl.numpy()
                syncs += 1
                if on_accepted_step is not None and ctrl[3] > accepted and not ctrl[7]:
                    end = float(ctrl[0])
                    on_accepted_step(start, float(ctrl[2]), end)
                    start, accepted = end, int(ctrl[3])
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
                    host_state_syncs=1 if graph or use_cpu_graph else syncs,
                    cuda_graph=bool(graph), cpu_graph=use_cpu_graph,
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
        return readback.snapshot(self.q).reshape(self.ny, self.nx, 3)

    def transport_geometry(self):
        """Return the public coarse-grid geometry needed by a receipt consumer.

        Enhanced geometry and structure links require their own accepted
        transfers and are rejected by ``step_with_receipt`` in API version 1.
        """
        from floodwarp.transport_receipts import TRANSPORT_RECEIPT_API, TRANSPORT_SOURCE_REVISION

        self._validate_transport_receipts()
        return dict(api_version=TRANSPORT_RECEIPT_API, source_revision=TRANSPORT_SOURCE_REVISION,
                    method=self.numerical_configuration()["solver_method"], nx=self.nx, ny=self.ny,
                    dx=self.dx, dy=self.dy, active_mask=self._active.copy(),
                    hydraulic_geometry="coarse", row_order="south_to_north")

    def _validate_transport_receipts(self):
        if self._intakes is not None:
            raise ValueError("Transport receipts do not account for surface intakes")
        if self.surface_evaporation:
            raise ValueError("Transport receipts do not yet account for separate surface evaporation")
        configuration = self.numerical_configuration()
        if configuration.get("spatial_discretisation") == "experimental_static_block_fv1":
            raise ValueError("Static-block hydraulics require separate accepted transport links.")
        if configuration["solver_method"] not in ("fv1", "fv2", "fv1_hancock"):
            raise ValueError("Water receipt API version 1 supports FV1, FV2 and Hancock only.")
        if self._pumps is not None or self._culverts is not None or getattr(self, "_structures", None) is not None:
            raise ValueError("Structure exchanges need separate accepted transport links.")
        if self._transport_recording:
            raise RuntimeError("A native transport receipt step is already active.")

    def _enable_transport_receipts(self):
        self._graph = None
        if self._transport_source_amounts is None:
            self._transport_source_amounts = wp.zeros(self.q.size, dtype=wp.vec2d, device=self.device)
            self._transport_after_sources = wp.zeros_like(self.q)
        self._transport_recording = True
        self._transport_rejected_trials = 0

    def _transport_stage_receipts(self, *, start_time, duration, before, after):
        from floodwarp.transport_receipts import AcceptedHydraulicStage, AcceptedSourceStage

        amounts = self._transport_source_amounts.numpy().reshape(self.ny, self.nx, 2)
        source_depth = self._transport_after_sources.numpy().reshape(self.ny, self.nx, 3)[..., 0]
        stages = (AcceptedHydraulicStage(
            index=0, evaluation_time=start_time, quadrature_weight=1.0,
            water_depth_start=source_depth, water_depth_end=after,
            qx_volume=duration * np.asarray(self.dy).reshape(-1, 1) * self.get_qx(),
            qy_volume=duration * self.dx * self.get_qy()),)
        sources = (AcceptedSourceStage("before_fluxes", duration, amounts[..., 0], amounts[..., 1]),)
        return stages, sources

    def step_with_receipt(self, *, remaining_time=None, fixed_dt=None):
        """Take one actual accepted native step and return immutable water receipts.

        This explicit host coupling path records the native limited face fluxes
        and exact availability-limited source increments. It restores the full
        native state if stepping or receipt construction fails. Source and FV2
        quadrature stages remain visible; they must not be interpreted as
        consecutive physical intervals or silently netted across reversals.

        :param remaining_time: Optional upper bound from a coupled target time.
        :param fixed_dt: Optional timestep cap; native stability can reduce it.
        """
        from floodwarp.transport_receipts import AcceptedHydraulicStep

        self._validate_transport_receipts()
        checkpoint = self.capture_state()
        start_time = self.time
        before = checkpoint["arrays"]["q"].reshape(self.ny, self.nx, 3)[..., 0]
        self._enable_transport_receipts()
        try:
            duration = self.step(remaining_time=remaining_time, fixed_dt=fixed_dt)
            after = self.get_water_depth()
            stages, sources = self._transport_stage_receipts(
                start_time=start_time, duration=duration, before=before, after=after)
            return AcceptedHydraulicStep(
                method=self.numerical_configuration()["solver_method"],
                start_time=start_time, end_time=self.time, step_index=self.steps,
                water_depth_start=before, water_depth_end=after, stages=stages, sources=sources,
                native_rejected_trials=self._transport_rejected_trials)
        except BaseException:
            self.restore_state(state=checkpoint)
            raise
        finally:
            self._transport_recording = False
            self._graph = None

    def transport_state_device(self):
        """Borrow current native arrays for same-device transport kernels.

        These live references remain owned by the hydraulic solver. Use a
        device receipt or checkpoint when values must survive another step.
        """
        self._validate_transport_receipts()
        return dict(q=self.q, manning=self._fields["manning"], active=self._fields["active"],
            shape=self._shape, dx=self.dx, dy=self.dy, gravity=self.gravity,
            dry_depth=self.dry_depth, device=self.device)

    def capture_device_state(self, *, slot=None):
        """Capture a same-session rollback state without downloading fields.

        Omitted ``slot`` creates an independent saved state. An internal owner
        may supply a stable slot to reuse allocations; its next capture replaces
        that slot's previous snapshot and must follow complete commit/rollback.
        """
        if not hasattr(self, "_device_checkpoint_slots"):
            self._device_checkpoint_slots = {}
        saved = None if slot is None else self._device_checkpoint_slots.get(slot)
        if saved is None:
            saved = dict(owner=id(self), arrays={})
            if slot is not None:
                self._device_checkpoint_slots[slot] = saved
        saved.update(configuration=copy.deepcopy(self._configuration()), time=self.time,
            steps=self.steps, initial_volume=self.initial_volume,
            rain_times=self._times.copy(), rain_rates=self._rates.copy())
        for name, value in self._fields.items():
            target = saved["arrays"].get(name)
            if target is None or target.shape != value.shape or target.dtype != value.dtype:
                target = wp.empty_like(value)
                saved["arrays"][name] = target
            wp.copy(dest=target, src=value)
        for name, value in (("control", self.ctrl), ("rain_times_device", self._rain_times),
                ("rain_rates_device", self._rain_rates)):
            target = saved.get(name)
            if target is None or target.shape != value.shape:
                target = wp.empty_like(value)
                saved[name] = target
            wp.copy(dest=target, src=value)
        return saved

    def restore_device_state(self, *, state):
        """Restore an owned device checkpoint; host checkpoint import stays explicit."""
        if state.get("owner") != id(self) or state.get("configuration") != self._configuration():
            raise ValueError("Device checkpoint belongs to a different hydraulic configuration")
        if set(state["arrays"]) != set(self._fields):
            raise ValueError("Device checkpoint field set mismatch")
        for name, saved in state["arrays"].items():
            current = self._fields[name]
            if (not isinstance(saved, wp.array) or saved.shape != current.shape
                    or saved.dtype != current.dtype or saved.device != current.device):
                raise ValueError("Device checkpoint field mismatch: " + name)
        for name, saved in state["arrays"].items():
            wp.copy(dest=self._fields[name], src=saved)
        wp.copy(dest=self.ctrl, src=state["control"])
        self._times, self._rates = state["rain_times"].copy(), state["rain_rates"].copy()
        for name, key in (("_rain_times", "rain_times_device"), ("_rain_rates", "rain_rates_device")):
            current, saved = getattr(self, name), state[key]
            if current.shape != saved.shape:
                current = wp.empty_like(saved)
                setattr(self, name, current)
            wp.copy(dest=current, src=saved)
        self.time, self.steps, self.initial_volume = state["time"], state["steps"], state["initial_volume"]
        self._graph = None
        self.last_cuda_graph = None
        if self._sparse_execution is not None:
            self._sparse_execution.invalidate()
        if getattr(self, "_tiles", None) is not None:
            self._tiles.previous.fill_(1)

    def step_with_device_receipt(self, *, remaining_time=None, fixed_dt=None, checkpoint=None):
        """Advance one native step and retain owned Warp water/flux/source arrays.

        Only the native small timestep/status control is read on the host.
        Pass an entry checkpoint from the enclosing transport transaction to
        share its rollback allocation. Call ``receipt.to_host()`` for export.
        """
        from floodwarp.transport_device import accepted_device_step

        self._validate_transport_receipts()
        saved = self.capture_device_state(slot="native_device_receipt") if checkpoint is None else checkpoint
        if saved.get("owner") != id(self) or saved.get("time") != self.time or saved.get("steps") != self.steps:
            raise ValueError("Device receipt requires the current hydraulic entry checkpoint")
        start_time = self.time
        self._enable_transport_receipts()
        try:
            duration = self.step(remaining_time=remaining_time, fixed_dt=fixed_dt)
            return accepted_device_step(self, start_time=start_time, duration=duration,
                entry_q=saved["arrays"]["q"])
        except BaseException:
            self.restore_device_state(state=saved)
            raise
        finally:
            self._transport_recording = False
            self._graph = None

    def get_water_depth(self):
        return readback.first_component(self.q).reshape(self._shape)

    def get_momentum(self):
        state = readback.momentum(self.q).reshape(self.ny, self.nx, 2)
        return state[..., 0], state[..., 1]

    def get_qx(self):
        return readback.first_component(self._fields["flux_x"]).reshape(self.ny, self.nx + 1)

    def get_qy(self):
        return readback.first_component(self._fields["flux_y"]).reshape(self.ny + 1, self.nx)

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
        if self.q.device.is_cuda:
            rain, soil, storage, incoming, outgoing, evaporation = readback.raster_totals(self)
        else:
            rain = self._integrate(self._fields["rain_sum"].numpy())
            soil = self._integrate(self._fields["soil"].numpy())
            incoming = float(self._fields["inflow"].numpy().sum())
            outgoing = float(self._fields["outflow"].numpy().sum())
            storage = self._integrate(self.q.numpy()[:, 0])
            if self.surface_evaporation:
                evaporation = self._integrate(self._fields["evaporation_sum"].numpy())
        result = dict(rain=rain, infiltration=soil, boundary_inflow=incoming,
                      boundary_outflow=outgoing, storage=storage)
        result["residual"] = self.initial_volume + result["rain"] + result["boundary_inflow"] - result["infiltration"] - result["boundary_outflow"] - result["storage"]
        if self.surface_evaporation:
            result["evaporation"] = evaporation
            result["residual"] -= result["evaporation"]
        if self._intakes is not None:
            result["abstraction"] = float(self._fields["abstraction_m3"].numpy().sum())
            result["residual"] -= result["abstraction"]
        if self._pumps is not None:
            result["pump_outflow"] = float(self._pumps.records.numpy()[self._pumps.external, 1].sum())
            result["residual"] -= result["pump_outflow"]
        return result

    def get_cumulative_face_volumes(self):
        return dict(qx=self._fields["volume_x"].numpy().reshape(self.ny, self.nx + 1).copy(),
                    qy=self._fields["volume_y"].numpy().reshape(self.ny + 1, self.nx).copy())

    def _configuration(self):
        configuration = dict(nx=self.nx, ny=self.ny, dx=np.asarray(self.dx).tolist(), dy=np.asarray(self.dy).tolist(), gravity=self.gravity,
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
        if self.align_step_clock:
            configuration["align_step_clock"] = True
        if self._intakes is not None:
            configuration["intake_cells"] = [list(rc) for rc in self.intake_cells]
        if self._distribution is not None:
            configuration["intake_distribution"] = dict(version=1, sha256=self._distribution.identity)
        if self._pumps is not None:
            configuration["pumps"] = dict(version=1, sha256=self._pumps.identity)
        if self.surface_evaporation:
            configuration["surface_evaporation"] = dict(version=1, source_order="rain_infiltration_evaporation",
                                                         momentum="proportional_withdrawal")
        return configuration

    def get_structure_diagnostics(self):
        passive = getattr(self, "_structures", None) or self._culverts
        rows = [] if passive is None else passive.diagnostics()
        if self._pumps is not None:
            rows.extend(self._pumps.diagnostics())
        return rows

    def set_pump_enabled(self, *, enabled):
        """Set individual pump enable flags by ID between hydraulic steps."""
        if self._pumps is None:
            raise ValueError("Configure pump structures before switching them")
        self._pumps.switch(enabled)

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

    def capture_state(self):
        state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                    initial_volume=self.initial_volume, arrays={key: readback.snapshot(value) for key, value in self._fields.items()},
                    rain_times=self._times.copy(), rain_rates=self._rates.copy(), control=readback.snapshot(self.ctrl))
        if self.flux_scheme == 'hllc':
            state['hllc_revision'] = 2
        return state

    def restore_state(self, *, state):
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
        if np.shape(state["control"]) != self.ctrl.shape:
            raise ValueError("Checkpoint control shape mismatch")
        for name, array in state["arrays"].items():
            target = self._fields[name]
            # A Warp vector adds its component dimensions to the host shape.
            shape = target.shape + getattr(target.dtype, "_shape_", ())
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Checkpoint shape/nonfinite field: " + name)
        if self.surface_evaporation and any(np.any(state["arrays"][name] < 0.)
                                            for name in ("evaporation", "evaporation_sum")):
            raise ValueError("Invalid checkpoint evaporation demand/loss")
        if self._intakes is not None and np.any(state["arrays"]["abstraction_m3"] < 0.):
            raise ValueError("Invalid checkpoint abstraction volume")
        if self._distribution is not None:
            self._distribution.validate(state["arrays"])
        if self._pumps is not None:
            self._pumps.validate(state["arrays"])
        q = state["arrays"]["q"]
        if np.any(q[:, 0] < 0) or not np.array_equal(state["arrays"]["active"].astype(bool), self._active.ravel()):
            raise ValueError("Invalid checkpoint depths/mask")
        immutable = ['bed', 'manning']
        if self._culverts is not None:
            immutable.extend(['culvert_cells', 'culvert_parameters'])
        for name in immutable:
            if not np.array_equal(state["arrays"][name], self._fields[name].numpy()):
                raise ValueError("Checkpoint physical input mismatch: " + name)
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
