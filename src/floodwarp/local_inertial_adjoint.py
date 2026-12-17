"""Native, bounded-memory derivatives of coarse local-inertial solver.step."""

from copy import copy
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import green_ampt_adjoint as ga
from . import local_inertial_kernels as k
from . import structure_kernels as links
from .config import PRECISION_MODE
from .hydraulic_adjoint import HydraulicLinearization, Observation as _Observation, _Samples, _frontier
from .local_inertial_derivatives import Operation, differentiated, exchange, factors, forcing, physical_openings
from .local_inertial_solver import LocalInertialSolver


_STATE = (*ga._STATE, "qx", "qy")
_CONTROLS = (*ga._SOURCE, "bed_elevation", "manning_n", "boundary_stage_qx", "boundary_stage_qy")
_SOIL = {0: ("infiltration_capacity",), 1: ("infiltration_f0", "infiltration_fd", "infiltration_k"),
         2: (), 3: ga._SOIL}


@dataclass(frozen=True)
class Observation(_Observation):
    """A local depth, uptake, staggered face discharge or volume."""

    field: str = "water_depth"


def _volumes(solver):
    if not solver.track_cumulative_face_volumes:
        return ()
    kinds = ("net", "abs") if solver.track_absolute_face_volumes else ("net",)
    return tuple(f"cumulative_{kind}_{axis}_volume_m3" for kind in kinds for axis in ("qx", "qy"))


def _fields(solver):
    fields = {name: getattr(solver, name) for name in (*_STATE, "applied_infil", *_volumes(solver))}
    if solver.structures:
        fields.update(structure_volume=solver._structure_actual, structure_requested_discharge=solver._structure_q)
    return fields


class _Rows(_Samples):
    """Scalar cell and face rasters sampled by flattened row-major indices."""

    def __init__(self, fields, observations):
        self.rows = {}
        offsets = []
        size = 0
        for row in observations:
            if row.field not in fields or row.component != 0:
                raise ValueError(f"Unsupported local-inertial observation {row.field}")
            field = fields[row.field]
            ids = np.atleast_1d(row.nodes)
            if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                    or ids.min() < 0 or ids.max() >= field.size or not np.isfinite(row.time)
                    or field.size > np.iinfo(np.int32).max):
                raise ValueError("Invalid local-inertial observation")
            scale = np.broadcast_to(row.scale, ids.shape).astype(float)
            offsets.append(np.broadcast_to(row.offset, ids.shape).astype(float))
            if not np.isfinite(scale).all() or not np.isfinite(offsets[-1]).all():
                raise ValueError("Nonfinite observation scale or offset")
            nodes = wp.array(ids, dtype=wp.int32, device=field.device)
            factors = wp.array(scale, dtype=wp.float64, device=field.device)
            self.rows.setdefault(float(row.time), []).append((row.field, nodes, factors, size))
            size += ids.size
        if not size:
            raise ValueError("At least one observation is required")
        self.offset = np.concatenate(offsets)
        self.data = wp.zeros(size, dtype=wp.float64, device=field.device)


class _RoutingStep:
    def __init__(self, solver, schedule, rain, stage_x, stage_y):
        s = solver
        self.device = s.device
        self.schedule = schedule
        self.after = bool(s.apply_sources_after_momentum)
        self.green = s.infiltration_method == 3
        self.volumes = _volumes(s)
        self.state = {key: wp.empty_like(getattr(s, key), requires_grad=True)
                      for key in (*_STATE, *self.volumes)}
        self.snapshot = self.state
        self.f = {key: wp.empty_like(a, requires_grad=True) for key, a in _fields(s).items()}
        # wp.copy also transfers gradients if both endpoints own one.
        # A recomputed prefix must leave the incoming adjoint untouched.
        self.primal = {key: wp.array(ptr=field.ptr, dtype=field.dtype, shape=field.shape,
                                     device=self.device) for key, field in self.f.items()}
        self.controls = {}
        for name in (*_CONTROLS, *_SOIL[s.infiltration_method]):
            value = getattr(s, name)
            field = value.view(dtype=value.dtype)
            field.requires_grad = True
            self.controls[name] = field
        self.openings = None
        self.shape = (s.ny, s.nx)
        self.ops = []
        v = {**self.state, **self.controls}
        h, ux, uy = v["water_depth"], v["qx"], v["qy"]
        a, b = self.f["qx"], self.f["qy"]
        bed = v["bed_elevation"]
        bx, by = s.boundary_type_qx, s.boundary_type_qy
        shape = (s.ny+1, s.nx+1)
        # Raw face fluxes and pre-continuity water depth must survive the
        # overwrite for reverse mode. Their gradient arrays can be shared.
        raw_x = wp.empty_like(a, requires_grad=False)
        raw_y = wp.empty_like(b, requires_grad=False)
        mid = wp.empty_like(h, requires_grad=False)
        raw_x.grad, raw_y.grad = a.grad, b.grad
        mid.grad = self.f["water_depth"].grad
        ordinary = wp.empty_like(h, requires_grad=True)
        free = wp.empty_like(h, requires_grad=True)
        self.temps = [ordinary, free]
        self.passive = []
        if rain is not None:
            multiplier = s.rainfall_spatial_multiplier.view(dtype=wp.float64)
            multiplier.requires_grad = True
            del self.controls["rainfall_rate"]
            self.controls["rainfall_spatial_multiplier"] = multiplier
            self.series(v, "rainfall_rate", "rain_rates", rain.node_times_s, rain.node_rates_m_per_s,
                        multiplier, s.active_mask, 0, float(rain.duration_s))
        if stage_x is not None:
            self.series(v, "boundary_stage_qx", "levels_x", *stage_x, v["boundary_stage_qx"], bx, 1)
        if stage_y is not None:
            self.series(v, "boundary_stage_qy", "levels_y", *stage_y, v["boundary_stage_qy"], by, 2)
        # The production source function takes all property fields. Inactive
        # methods share a zero direction and are never offered as controls.
        dummy = wp.zeros_like(h, requires_grad=True)
        self.temps.append(dummy)
        for name in (*_SOIL[0], *_SOIL[1], *_SOIL[3]):
            if name not in v:
                v[name] = dummy
        outputs = dict(self.f, water_depth=mid)
        src = [v[key] for key in (*ga._STATE, *ga._SOURCE, *_SOIL[0], *_SOIL[1], *_SOIL[3])]
        self.source = Operation(exchange, self.shape, [
            *src, a, b, s.active_mask, s.infiltration_exclusion_mask, s.infiltration_method,
            s.source_mode, s.dry_depth, s.infiltration_cap_active, int(self.after),
            s._dx, s._dy, 1., *[outputs[key] for key in ga._OUTPUTS], s._metrics,
        ], self.device)
        if self.green:
            self.green_source(s, v, outputs, a, b)
        if not self.after:
            self.ops.append(self.source)
        depth = h if self.after else mid
        if s._metrics.size:
            for kernel, target, old, other, types, stage, spacing in (
                (k.update_qx_kernel, raw_x, ux, uy, bx, v["boundary_stage_qx"], s._dx),
                (k.update_qy_kernel, raw_y, uy, ux, by, v["boundary_stage_qy"], s._dy),
            ):
                self.add(kernel, target.shape, [
                    target, old, other, depth, bed, v["manning_n"], types, stage, spacing,
                    1., s.gravity, s.dry_depth, s.depth_epsilon, s.manning_face_mode,
                    s.use_two_dimensional_friction, s.free_outflow_mode, s._metrics, s._no_control,
                ])
        else:
            self.add(k.update_momentum_kernel, shape, [
                raw_x, raw_y, ux, uy, depth, bed, v["manning_n"], bx, v["boundary_stage_qx"],
                by, v["boundary_stage_qy"], s._dx, s._dy, 1., s.gravity, s.dry_depth,
                s.depth_epsilon, s.manning_face_mode, s.use_two_dimensional_friction, s.free_outflow_mode,
            ])
        self.add(factors, self.shape, [depth, raw_x, raw_y, s.active_mask, bx, by, s._dx, s._dy,
                                      1., s.limiter_epsilon, s.free_outflow_limiter_mode, ordinary, free, s._metrics])
        self.add(k.apply_limiter_qx_kernel, a.shape, [a, ordinary, free, bx], overwrite=raw_x)
        self.add(k.apply_limiter_qy_kernel, b.shape, [b, ordinary, free, by], overwrite=raw_y)
        if self.volumes:
            for axis, flux, width, kernel in (
                ("qx", a, s._dy, k.accumulate_face_volume_qx_kernel),
                ("qy", b, s._dx, k.accumulate_face_volume_qy_kernel),
            ):
                net = self.f[f"cumulative_net_{axis}_volume_m3"]
                absolute = self.f.get(f"cumulative_abs_{axis}_volume_m3", dummy)
                peaks = wp.zeros(flux.shape[0], dtype=wp.float64, device=self.device)
                self.passive.append(peaks)
                self.add(kernel, flux.shape, [flux, net, absolute, peaks, width,
                                              1., int(s.track_absolute_face_volumes), s._metrics])
        if self.after:
            self.ops.append(self.source)
        control = wp.zeros_like(s.lisflood_step_control)
        totals = wp.zeros_like(s.cumulative_totals)
        self.passive.extend([control, totals])
        routed = self.f["water_depth"]
        if s.structures:
            # The endpoint snapshot reads the depth before link transfers.
            # Depth receives only additive increments from the last kernel.
            routed = wp.empty_like(h, requires_grad=False)
            routed.grad = self.f["water_depth"].grad
            self.passive.append(routed)
        self.add(k.continuity_update_and_check_kernel, self.shape, [
            routed, a, b, s.active_mask, s._dx, s._dy, 1.,
            s.negative_depth_tolerance, control, 0, bx, by, totals,
            s._mass_rain_sum, s._mass_infil_sum, s._mass_other_sum,
            s._sum_factor, 0, s._metrics,
        ], overwrite=mid)
        if s.structures:
            self.structures(s, routed)
        work = [*self.state.values(), *self.f.values(), *self.temps]
        arrays = [*work, raw_x, raw_y, mid, *self.passive]
        arrays.extend(field.grad for field in (*work, *self.controls.values()))
        self.storage = sum(a.capacity for a in arrays)
        self.prepared = set()

    def add(self, kernel, shape, args, *, overwrite=None):
        self.ops.append(Operation(kernel, shape, args, self.device, overwrite=overwrite))

    def structures(self, solver, routed):
        s = solver
        area = float(s.dx) * float(s.dy)
        cells = s._structure_endpoint_cells
        ia, ib = s._structure_slot_a, s._structure_slot_b
        n = s._structure_count
        kind = s._structure_kind
        order = ("width", "height", "invert_a", "invert_b", "length", "manning",
                 "entrance", "exit", "crest", "weir_length", "weir_factor", "max_q")
        mapping = {"exit": "exit_loss", "weir_length": "crest_length", "max_q": "capacity"}
        params = {}
        for name in order:
            field = s._structure_params[name].view(dtype=wp.float64)
            field.requires_grad = True
            self.controls["structure_" + mapping.get(name, name)] = field
            params[name] = field
        height, second, requested = [wp.empty(n, dtype=wp.float64, requires_grad=True,
                                                device=self.device) for _ in range(3)]
        stage, available, total = [wp.empty(cells.size, dtype=wp.float64, requires_grad=True,
                                            device=self.device) for _ in range(3)]
        self.temps.extend((height, second, requested, stage, available, total))
        self.add(physical_openings, n, [kind, params["width"], params["height"],
                                      params["invert_a"], params["invert_b"], height, second])
        params.update(height=height, invert_b=second)
        self.add(links.snapshot_structure_endpoints, cells.size, [
            routed, self.controls["bed_elevation"], s.active_mask, s._structure_stage_placeholder,
            cells, stage, available, total, s.nx, area, 0,
        ])
        # The maximum head, cumulative gross ledgers and limiter count do
        # not feed any hydraulic operation. Keep replay writes private.
        head, pos, neg, net, peak = [wp.zeros(n, dtype=wp.float64, device=self.device) for _ in range(5)]
        count = wp.zeros(n, dtype=wp.int32, device=self.device)
        self.passive.extend((head, pos, neg, net, peak, count))
        q = self.f["structure_requested_discharge"]
        self.add(links.calculate_structure_requests, n, [
            stage, available, cells, ia, ib, kind, s._structure_one_way, *[params[key] for key in order],
            1., total, requested, q, head,
        ])
        transferred = wp.empty_like(routed, requires_grad=False)
        transferred.grad = routed.grad
        errors = wp.zeros_like(s.error_flag)
        self.passive.extend((transferred, errors))
        self.add(links.apply_structure_requests, n, [
            transferred, cells, ia, ib, available, total, requested, pos, neg, net, peak, q,
            count, self.f["structure_volume"], s.nx, area,
        ], overwrite=routed)
        # The accepted solver clamps roundoff-negative storage after
        # applying links. Retain the pre-clamp value for reverse mode.
        self.add(k.check_negative_depth_kernel, self.shape, [
            self.f["water_depth"], s.active_mask, s.negative_depth_tolerance, errors,
        ], overwrite=transferred)

    def series(self, v, key, control, times, values, base, types, axis, end=None):
        # Freeze interpolation intervals from the accepted times. Stage uses
        # the midpoint. Rain with source splitting after momentum uses t.
        nodes = np.asarray(times, dtype=float)
        t = self.schedule[:, 0].copy()
        if axis or not self.after:
            t += .5 * self.schedule[:, 1]
        idx = np.searchsorted(nodes, t, side="right") - 1
        idx = np.clip(idx, 0, len(nodes)-1)
        elapsed = np.maximum(0., t - nodes[idx])
        widths = np.r_[np.diff(nodes), 1.][idx]
        if end is not None:
            idx[t >= end] = -1
        grid = wp.array(np.column_stack((idx, elapsed, widths)), dtype=wp.float64, device=self.device)
        magnitudes = wp.array(np.asarray(values), dtype=wp.float64, device=self.device, requires_grad=True)
        self.controls[control] = magnitudes
        self.passive.extend([grid, magnitudes])
        out = wp.empty_like(base, requires_grad=True)
        self.temps.append(out)
        v[key] = out
        self.add(forcing, out.shape, [grid, magnitudes, base, types, axis, 0, out])

    def green_source(self, solver, values, outputs, qx, qy):
        self.settings = cfg = ga._Step()
        cfg.accepted = outputs["applied_infil"]
        cfg.active = solver.active_mask
        cfg.excluded = solver.infiltration_exclusion_mask
        cfg.capped = solver.infiltration_cap_active
        cfg.committed = int(self.after)
        cfg.dx, cfg.dy, cfg.metrics = solver._dx, solver._dy, solver._metrics
        self.values = ga._Inputs()
        self.d = ga._Inputs()
        self.e = ga._Outputs()
        for key in (*ga._STATE, *ga._SOURCE, *ga._SOIL):
            setattr(self.values, key, values[key])
            setattr(self.d, key, values[key].grad)
        self.values.committed_qx, self.values.committed_qy = qx, qy
        self.d.committed_qx, self.d.committed_qy = qx.grad, qy.grad
        for key in ga._OUTPUTS:
            setattr(self.e, key, outputs[key].grad)

    def restore(self, source):
        for key, field in source.items():
            wp.copy(self.state[key], field)

    def prepare(self, mode):
        if mode in self.prepared:
            return
        # Materialise the entire specialised module before requesting its
        # first command. Earlier commands must not trigger partial JIT builds.
        ops = [op for op in self.ops if mode == "forward" or not (self.green and op is self.source)]
        if mode != "forward":
            for op in ops:
                differentiated(op.kernel, mode)
        for op in ops:
            op.prepare(mode)
        self.prepared.add(mode)

    def product(self, op, mode):
        if self.green and op is self.source:
            self.settings.dt = self.dt
            wp.launch(ga._product, dim=self.shape, device=self.device,
                      inputs=[self.settings, self.values, self.d, self.e, int(mode == "reverse")])
        else:
            op.launch(mode, self.dt, self.index)

    def advance(self, index, mode="forward"):
        self.index = index
        self.dt = float(self.schedule[index, 1])
        self.prepare("forward")
        if mode != "forward":
            self.prepare(mode)
            for field in (*self.f.values(), *self.temps):
                field.grad.zero_()
        for key in self.volumes:
            wp.copy(self.primal[key], self.state[key])
            if mode == "tangent":
                wp.copy(self.f[key].grad, self.state[key].grad)
        for op in self.ops:
            if op.overwrite is not None:
                wp.copy(op.args[0], op.overwrite)
            # A Green-Ampt product reads the accepted primal sink.
            green = self.green and op is self.source
            if mode == "tangent" and not green:
                self.product(op, mode)
            op.launch("forward", self.dt, self.index)
            if mode == "tangent" and green:
                self.product(op, mode)
        for key, old in self.state.items():
            new = self.f[key]
            if mode == "reverse":
                wp.copy(new.grad, old.grad)
                old.grad.zero_()
            else:
                wp.copy(old, self.primal[key])
                if mode == "tangent":
                    wp.copy(old.grad, new.grad)

    def backward(self):
        for op in reversed(self.ops):
            self.product(op, "reverse")
        for key in self.volumes:
            wp.copy(self.state[key].grad, self.f[key].grad)


class LocalInertialLinearization(HydraulicLinearization):
    """Local derivative of a public adaptive run at its accepted time grid.

    Use a dedicated solver and keep its forcing fields and masks immutable.
    Observation nodes are flat row-major cell or staggered face indices.
    Controls have the native two-dimensional solver array shapes.
    """

    def __init__(self, solver, observations, *, checkpoint_budget=8, check_output=None,
                 device_loop=False, rainfall_hyetograph=None, stage_series_qx=None, stage_series_qy=None):
        if (type(solver) is not LocalInertialSolver or PRECISION_MODE != "fp64"
                or solver.hydraulic_geometry_mode != "coarse"
                or solver._source_subgrid_infiltration_enabled):
            raise ValueError("Local-inertial derivatives require coarse FP64")
        if type(checkpoint_budget) is not int or checkpoint_budget < 1:
            raise ValueError("checkpoint_budget must be a positive integer")
        if not wp.config.enable_backward:
            raise RuntimeError("Warp reverse kernels are disabled")
        self.samples = _Rows(_fields(solver), observations)
        device_loop = device_loop or any(v is not None for v in
                                         (rainfall_hyetograph, stage_series_qx, stage_series_qy))
        if solver.structures and device_loop:
            raise ValueError("Local-inertial structures require host stepping without series forcing")
        deferred = solver._deferred_mass_accounting or (device_loop and solver.use_reduced_mass_accounting)
        if deferred and any(row[0] == "applied_infil"
                for rows in self.samples.rows.values() for row in rows):
            raise ValueError("Per-step uptake requires accounting_interval=1")
        self.times = {}
        schedule = []
        self.slots = []
        self.slot_times = []
        span = max(self.samples.rows) - solver.simulation_time
        lower = int(np.floor(span / solver.maximum_dt))
        cuts = _frontier(lower, checkpoint_budget) if lower > checkpoint_budget else None
        last = max(self.samples.rows)
        self.slots.append({key: wp.clone(getattr(solver, key)) for key in (*_STATE, *_volumes(solver))})
        self.slot_times.append(0)
        before = solver.simulation_time

        def record(count, end):
            nonlocal before
            dt = float(solver.current_dt)
            if not end > before or not np.isfinite(dt) or dt <= 0.:
                raise ArithmeticError("Invalid accepted local-inertial step")
            schedule.append((before, dt))
            before = end
            if (end < last and len(self.slots) < checkpoint_budget
                    and (cuts is None or len(schedule) in cuts)):
                self.slots.append({key: wp.clone(getattr(solver, key)) for key in _STATE})
                self.slot_times.append(len(schedule))

        for t in sorted(self.samples.rows):
            if t <= solver.simulation_time:
                raise ValueError("Each observation must follow the initial time")
            if device_loop:
                # on_sync sees the accepted flux-buffer parity. Sampling at
                # every accepted boundary gives exact dt without subtraction.
                solver.run_device_loop(duration=t-solver.simulation_time, sync_interval=1,
                                       on_sync=record, use_cuda_graph=False,
                                       rainfall_hyetograph=rainfall_hyetograph,
                                       stage_series_qx=stage_series_qx, stage_series_qy=stage_series_qy)
            else:
                while solver.simulation_time < t:
                    solver.step(remaining_time=t-solver.simulation_time)
                    record(len(schedule)+1, solver.simulation_time)
            if not np.isclose(solver.simulation_time, t, rtol=1.e-13, atol=1.e-12):
                raise ArithmeticError("The local-inertial solver missed a requested time")
            self.times[t] = len(schedule)
            if check_output is not None:
                check_output(t)
            self.samples.evaluate(_fields(solver), t)
        self.predictions = self.samples.data.numpy().copy() + self.samples.offset
        self.schedule = np.asarray(schedule)
        self.step = _RoutingStep(solver, self.schedule, rainfall_hyetograph, stage_series_qx, stage_series_qy)
        self.fully_saved = len(self.slots) == len(schedule)
        self.budget = min(checkpoint_budget, len(schedule))
        while len(self.slots) < self.budget:
            self.slots.append({key: wp.empty_like(self.slots[0][key]) for key in _STATE})
            self.slot_times.append(-1)
        self.diagnostics = dict(method="local_inertial", partials="native Warp", steps=len(schedule),
                                checkpoint_budget=checkpoint_budget, step_replays=0,
                                schedule_bytes=self.schedule.nbytes, workspace_bytes=self.step.storage,
                                checkpoint_bytes=sum(a.capacity for slot in self.slots for a in slot.values()),
                                time_derivative="accepted schedule", sources_after_momentum=self.step.after,
                                device_loop=device_loop)
        self._bind()

    def sample(self, observations):
        view = copy(self)
        view.samples = _Rows(self.step.f, observations)
        if not view.samples.rows.keys() <= self.times.keys():
            raise ValueError("Sampling must use existing output times")
        view._bind()
        view.predictions = None
        return view

    def _reset(self):
        super()._reset()
        for key, field in self.step.controls.items():
            if key.startswith("structure_"):
                field.grad.zero_()

    def jvp(self, direction):
        self._reset()
        available = {**self.step.controls, **self.step.state}
        for key, value in direction.items():
            if key not in available:
                raise ValueError(f"Unsupported local-inertial control {key}")
            ga._assign(available[key].grad, value, key)
        self.step.restore(self.slots[0])
        for index in range(self.length):
            self.step.advance(index, "tangent")
            self._cache(index + 1)
            if index + 1 in self.outputs:
                self.samples.evaluate(self.step.f, self.outputs[index + 1], grad=True)
        self.diagnostics["tangent_steps"] = self.length
        self.diagnostics["step_replays"] += self.length
        result = self.samples.data.numpy().copy()
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite local-inertial tangent")
        return result
