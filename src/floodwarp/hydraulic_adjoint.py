"""Discrete full-SWE linearisation at fixed accepted times (Warp CPU/CUDA).

The forward run uses the public solver unchanged. Replay invokes its hydraulic
kernels on a private state. Only inputs overwritten within ONE step are saved
for reverse mode. Branch decisions are those of the unperturbed simulation.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from . import full_swe_kernels as fv1
from . import fv1_plus_kernels as hancock
from . import fv2_kernels as muscl
from . import hancock_tiles
from .hydraulic_kernels import derivative_kernel, tangent_arguments
from .fv2_solver import FV2Solver, HancockSolver, MUSCLEulerSolver
from .full_swe_solver import FullSWESolver


@wp.kernel
def _clock(times: wp.array(dtype=wp.float64), rates: wp.array(dtype=wp.float64),
           schedule: wp.array(dtype=wp.vec3d), index: wp.array(dtype=wp.int32),
           ctrl: wp.array(dtype=wp.float64)):
    # Replay the exact binary dt. Recomputing (t + dt) - t can change it.
    point = schedule[index[0]]
    t = point[0]
    dt = point[1]
    ctrl[0] = t
    ctrl[2] = dt
    ctrl[7] = wp.float64(0.0)
    if ctrl.shape[0] >= 18:
        ctrl[17] = wp.float64(1.e100)
    end = times.shape[0] - 1
    if t >= times[end]:
        ctrl[9] = wp.float64(0.0)
        ctrl[11] = wp.float64(0.0)
    else:
        left = int(point[2])
        right = left + 1
        slope = (rates[right] - rates[left]) / (times[right] - times[left])
        ctrl[9] = rates[left] + slope * (t - times[left])
        ctrl[11] = slope


@wp.kernel
def _stage(times: wp.array(dtype=wp.float64), levels: wp.array(dtype=wp.float64),
           intervals: wp.array(dtype=wp.int32), index: wp.array(dtype=wp.int32),
           sample: wp.array(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64), stage: int):
    i = intervals[index[0]]
    fraction = wp.where(stage == 2, wp.float64(0.5), wp.float64(stage))
    sample[0] = wp.float64(1.0)
    sample[1] = levels[i] + ((ctrl[0] - times[i]) + fraction * ctrl[2]) / (times[i + 1] - times[i]) * (
        levels[i + 1] - levels[i]
    )


@dataclass
class _Launch:
    kernel: object
    dim: int
    args: list
    device: object
    copies: list

    def __post_init__(self):
        self.primal = list(self.args)
        self.forward_cmd = self.tangent_cmd = self.reverse_cmd = None

    def run(self, reverse=False):
        if reverse:
            for original, saved in self.copies:
                wp.copy(saved, original)
        if self.forward_cmd is None:
            self.forward_cmd = wp.launch(self.kernel, dim=self.dim, inputs=self.primal,
                                         device=self.device, record_cmd=True)
        self.forward_cmd.launch()

    def tangent(self):
        if self.kernel is muscl.mark_compressive_stencils:
            return
        if self.tangent_cmd is not None:
            self.tangent_cmd.launch()
            return
        dim = self.dim
        if getattr(self.kernel, "ranged", False):
            dim = self.primal[-1].size or self.primal[0].size
        args = [self.primal[i].grad for i in tangent_arguments(self.kernel)]
        self.tangent_cmd = wp.launch(derivative_kernel(self.kernel, "tangent"), dim=dim,
                                     inputs=[*self.primal, *args], device=self.device, record_cmd=True)
        self.tangent_cmd.launch()

    def reverse(self):
        if self.kernel is muscl.mark_compressive_stencils:
            return
        if self.reverse_cmd is not None:
            self.reverse_cmd.launch()
            return
        inputs = list(self.args)
        for original, saved in self.copies:
            for i, value in enumerate(inputs):
                if value is original:
                    inputs[i] = saved
        grads = [v.grad if isinstance(v, wp.array) else None for v in inputs]
        kernel = derivative_kernel(self.kernel, "reverse")
        dim = self.dim
        if getattr(self.kernel, "ranged", False):
            dim = inputs[-1].size or inputs[0].size
        self.reverse_cmd = wp.launch(kernel, dim=dim, inputs=inputs, adj_inputs=grads,
                                     adjoint=True, device=self.device, record_cmd=True)
        self.reverse_cmd.launch()


_RATES = ("rain", "multiplier", "infil", "f0", "fd", "conductivity")
_FIELDS = (*_RATES, "manning", "stages_x", "stages_y")
_STATE = ("q", "soil", "volume_x", "volume_y")


class _Step:
    """One accepted update. Static arguments and all scratch arrays are reusable."""

    def __init__(self, solver, schedule, *, use_cuda_graph=None):
        self.device = solver.device
        if use_cuda_graph is True and not self.device.is_cuda:
            raise ValueError("CUDA graph replay requires a CUDA device")
        self.capture = self.device.is_cuda and use_cuda_graph is not False
        self.warm = set()
        self.graphs = {}
        self.solver = s = solver
        knots = np.searchsorted(s._times, np.asarray(schedule)[:, 0], side="right") - 1
        self.schedule = wp.array(np.column_stack((schedule, knots)), dtype=wp.vec3d, device=self.device)
        self.index = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.launches = []
        self.scratch = []
        self.intervals = {}
        self.controls = {}
        self.state = {}
        self.f = f = dict(s._fields)
        for key in _FIELDS:
            self.controls[key] = f[key] = self.control(f[key])
        self.controls["rain_rates"] = self.control(s._rain_rates)
        for key in _STATE:
            self.state[key] = f[key] = wp.zeros_like(f[key], requires_grad=True)
        for key in ("maximum", "rain_sum", "inflow", "outflow"):
            f[key] = wp.zeros_like(f[key])
        for key in ("flux_x", "flux_y", "theta", "pressure_x", "pressure_y"):
            f[key] = self.array(f[key])
        self.ctrl = self.array(s.ctrl)
        self.add(_clock, 1, [s._rain_times, self.controls["rain_rates"], self.schedule, self.index, self.ctrl])
        if type(s) is FullSWESolver:
            self.fv1()
        else:
            self.higher_order()
        for op in self.launches:
            if op.kernel is not muscl.mark_compressive_stencils:
                derivative_kernel(op.kernel, "reverse")
        arrays = [*self.scratch, *self.state.values(), *self.intervals.values(), self.index]
        arrays.extend(a.grad for a in (*self.scratch, *self.state.values(), *self.controls.values()))
        arrays.extend(saved for op in self.launches for _, saved in op.copies)
        arrays.extend(f[key] for key in ("maximum", "rain_sum", "inflow", "outflow"))
        self.storage = sum(a.capacity for a in arrays)

    def control(self, a):
        # The original solver's arrays and grad attributes remain untouched.
        view = a.view(dtype=a.dtype)
        view.requires_grad = True
        return view

    def array(self, like):
        a = wp.zeros_like(like, requires_grad=True)
        self.scratch.append(a)
        return a

    def add(self, kernel, count, args, save=()):
        copies = []
        for a in save:
            saved = wp.empty_like(a, requires_grad=False)
            saved.grad = a.grad
            copies.append((a, saved))
            # Earlier launches must replay with this version of the input.
            for op in reversed(self.launches):
                if any(src is a for src, _ in op.copies):
                    break
                op.args = [saved if value is a else value for value in op.args]
        self.launches.append(_Launch(kernel, count, args, self.device, copies))

    def grid(self, kernel, count, args, layout=0, save=()):
        indices = self.solver._work_indices[layout]
        threads = indices.size or count
        if getattr(kernel, "ranged", False) and self.device.is_cpu:
            threads = (threads + hancock_tiles.CPU_BATCH - 1) // hancock_tiles.CPU_BATCH
        self.add(kernel, threads, [*args, indices], save)

    def fv1(self):
        f, s, ctrl = self.f, self.solver, self.ctrl
        q, a, soil = f["q"], f["active"], f["soil"]
        self.add(fv1.apply_sources, q.size, [q, a, *[f[key] for key in _RATES], soil,
                                            f["rain_sum"], ctrl], [q, soil])
        for axis, name in enumerate(("x", "y")):
            flux = f["flux_" + name]
            self.add(fv1.faces, flux.size, [q, f["bed"], a, f["types_" + name], f["stages_" + name],
                                           flux, f["pressure_" + name], s.nx, s.ny, axis, s.gravity,
                                           s.dry_depth, s._stage_momentum_mode, ctrl, s._flux_mode, s._linear_bed])
        fx, fy, theta = f["flux_x"], f["flux_y"], f["theta"]
        self.add(fv1.draining, q.size, [q, fx, fy, theta, ctrl, s.nx, s.dx, s.dy])
        for axis, name, width in ((0, "x", s.dy), (1, "y", s.dx)):
            flux = f["flux_" + name]
            self.add(fv1.limit_faces, flux.size, [flux, theta, a, f["volume_" + name],
                                                ctrl, s.nx, s.ny, axis, width], [flux])
        self.add(fv1.update, q.size, [q, fx, fy, f["pressure_x"], f["pressure_y"], a,
                                     f["manning"], f["maximum"], f["inflow"], f["outflow"],
                                     ctrl, s.nx, s.ny, s.dx, s.dy, s.gravity, s.dry_depth, s._linear_bed], [q])

    def higher_order(self):
        s, f, ctrl = self.solver, self.f, self.ctrl
        q, a, soil = f["q"], f["active"], f["soil"]
        n = q.size
        start, end = self.array(q), self.array(q)
        inv = self.array(s._inverse)
        flags = wp.zeros_like(s._shock_flags)
        amounts = self.array(s._amounts)
        fields = [a, f["manning"], soil, *[f[key] for key in _RATES], amounts]
        params = [ctrl, s.gravity, s.dry_depth, s._mixed_manning]
        sources = [q, start, end, inv, flags, *fields, f["rain_sum"], f["maximum"], *params, 0]
        compact = bool(s._donor_count.size)
        if compact:
            self.grid(muscl.begin_sources, n, [q, start, inv, flags, *fields, *params])
        else:
            self.grid(muscl.split_sources, n, [*sources, 0])
        midpoint = type(s) is HancockSolver
        rk = type(s) is FV2Solver
        stage_in = start
        fluxes = []
        # Use the face-wise donor limiter. The compact list would alias inverse
        # depth needed in reverse. Both use exactly the same donor ownership.
        empty = wp.empty(0, dtype=wp.int32, device=self.device)
        donors = wp.empty(0, dtype=wp.vec2i, device=self.device)
        scale = wp.empty(0, dtype=wp.vec2d, device=self.device)
        for stage in range(1 + int(rk)):
            stage_out = self.array(q) if rk and not stage else end
            if stage:
                inv = next_inv
                flags = next_flags
            if flags.size:
                self.grid(muscl.mark_compressive_stencils, n, [stage_in, a, flags, s.nx, s.ny,
                                                               s.dry_depth, s.gravity])
            slopes = [self.array(v) for v in s._slopes]
            free = int(s.free_boundary_reconstruction == "one_sided")
            types = [f["types_x"], f["types_y"]]
            if midpoint:
                trace, face_inv = self.array(q), self.array(inv)
                args = [stage_in, trace, inv, face_inv, *slopes, a, wp.zeros_like(s._predictor_fallback),
                        ctrl, s.dx, s.dy, s.gravity, s.dry_depth, s.cfl]
                if compact and s.limiter == "adaptive" and free and not s._mixed_predictor:
                    self.grid(hancock.adaptive_predict, n, [*args, flags, f["bed"], s.nx, s.ny, *types])
                else:
                    self.grid(hancock.slopes_predict, n, [*args, s._mixed_predictor, flags, f["bed"],
                                                          s.nx, s.ny, s._limiter_code, *types, free])
            else:
                trace, face_inv = stage_in, inv
                self.grid(muscl.slopes, n, [stage_in, inv, flags, f["bed"], a, *slopes,
                                            s.nx, s.ny, s.dry_depth, s._limiter_code, *types, free, s._mixed_predictor])
            fluxes.append([self.array(v) for v in s._flux[stage]])
            pressure = [self.array(f["pressure_" + name]) for name in ("x", "y")] if stage else [
                f["pressure_x"], f["pressure_y"]]
            for axis, name, width in ((0, "x", s.dx), (1, "y", s.dy)):
                sample = self.array(s._samples[axis])
                if s._stage_identity[name] is not None:
                    times, levels = s._stage_series[name]
                    key = "levels_" + name
                    if key not in self.controls:
                        self.controls[key] = self.control(levels)
                        idx = np.searchsorted(times.numpy(), self.schedule.numpy()[:, 0], side="right") - 1
                        if (idx < 0).any() or (idx >= times.size - 1).any():
                            raise ValueError("Stage series must cover the accepted time grid")
                        self.intervals[name] = wp.array(idx, dtype=wp.int32, device=self.device)
                    self.add(_stage, 1, [times, self.controls[key], self.intervals[name], self.index,
                                         sample, ctrl, 2 if midpoint else stage])
                raw = fluxes[stage][axis]
                self.grid(muscl.faces, raw.size, [trace, face_inv, f["bed"], a, slopes[axis],
                          types[axis], f["stages_" + name], sample, ctrl, raw, pressure[axis],
                          s.nx, s.ny, axis, width, s.gravity, s.dry_depth, s.cfl, s._stage_momentum_mode,
                          s._flux_mode, int(compact or s._omit_dry), s._mixed_flux, empty], axis + 1)
            theta = self.array(f["theta"]) if stage else f["theta"]
            self.grid(muscl.donor_budget, n, [stage_in, theta, *fluxes[stage], ctrl, s.nx,
                                             s.dx, s.dy, a, donors, empty])
            for axis, raw in enumerate(fluxes[stage]):
                self.grid(muscl.limit_faces, raw.size, [raw, theta, a, s.nx, s.ny, axis], axis + 1, [raw])
            next_inv, next_flags = self.array(inv), wp.zeros_like(flags)
            self.grid(muscl.euler, n, [stage_in, trace, stage_out, next_inv, next_flags, stage, a, *slopes,
                                      *fluxes[stage], *pressure, ctrl, s.nx, s.dx, s.dy, s.gravity, s.dry_depth, scale])
            stage_in = stage_out
        if compact:
            self.grid(muscl.end_sources, n, [q, end, *fields, f["rain_sum"], f["maximum"], *params], save=[q, soil])
        else:
            self.grid(muscl.split_sources, n, [*sources, 1 if rk else 2], save=[q, soil])
        for axis, name, width in ((0, "x", s.dy), (1, "y", s.dx)):
            flux = f["flux_" + name]
            self.grid(muscl.accept_faces, flux.size, [fluxes[0][axis], fluxes[-1][axis], flux,
                      f["volume_" + name], a, f["inflow"], f["outflow"], ctrl, s.nx, s.ny,
                      axis, width, int(compact)], axis + 1)


    def _commands(self, mode):
        if mode == "backward":
            for op in reversed(self.launches):
                op.reverse()
            return
        if mode != "forward":
            for a in self.scratch:
                a.grad.zero_()
        for op in self.launches:
            if mode == "tangent":
                op.tangent()
            op.run(mode == "reverse")

    def _dispatch(self, mode):
        if not self.capture:
            self._commands(mode)
            return
        # Warm commands once before capture. Keep the changing accepted-step
        # index outside the graph and observation scatter between both graphs.
        if mode not in self.warm:
            self._commands(mode)
            self.warm.add(mode)
            return
        if mode not in self.graphs:
            with wp.ScopedCapture(device=self.device, force_module_load=False) as region:
                self._commands(mode)
            self.graphs[mode] = region.graph
        wp.capture_launch(graph=self.graphs[mode])

    def advance(self, index, mode="forward"):
        self.index.fill_(index)
        self._dispatch(mode)

    def backward(self):
        self._dispatch("backward")


@dataclass(frozen=True)
class Observation:
    """A vector of cell or face measurements, ordered as in the solver.

    q gives h, hu or hv by component. flux_x/y gives mass or momentum
    flux per metre. Multiply component zero by face width for discharge.
    volume_x/y is the cumulative signed volume through each face.
    Use scale=dx*dy on depth for water volume and offset=bed for stage.
    """

    time: float
    nodes: object
    field: str = "q"
    component: int = 0
    scale: object = 1.
    offset: object = 0.


@wp.kernel
def _sample(data: wp.array(dtype=wp.float64), ids: wp.array(dtype=wp.int32),
            factors: wp.array(dtype=wp.float64), values: wp.array(dtype=wp.float64),
            start: int, reverse: int):
    j = wp.tid()
    if reverse == 0:
        values[start + j] = factors[j] * data[ids[j]]
    else:
        wp.atomic_add(data, ids[j], factors[j] * values[start + j])


class _Samples:
    def __init__(self, fields, observations):
        self.rows = {}
        offsets = []
        size = 0
        for row in observations:
            if row.field not in (*_STATE, "flux_x", "flux_y"):
                raise ValueError(f"Unsupported hydraulic observation {row.field}")
            arr = fields[row.field]
            width = 3 if arr.dtype == wp.vec3d else 1
            ids = np.atleast_1d(row.nodes)
            if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
                    or ids.min() < 0 or ids.max() >= arr.size or not np.isfinite(row.time)
                    or not isinstance(row.component, int) or not 0 <= row.component < width):
                raise ValueError("Invalid hydraulic observation")
            if arr.size * width > np.iinfo(np.int32).max:
                raise ValueError("Observation index exceeds int32")
            nodes = wp.array(ids * width + row.component, dtype=wp.int32, device=arr.device)
            scale = np.broadcast_to(row.scale, ids.shape).astype(float)
            offsets.append(np.broadcast_to(row.offset, ids.shape).astype(float))
            if not np.isfinite(scale).all() or not np.isfinite(offsets[-1]).all():
                raise ValueError("Nonfinite observation scale or offset")
            factors = wp.array(scale, dtype=wp.float64, device=arr.device)
            self.rows.setdefault(float(row.time), []).append((row.field, nodes, factors, size))
            size += len(ids)
        if not size:
            raise ValueError("At least one observation is required")
        self.offset = np.concatenate(offsets)
        self.data = wp.zeros(size, dtype=wp.float64, device=arr.device)

    def evaluate(self, fields, t, *, grad=False, reverse=False):
        for key, ids, factors, start in self.rows[t]:
            field = fields[key].grad if grad else fields[key]
            wp.launch(_sample, dim=ids.size, device=field.device,
                      inputs=[field.view(dtype=wp.float64).flatten(), ids, factors, self.data, start, int(reverse)])


def _copy(to, source):
    for field, dst in to.items():
        wp.copy(dst, source[field])


def _split(length, slots):
    # Binomial checkpoint capacities. With r replay levels and b checkpoints
    # C(b+r,b) steps fit. Balance the last, partially occupied level.
    from math import comb
    r = 1
    while comb(slots + r, slots) < length:
        r += 1
    return max(1, min(comb(slots + r - 1, slots), length - comb(slots + r - 2, slots - 1)))


class HydraulicLinearization:
    """Advance a dedicated full-SWE solver and retain a bounded replay state.

    The caller owns the solver and must not edit its inputs until finished.
    Step counts, CFL clipping and rejected trials are discrete decisions.
    JVP/VJP condition on the accepted grid and the executed active branches.
    """

    def __init__(self, solver, observations, *, checkpoint_budget=8, check_output=None, use_cuda_graph=None):
        if (type(solver) not in (FullSWESolver, HancockSolver, MUSCLEulerSolver, FV2Solver)
                or solver._culverts is not None or getattr(solver, "_structures", None) is not None
                or solver._flux_mode >= 4 or solver._transport_recording):
            raise ValueError("Hydraulic derivatives require uniform full SWE without structures or research fluxes")
        if use_cuda_graph is True and not solver.device.is_cuda:
            raise ValueError("CUDA graph replay requires a CUDA device")
        if type(checkpoint_budget) is not int or checkpoint_budget < 1:
            raise ValueError("checkpoint_budget must be a positive integer")
        if not wp.config.enable_backward:
            raise RuntimeError("Warp reverse kernels are disabled")
        if getattr(solver, "_mixed_predictor", False) or getattr(solver, "_mixed_flux", False):
            raise ValueError("Mixed predictor and mixed face flux derivatives are unverified")
        self.samples = _Samples(solver._fields, observations)
        self.times = {}
        schedule = []
        initial = {k: wp.clone(solver._fields[k]) for k in _STATE}
        slots = [initial]
        previous_steps = solver.steps
        for t in sorted(self.samples.rows):
            if t <= solver.time:
                raise ValueError("Each observation must follow the initial time")
            while solver.time < t:
                # If the window fits in the budget, retain all entry states
                # during the original run and skip binomial prefix replays.
                if 0 < len(schedule) < checkpoint_budget:
                    slots.append({k: wp.clone(solver._fields[k]) for k in _STATE})
                before = solver.time
                dt = solver.step(remaining_time=t-before)
                if not solver.time > before or not np.isfinite(solver.time) or dt <= 0.:
                    raise ArithmeticError("Invalid accepted full-SWE step")
                schedule.append((before, dt))
            if not np.isclose(solver.time, t, rtol=1.e-13, atol=1.e-12):
                raise ArithmeticError("The forward solver missed a requested time")
            if check_output is not None:
                check_output(t)
            self.times[t] = len(schedule)
            self.samples.evaluate(solver._fields, t)
        self.predictions = self.samples.data.numpy().copy() + self.samples.offset
        self.schedule = np.array(schedule)
        if len(schedule) != solver.steps - previous_steps:
            raise ArithmeticError("Incomplete accepted time grid")
        self.step = _Step(solver, self.schedule, use_cuda_graph=use_cuda_graph)
        self.slots = slots
        self.fully_saved = len(slots) == len(schedule)
        self.budget = min(checkpoint_budget, len(schedule))
        self.diagnostics = dict(method=solver.numerical_configuration()["solver_method"],
                                partials="native Warp", steps=len(schedule), step_replays=0,
                                checkpoint_budget=checkpoint_budget, schedule_bytes=self.step.schedule.capacity,
                                checkpoint_bytes=sum(a.capacity for d in slots for a in d.values()),
                                cuda_graphs=self.step.capture,
                                workspace_bytes=self.step.storage, time_derivative="accepted schedule")
        self._bind()

    def _bind(self):
        self.outputs = {self.times[t]: t for t in self.samples.rows}
        self.length = max(self.outputs)

    def sample(self, observations):
        """Share the same linearisation for new rows at recorded times (serial use)."""
        from copy import copy
        view = copy(self)
        view.samples = _Samples(self.step.f, observations)
        if not view.samples.rows.keys() <= self.times.keys():
            raise ValueError("Sampling must use existing output times")
        view._bind()
        view.predictions = None
        return view

    def replay(self):
        """Deterministically reconstruct observations without perturbing the original solver."""
        _copy(self.step.state, self.slots[0])
        for i in range(self.length):
            self.step.advance(i)
            if i+1 in self.outputs:
                self.samples.evaluate(self.step.f, self.outputs[i+1])
        return self.samples.data.numpy().copy() + self.samples.offset

    def _reset(self):
        for a in (*self.step.controls.values(), *self.step.state.values()):
            a.grad.zero_()

    def jvp(self, direction):
        """Map native field perturbations to a flat observation vector."""
        step = self.step
        self._reset()
        available = {**step.controls, **step.state}
        for key, value in direction.items():
            if key not in available:
                raise ValueError(f"Unsupported hydraulic control {key}")
            arr = available[key].grad
            if isinstance(value, wp.array):
                if value.dtype != arr.dtype or value.shape != arr.shape:
                    raise ValueError(f"Invalid direction for {key}")
                wp.copy(arr, value)
            else:
                v = np.ascontiguousarray(value, dtype=float)
                shape = (arr.size, 3) if arr.dtype == wp.vec3d else (arr.size,)
                if v.shape != shape or not np.isfinite(v).all():
                    raise ValueError(f"Invalid direction for {key}")
                arr.assign(v)
        for op in step.launches:
            if op.kernel is not muscl.mark_compressive_stencils:
                derivative_kernel(op.kernel, "tangent")
        _copy(step.state, self.slots[0])
        for i in range(self.length):
            step.advance(i, "tangent")
            if i+1 in self.outputs:
                self.samples.evaluate(step.f, self.outputs[i+1], grad=True)
        self.diagnostics["tangent_steps"] = self.length
        self.diagnostics["step_replays"] += self.length
        result = self.samples.data.numpy().copy()
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite hydraulic tangent")
        return result

    def _reverse(self, start, end, slot):
        step = self.step
        while end > start:
            if slot + 1 == self.budget or end == start + 1:
                _copy(step.state, self.slots[slot])
                for i in range(start, end - 1):
                    step.advance(i)
                self.replays += end - start
                step.advance(end - 1, "reverse")
                if end in self.outputs:
                    self.samples.evaluate(step.f, self.outputs[end], grad=True, reverse=True)
                step.backward()
                end -= 1
                continue
            cut = start + _split(end - start, self.budget - slot)
            _copy(step.state, self.slots[slot])
            for i in range(start, cut):
                step.advance(i)
            self.replays += cut - start
            if len(self.slots) == slot + 1:
                self.slots.append({key: wp.empty_like(v) for key, v in self.slots[0].items()})
            _copy(self.slots[slot + 1], step.state)
            self._reverse(cut, end, slot + 1)
            end = cut

    def vjp(self, forcing, *, fields=None, device=False):
        """Apply the transpose. Pass d(objective)/d(observations) for a scalar gradient."""
        weights = np.ascontiguousarray(forcing, dtype=float)
        if weights.shape != self.samples.offset.shape or not np.isfinite(weights).all():
            raise ValueError("Invalid observation forcing")
        available = {**self.step.controls, **self.step.state}
        names = list(available) if fields is None else list(fields)
        if set(names) - available.keys():
            raise ValueError("Unsupported hydraulic controls")
        self._reset()
        self.samples.data.assign(weights)
        self.replays = 0
        if self.fully_saved:
            for t in range(self.length-1, -1, -1):
                self._reverse(t, t+1, t)
        else:
            self._reverse(0, self.length, 0)
        self.diagnostics.update(checkpoints=len(self.slots), adjoint_steps=self.length,
                                checkpoint_recomputations=self.replays-self.length,
                                checkpoint_bytes=sum(a.capacity for d in self.slots for a in d.values()))
        self.diagnostics["step_replays"] += self.replays
        if device:
            return {key: wp.clone(available[key].grad) for key in names}
        result = {key: available[key].grad.numpy().copy() for key in names}
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ArithmeticError("Nonfinite hydraulic adjoint")
        return result

    def objective_gradient(self, targets, weights, **options):
        if self.predictions is None:
            self.predictions = self.replay()
        error = self.predictions - np.asarray(targets, float)
        scaled = np.asarray(weights, float) * error
        return 0.5 * float(scaled @ scaled), self.vjp(weights * scaled, **options)

