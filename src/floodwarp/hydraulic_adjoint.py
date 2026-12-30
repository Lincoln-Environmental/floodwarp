"""Discrete full-SWE linearisation at fixed accepted times (Warp CPU/CUDA).

The forward run uses the public solver unchanged. Replay invokes its hydraulic
kernels on a private state. Only inputs overwritten within ONE step are saved
for reverse mode. Branch decisions are those of the unperturbed simulation.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import warp as wp

from . import full_swe_kernels as fv1
from . import fv1_plus_kernels as hancock
from . import fv2_kernels as muscl
from . import hancock_tiles
from .hancock_structures import Opening
from .hancock_structure_adjoint import ENDPOINT_PULLBACKS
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
def _fv1_stage(times: wp.array(dtype=wp.float64), levels: wp.array(dtype=wp.float64),
               intervals: wp.array(dtype=wp.int32), index: wp.array(dtype=wp.int32),
               ctrl: wp.array(dtype=wp.float64), output: wp.array(dtype=wp.float64)):
    face = wp.tid()
    i = intervals[index[0]]
    slope = (levels[i + 1] - levels[i]) / (times[i + 1] - times[i])
    output[face] = levels[i] + slope * (ctrl[0] - times[i])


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


@wp.kernel
def _link_discharge(actual: wp.array(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64),
                    discharge: wp.array(dtype=wp.float64)):
    k = wp.tid()
    discharge[k] = actual[k] / ctrl[2]


@wp.kernel
def _culvert_receipt(ledger: wp.array2d(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64),
                     volume: wp.array(dtype=wp.float64), discharge: wp.array(dtype=wp.float64)):
    k = wp.tid()
    discharge[k] = ledger[k, 0]
    volume[k] = ledger[k, 0] * ctrl[2]


@wp.kernel(enable_backward=False)
def _opening_chain(openings: wp.array(dtype=Opening), width: wp.array(dtype=wp.float64),
                   height: wp.array(dtype=wp.float64), inlet: wp.array(dtype=wp.float64),
                   outlet: wp.array(dtype=wp.float64), crest: wp.array(dtype=wp.float64),
                   reverse: int):
    # Match hancock_structures.opening. One surveyed parameter can own
    # several entries of a packed opening.
    i = wp.tid()
    kind = openings[i].kind
    if kind == 0:
        if reverse == 0:
            height[i] = width[i]
        else:
            width[i] += height[i]
            height[i] = wp.float64(0.)
    elif kind == 4:
        if reverse == 0:
            outlet[i] = inlet[i]
        else:
            inlet[i] += outlet[i]
            outlet[i] = wp.float64(0.)
    elif kind == 2 or kind == 3:
        if reverse == 0:
            inlet[i] = crest[i]
            outlet[i] = crest[i]
        else:
            crest[i] += inlet[i]+outlet[i]
            inlet[i] = wp.float64(0.)
            outlet[i] = wp.float64(0.)


@wp.kernel(enable_backward=False)
def _sill_chain(incident: wp.array(dtype=wp.int32), inlet: wp.array(dtype=wp.float64),
                outlet: wp.array(dtype=wp.float64), sill: wp.array(dtype=wp.float64), reverse: int):
    # Within the fixed incident ordering, each link contributes exactly
    # one inlet sill and one outlet sill, even at shared endpoints.
    i = wp.tid()
    side = incident[i]
    j = wp.abs(side)-1
    if reverse == 0:
        sill[i] = wp.where(side > 0, inlet[j], outlet[j])
    elif side > 0:
        inlet[j] += sill[i]
    else:
        outlet[j] += sill[i]


_PASSIVE = (muscl.mark_compressive_stencils, muscl.reset_tiles, muscl.schedule_faces)


@dataclass
class _Launch:
    kernel: object
    dim: int
    args: list
    device: object
    copies: list
    tile_threads: int = 0

    def __post_init__(self):
        self.primal = list(self.args)
        self.forward_cmd = self.tangent_cmd = self.reverse_cmd = None

    def resize(self, threads):
        # CPU count is already in host memory. A CUDA launch always uses a
        # padded grid and rejects threads beyond the device-side work count.
        if not self.tile_threads or self.tile_threads == threads:
            return
        self.tile_threads = threads
        if not getattr(self.kernel, "ranged", False):
            self.dim = threads
            if self.forward_cmd is not None:
                self.forward_cmd.set_dim(threads)
        for command in (self.tangent_cmd, self.reverse_cmd):
            if command is not None:
                command.set_dim(threads)

    def derivative(self, mode):
        if mode == "reverse" and self.kernel in ENDPOINT_PULLBACKS:
            return ENDPOINT_PULLBACKS[self.kernel][0]
        return derivative_kernel(self.kernel, mode, tiled=bool(self.tile_threads))

    def derivative_dim(self):
        if self.tile_threads:
            return self.tile_threads
        if getattr(self.kernel, "ranged", False):
            return self.primal[-1].size or self.primal[0].size
        return self.dim

    def run(self, reverse=False):
        if reverse:
            for original, saved in self.copies:
                wp.copy(saved, original)
        if self.forward_cmd is None:
            kernel = self.kernel.tile_kernel if self.tile_threads else self.kernel
            self.forward_cmd = wp.launch(kernel, dim=self.dim, inputs=self.primal,
                                         device=self.device, record_cmd=True)
        self.forward_cmd.launch()

    def tangent(self):
        if self.kernel in _PASSIVE:
            return
        if self.tangent_cmd is not None:
            self.tangent_cmd.launch()
            return
        args = [self.primal[i].grad for i in tangent_arguments(self.kernel)]
        self.tangent_cmd = wp.launch(self.derivative("tangent"), dim=self.derivative_dim(),
                                     inputs=[*self.primal, *args], device=self.device, record_cmd=True)
        self.tangent_cmd.launch()

    def reverse(self):
        if self.kernel in _PASSIVE:
            return
        if self.reverse_cmd is not None:
            self.reverse_cmd.launch()
            return
        inputs = list(self.args)
        for original, saved in self.copies:
            for i, value in enumerate(inputs):
                if value is original:
                    inputs[i] = saved
        if self.kernel in ENDPOINT_PULLBACKS:
            kernel, indices = ENDPOINT_PULLBACKS[self.kernel]
            gradients = [inputs[k].grad for k in indices]
            self.reverse_cmd = wp.launch(kernel, dim=self.derivative_dim(), device=self.device,
                                         inputs=[*inputs, *gradients], record_cmd=True)
            self.reverse_cmd.launch()
            return
        grads = [v.grad if isinstance(v, wp.array) else None for v in inputs]
        if self.tile_threads:
            # Warp requires an adjoint struct even for this integer-only layout.
            grads[-1] = hancock_tiles.TileGrid()
        self.reverse_cmd = wp.launch(self.derivative("reverse"), dim=self.derivative_dim(),
                                     inputs=inputs, adj_inputs=grads,
                                     adjoint=True, device=self.device, record_cmd=True)
        self.reverse_cmd.launch()


_RATES = ("rain", "multiplier", "infil", "f0", "fd", "conductivity")
_FIELDS = (*_RATES, "manning", "stages_x", "stages_y")
_STATE = ("q", "soil", "volume_x", "volume_y")
_GEOMETRY = ("width", "height", "invert_a", "invert_b", "crest")
_LINK_FIELDS = (*_GEOMETRY, "manning", "length", "entrance", "exit_loss", "weir_factor", "crest_length", "capacity")


def _culvert_column(array, column):
    return wp.array(ptr=array.ptr + array.strides[1]*column, dtype=wp.float64, shape=(array.shape[0],),
                    strides=(array.strides[0],), device=array.device)


def _opening_field(openings, name):
    # Each link owns one native Opening. Borrow a typed strided view of an
    # independent coefficient without copying the records to or from host.
    offset = getattr(openings.dtype.ctype, name).offset
    return wp.array(ptr=openings.ptr + offset, dtype=wp.float64, shape=openings.shape,
                    strides=openings.strides, device=openings.device)


class _Step:
    """One accepted update. Static arguments and all scratch arrays are reusable."""

    def __init__(self, solver, schedule, *, use_cuda_graph=None, fv1_series=None):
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
        self.openings = None
        self.sill = None
        self.link_scratch = []
        self.state = {}
        self.f = f = dict(s._fields)
        for key in _FIELDS:
            self.controls[key] = f[key] = self.control(f[key])
        self.controls["rain_rates"] = self.control(s._rain_rates)
        for key in _STATE:
            self.state[key] = f[key] = wp.zeros_like(f[key], requires_grad=True)
        if s.surface_evaporation:
            self.controls["evaporation"] = f["evaporation"] = self.control(f["evaporation"])
            loss = wp.zeros_like(f["evaporation_sum"], requires_grad=True)
            self.state["evaporation_sum"] = f["evaporation_sum"] = loss
        for key in ("maximum", "rain_sum", "inflow", "outflow"):
            f[key] = wp.zeros_like(f[key])
        for key in ("flux_x", "flux_y", "theta", "pressure_x", "pressure_y"):
            f[key] = self.array(f[key])
        self.ctrl = self.array(s.ctrl)
        self.tiles = None
        self.dynamic_work = []
        self.snapshot = dict(self.state)
        if type(s) is HancockSolver and s._tiles is not None:
            self.tiles = hancock_tiles.HancockTiles(nx=s.nx, ny=s.ny, device=s.device)
            self.snapshot["tile_previous"] = self.tiles.previous
            self.tile_solver = SimpleNamespace(
                q=f["q"], _fields=f, ctrl=self.ctrl, device=s.device, nx=s.nx, ny=s.ny,
                compact_step=False, _structures=None, _launch=s._launch,
            )
            if self.device.is_cpu:
                self.tile_count = self.tiles.count.numpy()
        self.reset_on_seek = []
        self.add(_clock, 1, [s._rain_times, self.controls["rain_rates"], self.schedule, self.index, self.ctrl])
        if type(s) is FullSWESolver:
            if fv1_series is not None:
                for axis, forcing in zip(("x", "y"), fv1_series, strict=True):
                    if forcing is None:
                        continue
                    times, levels = forcing
                    idx = np.searchsorted(times, np.asarray(schedule)[:, 0], side="right") - 1
                    if (idx < 0).any() or (idx >= len(times)-1).any():
                        raise ValueError("FV1 stage series must cover the accepted time grid")
                    nodes = wp.array(times, dtype=wp.float64, device=self.device)
                    knot = wp.array(idx, dtype=wp.int32, device=self.device)
                    data = wp.array(levels, dtype=wp.float64, device=self.device, requires_grad=True)
                    self.controls["levels_" + axis] = data
                    self.intervals["times_" + axis] = nodes
                    self.intervals[axis] = knot
                    self.intervals["levels_" + axis] = data
                    key = "stages_" + axis
                    del self.controls[key]
                    f[key] = self.array(f[key])
                    self.add(_fv1_stage, f[key].size, [nodes, data, knot, self.index, self.ctrl, f[key]])
            self.fv1()
            if s._culverts is not None:
                self.culverts()
        else:
            self.higher_order()
            if s._structures is not None:
                self.structures()
        for op in self.launches:
            if op.kernel not in _PASSIVE:
                op.derivative("reverse")
        arrays = [*self.scratch, *self.state.values(), *self.intervals.values(), self.index]
        arrays.extend(a.grad for a in (*self.scratch, *self.state.values()))
        arrays.extend(a.grad for k, a in self.controls.items() if not k.startswith("structure_"))
        if self.openings is not None:
            arrays.extend([self.openings.grad, *self.link_scratch])
        arrays.extend(saved for op in self.launches for _, saved in op.copies)
        arrays.extend(f[key] for key in ("maximum", "rain_sum", "inflow", "outflow"))
        if self.tiles is not None:
            t = self.tiles
            arrays.extend([t.seed, t.previous, t.current, t.tiles, t.count])
        arrays.extend(self.dynamic_work)
        self.storage = sum(a.capacity for a in arrays)

    def restore(self, source):
        for key, field in source.items():
            wp.copy(self.snapshot[key], field)
        if self.tiles is not None:
            # A random seek can leave a wet, out-of-window scratch value
            # across a tile edge. Restore the release mask, clear stale
            # stencils and regenerate the trial list from the new state.
            for field in self.reset_on_seek:
                field.zero_()

    def schedule_tiles(self):
        self.tiles.enqueue(solver=self.tile_solver, distributed_forcing=False)
        wp.copy(self.tiles.previous, self.tiles.current)
        if self.device.is_cpu:
            threads = max(1, int(self.tile_count[0]) * hancock_tiles.TILE_AREA)
            for op in self.launches:
                op.resize(threads)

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
        if self.tiles is not None:
            work = self.tiles.grids[layout]
            dim = work.stride if getattr(kernel, "ranged", False) else self.tiles.threads
            self.add(kernel, dim, [*args, work], save)
            self.launches[-1].tile_threads = self.tiles.threads
            return
        indices = self.solver._work_indices[layout]
        threads = indices.size or count
        if kernel is muscl.faces and self.solver._dynamic:
            threads = (args[-2].size - 1) * muscl.TILE_FACES
        if getattr(kernel, "ranged", False) and self.device.is_cpu:
            threads = (threads + hancock_tiles.CPU_BATCH - 1) // hancock_tiles.CPU_BATCH
        self.add(kernel, threads, [*args, indices], save)

    def fv1(self):
        f, s, ctrl = self.f, self.solver, self.ctrl
        q, a, soil = f["q"], f["active"], f["soil"]
        self.add(fv1.apply_sources, q.size, [q, a, *[f[key] for key in _RATES], soil,
                                            f["rain_sum"], ctrl], [q, soil])
        if s.surface_evaporation:
            self.add(s._evaporation_kernel, q.size, [q, a, f["evaporation"], f["evaporation_sum"], ctrl], [q])
        for axis, name in enumerate(("x", "y")):
            flux = f["flux_" + name]
            self.add(fv1.faces, flux.size, [q, f["bed"], a, f["types_" + name], f["stages_" + name],
                                           flux, f["pressure_" + name], s.nx, s.ny, axis, s.gravity,
                                           s.dry_depth, s._stage_momentum_mode, ctrl, s._flux_mode, s._linear_bed, s._metrics])
        fx, fy, theta = f["flux_x"], f["flux_y"], f["theta"]
        self.add(fv1.grid_draining, q.size, [q, fx, fy, theta, ctrl, s.nx, s._dx, s._dy, s._metrics])
        for axis, name, width in ((0, "x", s._dy), (1, "y", s._dx)):
            flux = f["flux_" + name]
            self.add(fv1.limit_faces, flux.size, [flux, theta, a, f["volume_" + name],
                                                ctrl, s.nx, s.ny, axis, width, s._metrics], [flux])
        self.add(fv1.update, q.size, [q, fx, fy, f["pressure_x"], f["pressure_y"], a,
                                     f["manning"], f["maximum"], f["inflow"], f["outflow"],
                                     ctrl, s.nx, s.ny, s._dx, s._dy, s.gravity, s.dry_depth, s._linear_bed, s._metrics], [q])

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
        carry = int(s._routed_contact_infiltration)
        sources = [q, start, end, inv, flags, *fields, f["rain_sum"], f["maximum"], *params, 0, carry]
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
            if flags.size:
                self.grid(muscl.mark_compressive_stencils, n, [stage_in, a, flags, s.nx, s.ny,
                                                               s.dry_depth, s.gravity])
            slopes = [self.array(v) for v in s._slopes]
            free = int(s.free_boundary_reconstruction == "one_sided")
            types = [f["types_x"], f["types_y"]]
            if midpoint:
                trace, face_inv = self.array(q), self.array(inv)
                args = [stage_in, trace, inv, face_inv, *slopes, a, wp.zeros_like(s._predictor_fallback),
                        ctrl, s._dx, s._dy, s.gravity, s.dry_depth, s.cfl]
                if compact and s.limiter == "adaptive" and free and not s._mixed_predictor:
                    self.grid(hancock.adaptive_predict, n, [*args, flags, f["bed"], s.nx, s.ny, *types, s._metrics])
                else:
                    self.grid(hancock.slopes_predict, n, [*args, s._mixed_predictor, flags, f["bed"],
                                                          s.nx, s.ny, s._limiter_code, *types, free, s._metrics])
            else:
                trace, face_inv = stage_in, inv
                self.grid(muscl.slopes, n, [stage_in, inv, flags, f["bed"], a, *slopes,
                                            s.nx, s.ny, s.dry_depth, s._limiter_code, *types, free, s._mixed_predictor, s._metrics])
            fluxes.append([self.array(v) for v in s._flux[stage]])
            pressure = [self.array(f["pressure_" + name]) for name in ("x", "y")] if stage else [
                f["pressure_x"], f["pressure_y"]]
            face_tiles = [empty, empty]
            if s._dynamic:
                # Each Runge-Kutta stage owns its compact list until reverse.
                face_tiles = [wp.empty_like(v) for v in s._face_tiles]
                self.dynamic_work.extend(face_tiles)
                self.add(muscl.reset_tiles, 1, face_tiles)
            for axis, name, width in ((0, "x", s._dx), (1, "y", s._dy)):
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
                if s._dynamic:
                    self.add(muscl.schedule_faces, face_tiles[axis].size - 1,
                             [trace, a, types[axis], raw, pressure[axis], face_tiles[axis], s.nx, s.ny, axis])
                self.grid(muscl.faces, raw.size, [trace, face_inv, f["bed"], a, slopes[axis],
                          types[axis], f["stages_" + name], sample, ctrl, raw, pressure[axis],
                          s.nx, s.ny, axis, width, s.gravity, s.dry_depth, s.cfl, s._stage_momentum_mode,
                          s._flux_mode, int(compact or s._omit_dry), s._mixed_flux, face_tiles[axis], s._metrics], axis + 1)
            if self.tiles is not None:
                self.reset_on_seek.extend([start, inv, flags, trace, face_inv, *slopes, *fluxes[stage],
                                           *pressure, f["flux_x"], f["flux_y"]])
            theta = self.array(f["theta"]) if stage else f["theta"]
            self.grid(muscl.donor_budget, n, [stage_in, theta, *fluxes[stage], ctrl, s.nx,
                                             s._dx, s._dy, a, donors, empty, s._metrics])
            for axis, raw in enumerate(fluxes[stage]):
                self.grid(muscl.limit_faces, raw.size, [raw, theta, a, s.nx, s.ny, axis], axis + 1, [raw])
            next_inv, next_flags = self.array(inv), wp.zeros_like(flags)
            self.grid(muscl.euler, n, [stage_in, trace, stage_out, next_inv, next_flags, stage, a, *slopes,
                                      *fluxes[stage], *pressure, ctrl, s.nx, s._dx, s._dy, s.gravity, s.dry_depth, scale, s._metrics])
            stage_in, inv, flags = stage_out, next_inv, next_flags
        if compact:
            self.grid(muscl.end_sources, n, [q, end, *fields, f["rain_sum"], f["maximum"], *params, carry], save=[q, soil])
        else:
            self.grid(muscl.split_sources, n, [*sources, 1 if rk else 2], save=[q, soil])
        for axis, name, width in ((0, "x", s._dy), (1, "y", s._dx)):
            flux = f["flux_" + name]
            self.grid(muscl.accept_faces, flux.size, [fluxes[0][axis], fluxes[-1][axis], flux,
                      f["volume_" + name], a, f["inflow"], f["outflow"], ctrl, s.nx, s.ny,
                      axis, width, int(compact), s._metrics], axis + 1)


    def culverts(self):
        from .full_swe_culverts import exchange

        solver = self.solver
        links = solver._culverts
        self.openings = self.control(links.parameters)
        # FV1Culverts stores each surveyed link as a row. Direction
        # constraints are discrete, so column seven is not a control.
        columns = ("diameter", "invert_a", "invert_b", "length", "manning",
                   "entrance", "exit_loss", None, "capacity")
        for column, name in enumerate(columns):
            if name is not None:
                field = _culvert_column(self.openings, column)
                field.grad = _culvert_column(self.openings.grad, column)
                self.controls["structure_" + name] = field

        # Only signed discharge from this step enters the observations.
        # Maximum depth and cumulative volume summaries are private scratch.
        previous = wp.zeros_like(links.previous)
        self.link_scratch = [previous]
        ledger = self.array(links.records)
        q = self.f["q"]
        self.add(exchange, links.count, [q, self.f["bed"], self.f["maximum"], links.cells,
                    self.openings, previous, ledger, self.ctrl, links.areas,
                    solver.dry_depth, solver.gravity], [q])
        volume = wp.zeros(links.count, dtype=wp.float64, device=self.device, requires_grad=True)
        self.scratch.append(volume)
        self.f["structure_volume"] = volume
        discharge = self.f["structure_discharge"] = self.array(volume)
        self.add(_culvert_receipt, links.count, [ledger, self.ctrl, volume, discharge])

    def structures(self):
        from copy import copy

        solver = self.solver
        links = copy(solver._structures)
        self.openings = links.openings = self.control(links.openings)
        for name in _LINK_FIELDS:
            field = _opening_field(self.openings, name)
            field.grad = _opening_field(self.openings.grad, name)
            self.controls["structure_" + name] = field
        for key in ("request", "head_room", "actual", "scale"):
            setattr(links, key, self.array(getattr(links, key)))
        # Maximum depth and link summaries never feed the hydraulic update.
        # Keep their writes private without adding these ledgers to snapshots.
        links.old = wp.zeros_like(links.old)
        links.records = wp.zeros_like(links.records)
        links.sill = self.sill = self.control(links.sill)
        self.incident = links.incident
        self.link_scratch = [links.old, links.records, links.sill.grad]
        self.f["structure_volume"] = links.actual
        view = SimpleNamespace(q=self.f["q"], ctrl=self.ctrl, dx=solver.dx, dy=solver.dy,
                               gravity=solver.gravity, dry_depth=solver.dry_depth,
                               _fields=self.f, _launch=self._link_launch)
        links.enqueue(solver=view)
        discharge = self.array(links.actual)
        self.f["structure_discharge"] = discharge
        self.add(_link_discharge, discharge.size, [links.actual, self.ctrl, discharge])

    def map_openings(self, reverse):
        if self.sill is None:
            return
        geometry = [self.controls["structure_"+key].grad for key in _GEOMETRY]
        sill_inputs = [self.incident, geometry[2], geometry[3], self.sill.grad, int(reverse)]
        if reverse:
            wp.launch(_sill_chain, dim=self.sill.size, inputs=sill_inputs, device=self.device)
        wp.launch(_opening_chain, dim=self.openings.size,
                  inputs=[self.openings, *geometry, int(reverse)], device=self.device)
        if not reverse:
            wp.launch(_sill_chain, dim=self.sill.size, inputs=sill_inputs, device=self.device)

    def _link_launch(self, kernel, count, inputs):
        from .hancock_structures import update_endpoints

        save = [self.f["q"]] if kernel is update_endpoints else []
        self.add(kernel, count, inputs, save)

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
            if self.tiles is not None and op.kernel is _clock:
                self.schedule_tiles()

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
    evaporation_sum is the cumulative accepted loss in metres when
    surface evaporation is enabled on FV1.
    structure_volume is the signed transfer in the last accepted step,
    indexed in Hancock or FV1 structure input order. structure_discharge is
    the same transfer divided by the exact accepted step duration.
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


def _observation_arrays(row, arr, width):
    ids = np.atleast_1d(row.nodes)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= arr.size or not np.isfinite(row.time)
            or not isinstance(row.component, int) or not 0 <= row.component < width):
        raise ValueError("Invalid hydraulic observation")
    if arr.size * width > np.iinfo(np.int32).max:
        raise ValueError("Observation index exceeds int32")
    scale = np.broadcast_to(row.scale, ids.shape).astype(float)
    offset = np.broadcast_to(row.offset, ids.shape).astype(float)
    if not np.isfinite(scale).all() or not np.isfinite(offset).all():
        raise ValueError("Nonfinite observation scale or offset")
    return ids, scale, offset


class _Samples:
    def __init__(self, fields, observations, *, extra_fields=()):
        self.rows = {}
        offsets = []
        size = 0
        for row in observations:
            key = "structure_volume" if row.field == "structure_discharge" else row.field
            if key not in (*_STATE, "flux_x", "flux_y", "structure_volume", "evaporation_sum", *extra_fields) or key not in fields:
                raise ValueError(f"Unsupported hydraulic observation {row.field}")
            arr = fields[key]
            width = 3 if arr.dtype == wp.vec3d else 1
            ids, scale, offset = _observation_arrays(row, arr, width)
            offsets.append(offset)
            nodes = wp.array(ids * width + row.component, dtype=wp.int32, device=arr.device)
            factors = wp.array(scale, dtype=wp.float64, device=arr.device)
            self.rows.setdefault(float(row.time), []).append((row.field, nodes, factors, size))
            size += len(ids)
        if not size:
            raise ValueError("At least one observation is required")
        self.offset = np.concatenate(offsets)
        self.data = wp.zeros(size, dtype=wp.float64, device=arr.device)

    def evaluate(self, fields, t, *, grad=False, reverse=False):
        for key, ids, factors, start in self.rows[t]:
            if key == "structure_discharge" and key not in fields:
                # The public solver stores signed discharge in the first
                # column of its native per-link diagnostic ledger.
                records = fields["structure_records"]
                data = wp.array(ptr=records.ptr, shape=(records.shape[0],), strides=(records.strides[0],),
                                dtype=wp.float64, device=records.device)
            else:
                field = fields[key].grad if grad else fields[key]
                data = field.view(dtype=wp.float64).flatten()
            wp.launch(_sample, dim=ids.size, device=data.device,
                      inputs=[data, ids, factors, self.data, start, int(reverse)])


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


def _frontier(length, budget):
    """Entry times along the first descent of the reverse schedule."""
    result = {}
    start = 0
    for slot in range(1, budget):
        if length <= start + 1:
            break
        start += _split(length - start, budget - slot + 1)
        result[start] = slot
    return result


class HydraulicLinearization:
    """Advance a dedicated full-SWE solver and retain a bounded replay state.

    The caller owns the solver and must not edit its inputs until finished.
    Step counts, CFL clipping and rejected trials are discrete decisions.
    JVP/VJP condition on the accepted grid and the executed active branches.
    """

    def __init__(self, solver, observations, *, checkpoint_budget=8, check_output=None, use_cuda_graph=None,
                 device_loop=False, stage_series_qx=None, stage_series_qy=None):
        if getattr(solver, "_pressure", None) is not None:
            raise ValueError("Derivatives of semi-implicit gravity are not supported")
        if getattr(solver, "_pumps", None) is not None or getattr(solver, "_distribution", None) is not None:
            raise ValueError("Hydraulic derivatives do not include pump or metered intake controls")
        if (type(solver) not in (FullSWESolver, HancockSolver, MUSCLEulerSolver, FV2Solver)
                or solver._flux_mode >= 4 or solver._transport_recording):
            raise ValueError("Hydraulic derivatives require uniform full SWE without research fluxes")
        if use_cuda_graph is True and not solver.device.is_cuda:
            raise ValueError("CUDA graph replay requires a CUDA device")
        if type(checkpoint_budget) is not int or checkpoint_budget < 1:
            raise ValueError("checkpoint_budget must be a positive integer")
        if not wp.config.enable_backward:
            raise RuntimeError("Warp reverse kernels are disabled")
        fields = dict(solver._fields)
        if getattr(solver, "_structures", None) is not None:
            links = solver._structures
            fields["structure_volume"] = links.actual
        if solver._culverts is not None:
            fields["structure_volume"] = wp.empty(solver._culverts.count, dtype=wp.float64, device=solver.device)
            fields["structure_discharge"] = wp.empty_like(fields["structure_volume"])
        self.samples = _Samples(fields, observations)
        fv1_series = None
        if stage_series_qx is not None or stage_series_qy is not None:
            from .model import _advance_fv1_stages, series_values

            if type(solver) is not FullSWESolver:
                raise ValueError("Use the solver stage-series API for higher-order models")
            fv1_series = []
            for axis, raw in (("x", stage_series_qx), ("y", stage_series_qy)):
                if raw is None:
                    fv1_series.append(None)
                    continue
                times, levels = series_values(series=raw, name="FV1 stage")
                if times[-1] < max(self.samples.rows):
                    raise ValueError("FV1 stage series must cover all observations")
                if not np.any(fields["types_" + axis].numpy() == 3):
                    raise ValueError("FV1 stage forcing requires prescribed-stage faces on its axis")
                fv1_series.append((times, levels))
        self.times = {}
        schedule = []
        # Cumulative volumes are passive sums. Their initial values are
        # needed to replay predictions. No subsequent primal volume enters
        # a hydraulic operation or its derivative, even for a volume gauge.
        evolving = {k: solver._fields[k] for k in ("q", "soil")}
        if type(solver) is HancockSolver and solver._tiles is not None:
            evolving["tile_previous"] = solver._tiles.previous
        initial = {k: wp.clone(v) for k, v in evolving.items()}
        for key in ("volume_x", "volume_y"):
            initial[key] = wp.clone(solver._fields[key])
        if solver.surface_evaporation:
            # A passive additive ledger, like cumulative face volumes.
            initial["evaporation_sum"] = wp.clone(solver._fields["evaporation_sum"])
        slots = [initial]
        slot_times = [0]
        # A CFL-limited solve may take more steps. Use a conservative lower
        # bound to place the first snapshots and tag each with its real index.
        span = max(self.samples.rows) - solver.time
        estimate = int(np.floor(span / solver.maximum_dt))
        frontier = _frontier(estimate, checkpoint_budget) if estimate > checkpoint_budget else None
        previous_steps = solver.steps

        def record(before, dt, end):
            if not end > before or not np.isfinite(end) or dt <= 0.:
                raise ArithmeticError("Invalid accepted full-SWE step")
            schedule.append((before, dt))
            if (len(slots) < checkpoint_budget and end < last
                    and (frontier is None or len(schedule) in frontier)):
                slots.append({k: wp.clone(v) for k, v in evolving.items()})
                slot_times.append(len(schedule))

        last = max(self.samples.rows)
        for t in sorted(self.samples.rows):
            if t <= solver.time:
                raise ValueError("Each observation must follow the initial time")
            if fv1_series is not None:
                _advance_fv1_stages(solver, t, fv1_series, on_step=record)
            elif device_loop:
                # SHANZ specifies a single interval target. Step-wise time
                # caps can round differently, changing limiter decisions.
                solver.run_device_loop(duration=t-solver.time, use_cuda_graph=False, on_accepted_step=record)
            else:
                while solver.time < t:
                    before = solver.time
                    dt = solver.step(remaining_time=t-before)
                    record(before, dt, solver.time)
            if not np.isclose(solver.time, t, rtol=1.e-13, atol=1.e-12):
                raise ArithmeticError("The forward solver missed a requested time")
            if check_output is not None:
                check_output(t)
            self.times[t] = len(schedule)
            if solver._culverts is not None:
                wp.launch(_culvert_receipt, dim=solver._culverts.count, device=solver.device,
                          inputs=[solver._culverts.records, solver.ctrl, fields["structure_volume"],
                                  fields["structure_discharge"]])
            self.samples.evaluate(fields, t)
        self.predictions = self.samples.data.numpy().copy() + self.samples.offset
        self.schedule = np.array(schedule)
        if len(schedule) != solver.steps - previous_steps:
            raise ArithmeticError("Incomplete accepted time grid")
        self.step = _Step(solver, self.schedule, use_cuda_graph=use_cuda_graph, fv1_series=fv1_series)
        self.slots = slots
        self.slot_times = slot_times
        self.fully_saved = len(slots) == len(schedule)
        self.budget = min(checkpoint_budget, len(schedule))
        while len(slots) < self.budget:
            slots.append({k: wp.empty_like(v) for k, v in evolving.items()})
            slot_times.append(-1)
        self.diagnostics = dict(method=solver.numerical_configuration()["solver_method"],
                                forward_execution=solver.execution_mode,
                                partials="native Warp", steps=len(schedule), step_replays=0,
                                checkpoint_budget=checkpoint_budget, schedule_bytes=self.step.schedule.capacity,
                                checkpoint_bytes=sum(a.capacity for d in slots for a in d.values()),
                                cuda_graphs=self.step.capture, tiled_replay=self.step.tiles is not None,
                                workspace_bytes=self.step.storage, time_derivative="accepted schedule")
        self._bind()

    def _bind(self):
        self.outputs = {self.times[t]: t for t in self.samples.rows}
        self.length = max(self.outputs)
        self.frontier = {} if self.fully_saved else _frontier(self.length, self.budget)

    def _cache(self, index):
        # The initial forward length was uncertain. A replay or JVP knows
        # the exact grid and can fill the optimal right-hand branch for free
        # in hydraulic work. Views share both the slots and their time tags.
        slot = self.frontier.get(index)
        if slot is not None and self.slot_times[slot] != index:
            _copy(self.slots[slot], self.step.snapshot)
            self.slot_times[slot] = index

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
        self.step.restore(self.slots[0])
        for i in range(self.length):
            self.step.advance(i)
            self._cache(i+1)
            if i+1 in self.outputs:
                self.samples.evaluate(self.step.f, self.outputs[i+1])
        return self.samples.data.numpy().copy() + self.samples.offset

    def _reset(self):
        if self.step.openings is not None:
            self.step.openings.grad.zero_()
            if self.step.sill is not None:
                self.step.sill.grad.zero_()
        for name, field in self.step.controls.items():
            if not name.startswith("structure_"):
                field.grad.zero_()
        for field in self.step.state.values():
            field.grad.zero_()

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
        if step.openings is not None:
            step.map_openings(False)
        for op in step.launches:
            if op.kernel not in _PASSIVE:
                op.derivative("tangent")
        step.restore(self.slots[0])
        for i in range(self.length):
            step.advance(i, "tangent")
            self._cache(i+1)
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
                step.restore(self.slots[slot])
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
            cached = self.slot_times[slot + 1]
            if cached != cut:
                base = slot + 1 if start < cached < cut else slot
                step.restore(self.slots[base])
                for i in range(self.slot_times[base], cut):
                    step.advance(i)
                self.replays += cut - self.slot_times[base]
                self.reused += self.slot_times[base] - start
                _copy(self.slots[slot + 1], step.snapshot)
                self.slot_times[slot + 1] = cut
            else:
                self.reused += cut - start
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
        self.reused = 0
        if self.fully_saved:
            for t in range(self.length-1, -1, -1):
                self._reverse(t, t+1, t)
        else:
            self._reverse(0, self.length, 0)
        if self.step.openings is not None:
            self.step.map_openings(True)
        self.diagnostics.update(checkpoints=len(self.slots), adjoint_steps=self.length,
                                checkpoint_recomputations=self.replays-self.length,
                                checkpoint_replays_saved=self.reused,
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

