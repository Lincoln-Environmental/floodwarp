# SPDX-License-Identifier: AGPL-3.0-only
"""Native fixed-step products for FloodWarp solute and sediment transport."""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np
import warp as wp

from ._transport_core.sediment.adjoint import SedimentStep
from ._transport_core.sediment.native import advance_floodwarp_sediment_step, floodwarp_sediment_interval
from ._transport_core.sediment.solver import SedimentTransportSolver
from ._transport_core.transport.adjoint import NativeProducts, TransportStep
from ._transport_core.transport.native_floodwarp import (
    _resident_transport, _stage_reversal, _validate_native_geometry, advance_floodwarp_step, floodwarp_receipt_interval,
)
from ._transport_core.transport.device_geometry import device_geometry
from ._transport_core.transport.native_device import _native_field
from ._surface_transport_products import DispersiveStep, TENSOR, TransportSubcycles
from .full_swe_solver import FullSWESolver
from .fv2_solver import FV2Solver, HancockSolver
from .hydraulic_adjoint import Observation, _PASSIVE, _Samples, _Step, _split

__all__ = ["Observation", "TransportStep", "SedimentStep", "FV1TransportStep", "FV1TransportTrajectory",
           "SurfaceTransportStep", "SurfaceTransportTrajectory"]


def _capture(h, *, slot=None):
    state = h.capture_device_state(slot=slot)
    if type(h) is HancockSolver and h._tiles is not None:
        if "tile_previous" not in state:
            state["tile_previous"] = wp.empty_like(h._tiles.previous)
        wp.copy(state["tile_previous"], h._tiles.previous)
    return state


def _restore(h, state):
    h.restore_device_state(state=state)
    if "tile_previous" in state:
        wp.copy(h._tiles.previous, state["tile_previous"])


def _supported(h):
    if getattr(h, "_pressure", None) is not None:
        raise ValueError("Derivatives of semi-implicit gravity are not supported")
    if type(h) not in (FullSWESolver, HancockSolver, FV2Solver) or h._flux_mode >= 4:
        raise NotImplementedError("Requires native FV1, Hancock or FV2 without research fluxes")
    h._validate_transport_receipts()


@wp.kernel
def _levels(index: int, fraction: wp.float64, knots: wp.array(dtype=wp.float64),
            stage: wp.array(dtype=wp.float64)):
    stage[wp.tid()] = (wp.float64(1.0) - fraction) * knots[index] + fraction * knots[index+1]


@wp.kernel
def _inflow(
    concentration: wp.array(dtype=wp.float64),
    start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    start[i] = concentration[i]
    end[i] = concentration[i]


@wp.func
def _shear(q: wp.vec3d, dq: wp.vec3d, n: wp.float64, dn: wp.float64,
           rho_g: wp.float64, dry_depth: wp.float64):
    value = wp.float64(0.0)
    if q[0] > dry_depth:
        q2 = q[1] * q[1] + q[2] * q[2]
        dq2 = wp.float64(2.0) * (q[1] * dq[1] + q[2] * dq[2])
        value = rho_g * n / (q[0] * q[0] * wp.cbrt(q[0])) * (
            wp.float64(2.0) * q2 * dn + n * (dq2 - wp.float64(7.0 / 3.0) * q2 * dq[0] / q[0])
        )
    return value


@wp.kernel
def _cell_receipt(
    q0: wp.array(dtype=wp.vec3d), q1: wp.array(dtype=wp.vec3d),
    manning: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), c0: wp.array(dtype=wp.float64),
    injection: wp.array(dtype=wp.float64), concentration: wp.array(dtype=wp.float64),
    extraction_depth: wp.array(dtype=wp.float64),
    areas: wp.array(dtype=wp.float64), dt: wp.float64, transmission: wp.array(dtype=wp.float64), rho_g: wp.float64,
    dry: wp.float64, knot: int, fraction: wp.float64, rate: wp.float64,
    dq0: wp.array(dtype=wp.vec3d), dq1: wp.array(dtype=wp.vec3d),
    dsoil0: wp.array(dtype=wp.float64), dsoil1: wp.array(dtype=wp.float64),
    dn: wp.array(dtype=wp.float64), dr: wp.array(dtype=wp.float64),
    dmult: wp.array(dtype=wp.float64), drates: wp.array(dtype=wp.float64),
    dc: wp.array(dtype=wp.float64), dc_inj: wp.array(dtype=wp.float64),
    dloading: wp.array(dtype=wp.float64), dtransmission: wp.array(dtype=wp.float64),
    mass: wp.array(dtype=wp.float64), water0: wp.array(dtype=wp.float64),
    water1: wp.array(dtype=wp.float64), source0: wp.array(dtype=wp.float64),
    source1: wp.array(dtype=wp.float64), sink0: wp.array(dtype=wp.float64),
    sink1: wp.array(dtype=wp.float64), shear: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    zero = wp.float64(0.0)
    area = areas[i]
    dw0 = zero
    dw1 = zero
    dm = zero
    ds = zero
    de = zero
    dtau = zero
    if active[i] != 0:
        dw0 = area * dq0[i][0]
        dw1 = area * dq1[i][0]
        dm = dw0 * c0[i] + area * q0[i][0] * dc[i]
        # The source kernel evaluates the interval midpoint hyetograph.
        drain = dr[i] + rate * dmult[i]
        if knot >= 0:
            drain += multiplier[i] * (
                (wp.float64(1.0) - fraction) * drates[knot] + fraction * drates[knot + 1]
            )
        ds = area * drain * concentration[i] + injection[i] * dc_inj[i] / dt + dloading[i]
        de = area / dt * (transmission[i] * (dsoil1[i] - dsoil0[i])
                          + extraction_depth[i] * dtransmission[i])
        dtau = wp.float64(0.5) * (
            _shear(q0[i], dq0[i], manning[i], dn[i], rho_g, dry)
            + _shear(q1[i], dq1[i], manning[i], dn[i], rho_g, dry)
        )
    mass[i] = dm
    water0[i] = dw0
    water1[i] = dw1
    source0[i] = ds
    source1[i] = ds
    sink0[i] = de
    sink1[i] = de
    shear[i] = dtau


@wp.kernel
def _face_receipt(
    dt: wp.float64, dx: wp.array(dtype=wp.float64), dy: wp.array(dtype=wp.float64),
    start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = wp.float64(0.0)
    if i < dx.shape[0]:
        value = dx[i] / dt
    elif i < dx.shape[0] + dy.shape[0]:
        value = dy[i - dx.shape[0]] / dt
    start[i] = value
    end[i] = value


@wp.kernel
def _add(a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = wp.tid()
    a[i] = a[i] + b[i]


class SurfaceTransportStep(NativeProducts):
    """Linearise one native full-SWE water receipt and its one transport consumer.

    Accepted clocks and receipt branches are fixed. Use a dedicated pair of
    solvers with matching initial water. Construction restores native water
    and leaves the tracer unaccepted. The hydraulic inputs must stay fixed.
    Initial concentration is the default transport state coordinate.
    Select mass_input=True to supply entering cell mass, including dry stock.
    One-way conservative coupling and no external structures.
    For sediment the shear uses endpoint Manning values, and transmission is
    a scalar or field with one differential per cell.
    """

    def __init__(self, hydraulics, tracer, *, remaining_time, injection_concentration=0.0,
                 mass_loading_rate=0.0, infiltration_transmission=None, water_density=1000.0,
                 mass_input=False, dispersion=0.0, inflow_concentrations=None,
                 _subcycling=None, _stage_series=None, _retries=0,
                 _hydraulic_step=None, _index=0, _geometry=None):
        h = hydraulics
        _supported(h)
        _validate_native_geometry(h, tracer, geometry=_geometry)
        _resident_transport([tracer], True, h.device)
        self.sediment = isinstance(tracer, SedimentTransportSolver)
        if not self.sediment and infiltration_transmission is not None:
            raise ValueError("Filtration applies only to sediment")
        transmission = 1.0
        if self.sediment:
            transmission = 0.0 if infiltration_transmission is None else infiltration_transmission
        self.device = h.device
        self.n = h.q.size
        self.index = _index
        # A trajectory consumes each local product before preparing the next
        # receipt. Standalone steps retain independent copies of their states.
        saved = _capture(h, slot="transport_adjoint" if _hydraulic_step is not None else None)
        try:
            cap = min(remaining_time, h.maximum_dt)
            for attempt in range(_retries + 1):
                receipt = h.step_with_device_receipt(remaining_time=cap, fixed_dt=cap, checkpoint=saved)
                if type(h) is FV2Solver:
                    reversal = _stage_reversal(receipt, tracer.water_balance_atol, tracer.water_balance_rtol)
                    if reversal != (attempt < _retries):
                        raise ArithmeticError("FV2 stage reversal differs from the accepted transport schedule")
                if attempt < _retries:
                    cap = .5 * receipt.duration
                    _restore(h, saved)
            self.duration = receipt.duration
            options = dict(injection_concentration=injection_concentration,
                           mass_loading_rate=mass_loading_rate, dispersion=dispersion,
                           inflow_concentrations=inflow_concentrations,
                           water_balance_atol=tracer.water_balance_atol,
                           water_balance_rtol=tracer.water_balance_rtol)
            tau = None
            if self.sediment:
                packet = floodwarp_sediment_interval(
                    tracer.grid, receipt, infiltration_transmission=transmission, **options,
                )
                tau = tracer.backend.endpoint_manning_shear(
                    saved["arrays"]["q"], h.q, h._fields["manning"],
                    water_density=water_density, gravity=h.gravity, dry_depth=h.dry_depth,
                )
            else:
                packet = floodwarp_receipt_interval(tracer.grid, receipt, **options)
            dispersive = isinstance(dispersion, wp.array) or bool(np.any(dispersion))
            if _subcycling is not None:
                step_type = SedimentStep if self.sediment else TransportStep
                self.transport = TransportSubcycles(tracer, packet, tau, step_type, dispersive, *_subcycling)
            elif self.sediment:
                self.transport = SedimentStep.from_interval(tracer, packet, bed_shear_stress=tau)
            else:
                self.transport = TransportStep.from_interval(tracer, packet)
            if dispersive and _subcycling is None:
                prepared = tracer._resident_prepared
                self.transport = DispersiveStep(
                    self.transport, prepared, prepared.problem_at(prepared.start_time, role="start"),
                    prepared.problem_at(prepared.end_time, role="end"),
                )
            self.step = _hydraulic_step
            if self.step is None:
                self.step = _Step(h, np.asarray([[receipt.start_time, self.duration]]))
            self.start = {key: saved["arrays"][key] for key in self.step.state}
            self.previous = saved.get("tile_previous")
            knot = int(np.searchsorted(h._times, receipt.start_time, side="right")) - 1
            fraction = 0.0
            rate = 0.0
            if 0 <= knot < len(h._times) - 1:
                fraction = ((receipt.start_time - h._times[knot]) + 0.5 * self.duration) / (
                    h._times[knot + 1] - h._times[knot]
                )
                rate = (1.0 - fraction) * h._rates[knot] + fraction * h._rates[knot + 1]
            else:
                knot = -1
            self.fixed = [
                self.start["q"], receipt.q_end, h._fields["manning"], h._fields["multiplier"],
                h._fields["active"], wp.clone(tracer.backend.accepted), packet.injection_volume,
                packet.injection_concentration, receipt.extraction_depth, device_geometry(tracer.grid, h.device).native_surface_area,
                wp.float64(self.duration),
                _native_field(transmission, device_geometry(tracer.grid, h.device), "infiltration_transmission"),
                wp.float64(water_density * h.gravity),
                wp.float64(h.dry_depth), knot, wp.float64(fraction), wp.float64(rate),
            ]
        finally:
            _restore(h, saved)
        self.values = self.transport.values
        self.inputs = {}
        for key, field in {**self.step.controls, **self.start}.items():
            if key not in ("volume_x", "volume_y"):
                self.inputs[key] = wp.zeros_like(field, requires_grad=True)
        self.series = {}
        for axis, (times, levels) in (_stage_series or {}).items():
            index = int(np.searchsorted(times, receipt.start_time, side="right")) - 1
            fraction = (receipt.start_time - times[index]) / (times[index + 1] - times[index])
            self.inputs.pop("stages_" + axis)
            self.inputs["levels_" + axis] = wp.zeros(len(levels), dtype=wp.float64, device=h.device,
                                                     requires_grad=True)
            self.series[axis] = [index, wp.float64(fraction)]
        for key in ("concentration", "injection_concentration", "mass_loading_rate"):
            self.inputs[key] = wp.zeros_like(tracer.backend.mass, requires_grad=True)
        self.filtration = wp.zeros_like(tracer.backend.mass, requires_grad=True)
        dc = self.inputs["concentration"]
        self.direct = ()
        if mass_input:
            self.direct = ("mass",)
            self.inputs.pop("concentration")
        if self.sediment:
            self.inputs["infiltration_transmission"] = self.filtration
            self.direct += ("bed_mass", "settling_volume_rate", "critical_shear_stress", "erosion_coefficient")
        if dispersive:
            self.direct += TENSOR
        for key in self.direct:
            self.inputs[key] = wp.zeros_like(self.transport.inputs[key], requires_grad=True)

        self.end = {key: wp.zeros_like(value, requires_grad=True) for key, value in self.start.items()}
        self.outputs = {}
        self._ops = []
        x, y = self.inputs, self.end
        self._register(
            _cell_receipt, self.n, self.fixed,
            [x["q"], y["q"], x["soil"], y["soil"], x["manning"], x["rain"], x["multiplier"],
             x["rain_rates"], dc, x["injection_concentration"],
             x["mass_loading_rate"], self.filtration],
            ["mass", "water", "candidate_water", "start_source", "end_source",
             "start_extraction", "end_extraction", "bed_shear"],
        )
        if inflow_concentrations:
            x["inflow"] = wp.zeros_like(self.transport.inputs["end_inflow"], requires_grad=True)
            self._register(_inflow, x["inflow"].size, [], [x["inflow"]], ["start_inflow", "end_inflow"])
        self._register(_face_receipt, self.transport.inputs["end_water_flow"].size,
                       [wp.float64(self.duration)], [y["volume_x"], y["volume_y"]],
                       ["start_water_flow", "end_water_flow"])

    def _register(self, kernel, n, fixed, inputs, names):
        outputs = [wp.zeros(n, dtype=wp.float64, device=self.device, requires_grad=True) for _ in names]
        for name, value in zip(names, outputs):
            if name in self.transport.inputs and name not in self.direct:
                self.outputs[name] = value
        self._ops.append((kernel, n, fixed, inputs, outputs))

    def _reset(self):
        self.step.restore(self.start)
        if self.previous is not None:
            wp.copy(self.step.tiles.previous, self.previous)
        for value in (*self.step.controls.values(), *self.step.state.values()):
            value.grad.zero_()

    def jvp(self, directions):
        """Map entering native field directions to transported endpoint fields."""
        self._reset()
        self._assign(self.inputs, directions)
        for key, value in {**self.step.controls, **self.step.state}.items():
            if key in self.inputs:
                wp.copy(value.grad, self.inputs[key])
        for axis, where in self.series.items():
            stage = self.step.controls["stages_" + axis]
            wp.launch(_levels, dim=stage.size, device=self.device,
                      inputs=[*where, self.inputs["levels_" + axis]], outputs=[stage.grad])
        for op in self.step.launches:
            if op.kernel not in _PASSIVE:
                op.derivative("tangent")
        self.step.advance(self.index, "tangent")
        for key, value in self.step.state.items():
            wp.copy(self.end[key], value.grad)
        for kernel, n, fixed, inputs, outputs in self._ops:
            wp.launch(kernel, dim=n, device=self.device, inputs=fixed + inputs, outputs=outputs)
        directions = dict(self.outputs)
        for key in self.direct:
            directions[key] = self.inputs[key]
        return self.transport.jvp(directions)

    def vjp(self, weights):
        """Return device gradients through receipt, hydraulics and direct controls."""
        return self._pullback(weights, {})

    def _pullback(self, weights, hydraulic_weights):
        tracer = self.transport.vjp(weights)
        self._reset()
        for value in (*self.inputs.values(), *self.end.values(), self.filtration):
            value.grad.zero_()
        for key, field in self.outputs.items():
            wp.copy(field.grad, tracer[key])
        for kernel, n, fixed, inputs, outputs in reversed(self._ops):
            wp.launch(kernel, dim=n, device=self.device, inputs=fixed + inputs, outputs=outputs,
                      adjoint=True, adj_inputs=[None] * len(fixed) + [v.grad for v in inputs],
                      adj_outputs=[v.grad for v in outputs])
        self.step.advance(self.index, "reverse")
        for key, value in self.step.state.items():
            wp.copy(value.grad, self.end[key].grad)
            if key in hydraulic_weights:
                wp.launch(_add, dim=value.size, device=self.device, inputs=[value.grad, hydraulic_weights[key]])
        for key in ("flux_x", "flux_y"):
            if key in hydraulic_weights:
                wp.copy(self.step.f[key].grad, hydraulic_weights[key])
        self.step.backward()
        for axis, where in self.series.items():
            stage = self.step.controls["stages_" + axis]
            levels = self.inputs["levels_" + axis]
            wp.launch(_levels, dim=stage.size, device=self.device, inputs=[*where, levels],
                      outputs=[stage], adjoint=True, adj_inputs=[None, None, levels.grad], adj_outputs=[stage.grad])
        for key, value in {**self.step.controls, **self.step.state}.items():
            if key in self.inputs:
                wp.launch(_add, dim=value.size, inputs=[self.inputs[key].grad, value.grad], device=self.device)
        for key in self.direct:
            wp.copy(self.inputs[key].grad, tracer[key])
        return {k: field.grad for k, field in self.inputs.items()}


class SurfaceTransportTrajectory(NativeProducts):
    """Fixed-schedule full-SWE products with paired water and tracer checkpoints.

    By default products use dictionaries of terminal tracer fields. Supply
    Observation rows for a vector of mixed hydraulic and tracer outputs.
    Each unique observation time ends a real forward interval. Tracer keys
    are mass, concentration and (for sediment) bed_mass, indexed by cell.
    The same physical face can have an instantaneous flux and an integrated
    volume observation. Hydraulic indices and scales follow Observation.

    The initial transport variable is cell mass, which also propagates retained
    inventory through dry events. Subcycling uses accepted tracer clocks
    and the same checkpoint budget for transient tracer-only states.
    Use a dedicated pair of solvers throughout the lifetime of this object. Their entry states are restored after each call.
    If provided, check_output(time) runs with both solvers at each accepted
    output time before restoration. Replay and products do not invoke it.
    """

    def __init__(self, hydraulics, tracer, *, end_time, checkpoint_budget=4,
                 injection_concentration=0.0, mass_loading_rate=0.0,
                 infiltration_transmission=None, water_density=1000.0, check_output=None,
                 observations=None, dispersion=0.0, inflow_concentrations=None, stage_series=None):
        if type(checkpoint_budget) is not int or checkpoint_budget < 1:
            raise ValueError("checkpoint_budget must be a positive integer")
        if not np.isfinite(end_time) or end_time <= hydraulics.time:
            raise ValueError("End time must be finite and later than the entry time")
        _supported(hydraulics)
        self.geometry = hydraulics.transport_geometry()
        _validate_native_geometry(hydraulics, tracer, geometry=self.geometry)
        _resident_transport([tracer], True, hydraulics.device)
        if tracer.backend.dtype != np.dtype(np.float64) or not wp.config.enable_backward:
            raise NotImplementedError("Trajectory requires FP64 transport and Warp reverse kernels")
        self.h = hydraulics
        self.tracer = tracer
        self.device = hydraulics.device
        self.n = hydraulics.q.size
        geometry = device_geometry(tracer.grid, self.device)
        self.side_face_indices = geometry.side_face_indices
        self.face_count = geometry.n_faces
        self.inventory = ["mass"]
        self.options = dict(injection_concentration=injection_concentration, mass_loading_rate=mass_loading_rate,
                            dispersion=dispersion, inflow_concentrations=inflow_concentrations)
        self.series = {}
        for axis, series in (stage_series or {}).items():
            if type(hydraulics) is not FullSWESolver or axis not in ("x", "y"):
                raise ValueError("Use x or y series for FV1. Set Hancock and FV2 stage series on the solver.")
            times, levels = [np.array(v, dtype=float, copy=True) for v in series]
            if (times.ndim != 1 or times.size < 2 or times.shape != levels.shape or times[0] > hydraulics.time
                    or times[-1] < end_time or not np.isfinite([times, levels]).all() or np.any(np.diff(times) <= 0)):
                raise ValueError("FV1 stage series must increase and cover the simulation")
            self.series[axis] = times, levels
        self.forward = advance_floodwarp_step
        if isinstance(tracer, SedimentTransportSolver):
            self.inventory.append("bed_mass")
            self.options.update(water_density=water_density, infiltration_transmission=(
                0.0 if infiltration_transmission is None else infiltration_transmission
            ))
            self.forward = advance_floodwarp_sediment_step
        elif infiltration_transmission is not None:
            raise ValueError("Filtration applies only to sediment")
        self.samples = None
        self.times = {}
        self.outputs = {}
        self.volume_keys = set()
        times = [end_time]
        if observations is not None:
            self._bind(observations)
            times = sorted(self.samples.rows)
            if times[0] <= hydraulics.time or times[-1] != end_time:
                raise ValueError("Use future observations ending at end_time")
        self.budget = checkpoint_budget
        self.slots = []
        self._save(0, 0)
        self.diagnostics = dict(prefix_replays=0, transport_prefix_replays=0, linearised_steps=0,
                                transport_checkpoints=0, transport_checkpoint_device_bytes=0)
        self.subcycles = {}
        self.retries = {}
        schedule = []
        starts = []
        try:
            for time in times:
                while self.h.time < time:
                    if 0 < len(schedule) < self.budget:
                        self._save(len(schedule), len(schedule))
                    starts.append(self.h.time)
                    remaining = time - self.h.time
                    for nodes, _ in self.series.values():
                        next_knot = nodes[np.searchsorted(nodes, self.h.time, side="right")]
                        remaining = min(remaining, next_knot - self.h.time)
                    duration, clocks, retries = self._advance(remaining)
                    if retries:
                        self.retries[len(schedule)] = retries
                    if len(clocks) > 2:
                        self.subcycles[len(schedule)] = clocks
                    schedule.append((remaining, duration))
                if not np.isclose(self.h.time, time, atol=1.e-12, rtol=1.e-13):
                    raise ArithmeticError("Receipt missed a requested output time")
                self.times[time] = len(schedule)-1
                if check_output is not None:
                    check_output(self.h.time)
                if self.samples is not None:
                    self.outputs[len(schedule)-1] = time
                    self.samples.evaluate(self._live_fields(), time)
            self.schedule = np.asarray(schedule, dtype=np.float64)
            if self.samples is None:
                self.values = self._terminal()
            else:
                self.predictions = self.samples.data.numpy().copy() + self.samples.offset
        finally:
            self._restore(0)
        # Bind one native hydraulic launch sequence to the complete accepted
        # clock. It owns reusable scratch, adjoints and optional CUDA graphs.
        self.hydraulic_step = _Step(self.h, np.column_stack((starts, self.schedule[:, 1])))
        self.diagnostics.update(steps=len(schedule), checkpoints=len(self.slots),
                                hydraulic_workspace_bytes=self.hydraulic_step.storage,
                                hydraulic_schedule_bytes=self.hydraulic_step.schedule.capacity,
                                method=self.h.numerical_configuration()["solver_method"],
                                reversal_retries=sum(self.retries.values()),
                                transport_steps=len(schedule) + sum(len(t)-2 for t in self.subcycles.values()),
                                schedule_bytes=self.schedule.nbytes + sum(t.nbytes for t in self.subcycles.values()),
                                checkpoint_device_bytes=self._checkpoint_bytes())

    def _live_fields(self):
        b = self.tracer.backend
        fields = {key: self.h._fields[key] for key in ("q", "soil", "volume_x", "volume_y", "flux_x", "flux_y")}
        fields.update(mass=b.mass, concentration=b.accepted)
        if "bed_mass" in self.inventory:
            fields["bed_mass"] = b.bed_mass
        return fields

    def _bind(self, observations):
        self.samples = _Samples(self._live_fields(), observations, extra_fields=(*self.inventory, "concentration"))
        self.volume_keys = {key for rows in self.samples.rows.values() for key, *_ in rows
                            if key in ("volume_x", "volume_y")}

    def sample(self, observations):
        """Create a serial view of observations on existing accepted output times."""
        view = copy(self)
        view._bind(observations)
        if not view.samples.rows.keys() <= self.times.keys():
            raise ValueError("Sampling must use registered output times")
        view.outputs = {self.times[t]: t for t in view.samples.rows}
        view.predictions = None
        return view

    def objective_gradient(self, targets, weights):
        """Weighted least squares in the terminal-field or sampled observation convention."""
        if self.samples is None:
            return super().objective_gradient(targets, weights)
        if self.predictions is None:
            self.predictions = self.replay()
        error = self.predictions - np.asarray(targets, float)
        scale = np.asarray(weights, float)
        weighted = scale * error
        return 0.5 * float(weighted @ weighted), self.vjp(weighted * scale)

    def _terminal(self):
        b = self.tracer.backend
        fields = dict(mass=wp.clone(b.mass), concentration=wp.clone(b.accepted))
        if "bed_mass" in self.inventory:
            fields["bed_mass"] = wp.clone(b.bed_mass)
        return fields

    def _save(self, slot, index):
        # Release a displaced midpoint before allocating its replacement.
        # Entry state zero is retained throughout the life of the trajectory.
        if slot == len(self.slots):
            self.slots.append(None)
        else:
            self.slots[slot] = None
        self.slots[slot] = (index, _capture(self.h), self.tracer.checkpoint())

    def _restore(self, slot):
        _, water, tracer = self.slots[slot]
        _restore(self.h, water)
        self.tracer.restore(tracer)

    def _checkpoint_bytes(self):
        resident = {}
        for _, water, tracer in self.slots:
            for fields in (water, water["arrays"], tracer["backend"]):
                for value in fields.values():
                    if isinstance(value, wp.array):
                        resident[value.ptr] = value.capacity
        return sum(resident.values())

    def _forcing(self):
        for axis, (times, levels) in self.series.items():
            # FV1 accepts one spatially uniform start-of-step stage on each axis.
            self.h._fields["stages_" + axis].fill_(float(np.interp(self.h.time, times, levels)))

    def _advance(self, remaining):
        self._forcing()
        start = self.h.time
        count = self.tracer.accepted_steps
        kwargs = dict(self.options)
        if "bed_mass" in self.inventory:
            kwargs["manning_n"] = self.h._fields["manning"]
        result = self.forward(self.h, self.tracer, remaining_time=remaining,
                              device_resident=True, **kwargs)
        clocks = result.transport.step_times
        if len(clocks) < 2 or self.tracer.accepted_steps != count + len(clocks) - 1:
            raise ArithmeticError("Invalid accepted tracer schedule")
        if not np.isfinite(self.h.time) or self.h.time <= start:
            raise ArithmeticError("Native water receipt did not advance the clock")
        return result.receipt.duration, clocks, result.reversal_retries

    def _recompute(self, first, last):
        for index in range(first, last):
            remaining, dt = self.schedule[index]
            duration, clocks, retries = self._advance(remaining)
            recorded = self.subcycles.get(index)
            if duration != dt or retries != self.retries.get(index, 0) or (recorded is None and len(clocks) != 2) or (
                    recorded is not None and not np.array_equal(recorded, clocks)):
                raise ArithmeticError(f"Replay changed timestep {index}")
            self.diagnostics["prefix_replays"] += 1
            self.diagnostics["transport_prefix_replays"] += len(clocks) - 1

    def _linearize(self, index):
        remaining, dt = self.schedule[index]
        subcycling = None
        if index in self.subcycles:
            subcycling = (self.subcycles[index], self.budget, self.diagnostics)
        self._forcing()
        step = SurfaceTransportStep(self.h, self.tracer, remaining_time=remaining, _subcycling=subcycling,
                                    _stage_series=self.series, _retries=self.retries.get(index, 0),
                                    _hydraulic_step=self.hydraulic_step, _index=index, _geometry=self.geometry,
                                    mass_input=True, **self.options)
        if step.duration != dt:
            raise ArithmeticError(f"Linearisation changed timestep {index}")
        self.diagnostics["linearised_steps"] += 1
        return step

    def _begin(self):
        self.diagnostics.update(prefix_replays=0, transport_prefix_replays=0, linearised_steps=0,
                                transport_checkpoints=0, transport_checkpoint_device_bytes=0)
        self._restore(0)

    def replay(self):
        """Re-run native transactions from the checkpoint and verify the clock."""
        self._begin()
        try:
            if self.samples is None:
                self._recompute(0, len(self.schedule))
                return self._terminal()
            start = 0
            for index, time in sorted(self.outputs.items()):
                self._recompute(start, index + 1)
                self.samples.evaluate(self._live_fields(), time)
                start = index + 1
            return self.samples.data.numpy().copy() + self.samples.offset
        finally:
            self._restore(0)

    def jvp(self, directions):
        """Propagate state directions chronologically with fixed-rate controls."""
        self._begin()
        current = dict(directions)
        volumes = {key: wp.zeros_like(self.h._fields[key]) for key in self.volume_keys}
        try:
            for index in range(len(self.schedule)):
                step = self._linearize(index)
                tangent = step.jvp(current)
                # Receipts consume a single face increment. Carry integrated
                # volumes separately so an earlier increment never re-enters mass.
                for key, value in volumes.items():
                    wp.launch(_add, dim=value.size, inputs=[value, step.end[key]], device=self.device)
                if index in self.outputs:
                    fields = dict(tangent, **step.end)
                    fields.update(volumes)
                    for key in ("flux_x", "flux_y"):
                        fields[key] = step.step.f[key].grad
                    self.samples.evaluate(fields, self.outputs[index])
                if index == len(self.schedule) - 1:
                    if self.samples is not None:
                        return self.samples.data.numpy().copy()
                    return {key: tangent[key] for key in self.values}
                current.update(q=step.end["q"], soil=step.end["soil"])
                for key in self.inventory:
                    current[key] = tangent[key]
                self._recompute(index, index + 1)
        finally:
            self._restore(0)

    def _reverse_steps(self):
        length = len(self.schedule)
        if len(self.slots) == length:
            for i in reversed(range(length)):
                self._restore(i)
                yield i
            return
        stack = [(0, length, 0)]
        while stack:
            start, stop, slot = stack.pop()
            if slot + 1 == self.budget or stop == start + 1:
                for index in reversed(range(start, stop)):
                    self._restore(slot)
                    self._recompute(start, index)
                    yield index
            else:
                middle = start + _split(stop - start, self.budget - slot)
                if self.slots[slot + 1] is None or self.slots[slot + 1][0] != middle:
                    self._restore(slot)
                    self._recompute(start, middle)
                    self._save(slot + 1, middle)
                stack.append((start, middle, slot))
                stack.append((middle, stop, slot + 1))

    def vjp(self, weights):
        """Reverse the observation rows and sum all time-shared controls."""
        if self.samples is None:
            if set(weights).difference(self.values):
                raise KeyError("Supply weights for terminal fields only")
            current = weights
        else:
            seed = np.ascontiguousarray(weights, dtype=float)
            if seed.shape != self.samples.offset.shape or not np.isfinite(seed).all():
                raise ValueError("Invalid paired observation forcing")
            self.samples.data.assign(seed)
            current = {}
        self._begin()
        water = {}
        result = {}
        try:
            for index in self._reverse_steps():
                step = self._linearize(index)
                if index in self.outputs:
                    time = self.outputs[index]
                    live = self._live_fields()
                    for key, *_ in self.samples.rows[time]:
                        target = current if key in self.inventory or key == "concentration" else water
                        if key not in target:
                            target[key] = wp.zeros_like(live[key])
                    self.samples.evaluate({**water, **current}, time, reverse=True)
                gradient = step._pullback(current, water)
                # A later cumulative volume depends on every earlier increment.
                water = {key: water[key] for key in self.volume_keys if key in water}
                water.update(q=gradient["q"], soil=gradient["soil"])
                current = {k: gradient[k] for k in self.inventory}
                for key, value in gradient.items():
                    if key in current or key in water:
                        continue
                    if key not in result:
                        result[key] = wp.clone(value)
                    else:
                        wp.launch(_add, dim=value.size, inputs=[result[key], value], device=self.device)
            return {**result, **current, "q": water["q"], "soil": water["soil"]}
        finally:
            self._restore(0)


# Backwards-compatible names for existing FV1 clients.
FV1TransportStep = SurfaceTransportStep
FV1TransportTrajectory = SurfaceTransportTrajectory
