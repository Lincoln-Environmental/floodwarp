# SPDX-License-Identifier: AGPL-3.0-only
"""Native fixed-step products for FloodWarp solute and sediment transport."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ._transport_core.sediment.adjoint import SedimentStep
from ._transport_core.sediment.native import floodwarp_sediment_interval
from ._transport_core.sediment.solver import SedimentTransportSolver
from ._transport_core.transport.adjoint import NativeProducts, TransportStep
from ._transport_core.transport.native_floodwarp import (
    _resident_transport, _validate_native_geometry, floodwarp_receipt_interval,
)
from .full_swe_solver import FullSWESolver
from .hydraulic_adjoint import _Step

__all__ = ["TransportStep", "SedimentStep", "FV1TransportStep"]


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
    area: wp.float64, dt: wp.float64, transmission: wp.float64, rho_g: wp.float64,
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
        de = area / dt * (transmission * (dsoil1[i] - dsoil0[i])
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


class FV1TransportStep(NativeProducts):
    """Linearise one native FV1 water receipt and its one transport consumer.

    Accepted clocks and receipt branches are fixed. Use a dedicated pair of
    solvers with matching initial water. Construction restores native water
    and leaves the tracer unaccepted. The hydraulic inputs must stay fixed.
    Initial concentration (not mass) is the transport state coordinate.
    One-way conservative coupling, zero dispersion, and no external structures.
    For sediment the shear uses endpoint Manning values, and transmission is
    a scalar in the primal with one differential per cell.
    """

    def __init__(self, hydraulics, tracer, *, remaining_time, injection_concentration=0.0,
                 mass_loading_rate=0.0, infiltration_transmission=None, water_density=1000.0):
        h = hydraulics
        if type(h) is not FullSWESolver or h._flux_mode >= 4:
            raise NotImplementedError("Requires the native FV1 solver without research fluxes")
        _validate_native_geometry(h, tracer)
        _resident_transport([tracer], True, h.device)
        self.sediment = isinstance(tracer, SedimentTransportSolver)
        if not self.sediment and infiltration_transmission is not None:
            raise ValueError("Filtration applies only to sediment")
        transmission = 1.0
        if self.sediment:
            transmission = 0.0 if infiltration_transmission is None else float(infiltration_transmission)
        self.device = h.device
        self.n = h.q.size
        saved = h.capture_device_state()
        try:
            receipt = h.step_with_device_receipt(remaining_time=remaining_time, checkpoint=saved)
            self.duration = receipt.duration
            options = dict(injection_concentration=injection_concentration,
                           mass_loading_rate=mass_loading_rate)
            if self.sediment:
                packet = floodwarp_sediment_interval(
                    tracer.grid, receipt, infiltration_transmission=transmission, **options,
                )
                tau = tracer.backend.endpoint_manning_shear(
                    saved["arrays"]["q"], h.q, h._fields["manning"],
                    water_density=water_density, gravity=h.gravity, dry_depth=h.dry_depth,
                )
                self.transport = SedimentStep.from_interval(tracer, packet, bed_shear_stress=tau)
            else:
                packet = floodwarp_receipt_interval(tracer.grid, receipt, **options)
                self.transport = TransportStep.from_interval(tracer, packet)
            self.step = _Step(h, np.asarray([[receipt.start_time, self.duration]]))
            self.start = {key: saved["arrays"][key] for key in self.step.state}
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
                self.start["q"], wp.clone(h.q), h._fields["manning"], h._fields["multiplier"],
                h._fields["active"], wp.clone(tracer.backend.accepted), packet.injection_volume,
                packet.injection_concentration, receipt.extraction_depth, wp.float64(h.dx * h.dy),
                wp.float64(self.duration), wp.float64(transmission), wp.float64(water_density * h.gravity),
                wp.float64(h.dry_depth), knot, wp.float64(fraction), wp.float64(rate),
            ]
        finally:
            h.restore_device_state(state=saved)
        self.values = self.transport.values
        self.inputs = {}
        for key, field in {**self.step.controls, **self.start}.items():
            if key not in ("volume_x", "volume_y"):
                self.inputs[key] = wp.zeros_like(field, requires_grad=True)
        for key in ("concentration", "injection_concentration", "mass_loading_rate"):
            self.inputs[key] = wp.zeros_like(tracer.backend.mass, requires_grad=True)
        self.filtration = wp.zeros_like(tracer.backend.mass, requires_grad=True)
        self.direct = ()
        if self.sediment:
            self.inputs["infiltration_transmission"] = self.filtration
            self.direct = ("bed_mass", "settling_volume_rate", "critical_shear_stress", "erosion_coefficient")
            for key in self.direct:
                self.inputs[key] = wp.zeros_like(self.transport.inputs[key], requires_grad=True)

        self.end = {key: wp.zeros_like(value, requires_grad=True) for key, value in self.start.items()}
        self.outputs = {}
        self._ops = []
        x, y = self.inputs, self.end
        self._register(
            _cell_receipt, self.n, self.fixed,
            [x["q"], y["q"], x["soil"], y["soil"], x["manning"], x["rain"], x["multiplier"],
             x["rain_rates"], x["concentration"], x["injection_concentration"],
             x["mass_loading_rate"], self.filtration],
            ["mass", "water", "candidate_water", "start_source", "end_source",
             "start_extraction", "end_extraction", "bed_shear"],
        )
        self._register(_face_receipt, self.transport.inputs["end_water_flow"].size,
                       [wp.float64(self.duration)], [y["volume_x"], y["volume_y"]],
                       ["start_water_flow", "end_water_flow"])

    def _register(self, kernel, n, fixed, inputs, names):
        outputs = [wp.zeros(n, dtype=wp.float64, device=self.device, requires_grad=True) for _ in names]
        for name, value in zip(names, outputs):
            if name in self.transport.inputs:
                self.outputs[name] = value
        self._ops.append((kernel, n, fixed, inputs, outputs))

    def _reset(self):
        self.step.restore(self.start)
        for value in (*self.step.controls.values(), *self.step.state.values()):
            value.grad.zero_()

    def jvp(self, directions):
        """Map entering native field directions to transported endpoint fields."""
        self._reset()
        self._assign(self.inputs, directions)
        for key, value in {**self.step.controls, **self.step.state}.items():
            if key in self.inputs:
                wp.copy(value.grad, self.inputs[key])
        for op in self.step.launches:
            op.derivative("tangent")
        self.step.advance(0, "tangent")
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
        self.step.advance(0, "reverse")
        for key, value in self.step.state.items():
            wp.copy(value.grad, self.end[key].grad)
        self.step.backward()
        for key, value in {**self.step.controls, **self.step.state}.items():
            if key in self.inputs:
                wp.launch(_add, dim=value.size, inputs=[self.inputs[key].grad, value.grad], device=self.device)
        for key in self.direct:
            wp.copy(self.inputs[key].grad, tracer[key])
        return {k: field.grad for k, field in self.inputs.items()}
