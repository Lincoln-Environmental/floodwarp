# SPDX-License-Identifier: AGPL-3.0-only
"""Transport products inside one accepted full-SWE water interval."""

from __future__ import annotations

import warp as wp

from ._transport_core.transport.device_flow_kernels import (
    FlowFields, FlowGeometry, conductivity, gradient_value,
)


TENSOR = ("dispersion_xx", "dispersion_yy", "dispersion_xy")


@wp.func
def _projected_tensor(
    geometry: FlowGeometry, fields: FlowFields, i: int, axis: int,
    dw: wp.float64, dxx: wp.float64, dyy: wp.float64, dxy: wp.float64,
):
    normal = dxx
    if axis == 1:
        normal = dyy
    cross = wp.float64(0.5) * (fields.dispersion[i, 0, 1] + fields.dispersion[i, 1, 0])
    return (
        dw * wp.vec2d(fields.dispersion[i, axis, axis], cross)
        + fields.water[i] * wp.vec2d(normal, dxy)
    ) / geometry.cell_volume[i]


@wp.kernel
def _coefficients(
    geometry: FlowGeometry, fields: FlowFields,
    dw: wp.array(dtype=wp.float64), dxx: wp.array(dtype=wp.float64),
    dyy: wp.array(dtype=wp.float64), dxy: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    # The full-SWE surface has orthogonal horizontal faces and no prescribed
    # dispersive boundary. Hold the open/wet face and slope stencil fixed.
    f = wp.tid()
    l, r, axis = geometry.left[f], geometry.right[f], geometry.axis[f]
    if geometry.open_face[f] == 0 or l < 0 or r < 0 or axis == 2:
        return
    tl = conductivity(geometry, fields, l)
    tr = conductivity(geometry, fields, r)
    kl, kr = tl[axis, axis], tr[axis, axis]
    if kl <= wp.float64(0.0) or kr <= wp.float64(0.0):
        return
    dl = wp.dot(geometry.normals[f], geometry.face_centres[f] - geometry.physical_centres[l])
    dr = wp.dot(geometry.normals[f], geometry.physical_centres[r] - geometry.face_centres[f])
    a, b = dl / kl, dr / kr
    inverse = wp.float64(1.0) / (a + b)
    left = _projected_tensor(geometry, fields, l, axis, dw[l], dxx[l], dyy[l], dxy[l])
    right = _projected_tensor(geometry, fields, r, axis, dw[r], dxx[r], dyy[r], dxy[r])
    da, db = -a * left[0] / kl, -b * right[0] / kr
    dg = -geometry.areas[f] * (da + db) * inverse * inverse
    cross = (a * tl[0, 1] + b * tr[0, 1]) * inverse
    dcross = (a * left[1] + b * right[1] + da * (tl[0, 1] - cross) + db * (tr[0, 1] - cross)) * inverse
    correction = wp.vec3d(0.0)
    correction[1 - axis] = -geometry.areas[f] * dcross / (dl + dr)
    for entry in range(geometry.dispersion_indptr[f], geometry.dispersion_indptr[f + 1]):
        index = geometry.dispersion_indices[entry]
        value = wp.float64(0.0)
        if index == l:
            value = dg
        elif index == r:
            value = -dg
        value += gradient_value(geometry, fields, l, index, dr * correction)
        value += gradient_value(geometry, fields, r, index, dl * correction)
        result[entry] = value


class DispersiveStep:
    """Differentiate the same water-dependent full-SWE face coefficients at each stage."""

    def __init__(self, step, prepared, start, end):
        self.step = step
        self.values = step.values
        self.inputs = dict(step.inputs)
        self.stages = []
        for stage, key, water in ((start, "start_coefficients", "water"),
                                  (end, "end_coefficients", "candidate_water")):
            if key in self.inputs:
                fixed = [prepared.kernel_geometry, stage.fields]
                self.stages.append((key, water, fixed, stage.n_faces, self.inputs.pop(key)))
        for key in TENSOR:
            self.inputs[key] = step.inputs["water"]

    def jvp(self, directions):
        local = {k: v for k, v in directions.items() if k not in TENSOR}
        for key, water, fixed, n, field in self.stages:
            local[key] = wp.zeros_like(field)
            args = [directions[k] for k in (water, *TENSOR)]
            wp.launch(_coefficients, dim=n, inputs=fixed + args, outputs=[local[key]], device=field.device)
        return self.step.jvp(local)

    def vjp(self, weights):
        result = self.step.vjp(weights)
        for key in TENSOR:
            result[key] = wp.zeros_like(result["water"])
        for key, water, fixed, n, field in self.stages:
            # The coefficient tangent is linear in these four arguments.
            adjoint = [result[k] for k in (water, *TENSOR)]
            zeros = wp.zeros_like(result[water])
            wp.launch(_coefficients, dim=n, inputs=fixed + [zeros] * 4, outputs=[field],
                      adjoint=True, adj_inputs=[FlowGeometry(), FlowFields(), *adjoint], adj_outputs=[result.pop(key)],
                      device=field.device)
        return result


@wp.kernel
def _combine(
    x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64),
    a: wp.float64, b: wp.float64, z: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    z[i] += a * x[i] + b * y[i]


def _accumulate(z, a, x, b, y):
    wp.launch(_combine, dim=z.size, inputs=[x, y, a, b, z], device=z.device)


class TransportSubcycles:
    """Replay accepted tracer substeps, with fixed physical receipt rates.

    Only cell and bed inventories propagate between tracer steps. Each stage
    independently reads water interpolated from the same hydraulic endpoints.
    No matrix or derivative workspace is retained across substeps.
    """

    def __init__(self, solver, packet, shear, step_type, dispersive, times, budget, diagnostics):
        self.solver = solver
        self.backend = solver.backend
        self.prepared = solver._prepare_interval(packet)
        self.shear = shear
        self.step_type = step_type
        self.dispersive = dispersive
        self.times = times
        self.budget = min(budget, len(times) - 1)
        self.diagnostics = diagnostics
        self.inventory = ["mass"]
        self.values = {}  # The outer trajectory samples from the actual accepted state.
        mass = self.backend.mass
        self.inputs = dict(mass=mass, water=mass, candidate_water=mass)
        for stage in ("start_", "end_"):
            self.inputs[stage + "source"] = mass
            self.inputs[stage + "extraction"] = mass
            self.inputs[stage + "water_flow"] = self.prepared.face_flow
            if packet.inflow_concentrations:
                self.inputs[stage + "inflow"] = self.prepared.face_flow
        if shear is not None:
            self.inventory.append("bed_mass")
            for key in ("bed_mass", "bed_shear", "settling_volume_rate",
                        "critical_shear_stress", "erosion_coefficient"):
                self.inputs[key] = mass
        if dispersive:
            for key in TENSOR:
                self.inputs[key] = mass
        if times[0] != self.prepared.start_time or times[-1] != self.prepared.end_time:
            raise ArithmeticError("Tracer clocks differ from the full-SWE receipt")
        self.fractions = (times - times[0]) / self.prepared.duration

    def _trial(self, i, *, products):
        start = self.prepared.problem_at(self.times[i], role="start")
        end = self.prepared.problem_at(self.times[i + 1], role="end")
        self.backend.prepare_step(start, end)
        event = self.backend._changes_dry_status
        dt = float(self.times[i + 1] - self.times[i])
        options = dict(method="backward_euler" if event else self.solver.method,
                       advection="upwind" if event else self.solver.advection,
                       **self.solver.linear_options)
        if products:
            step = self.step_type(self.backend, dt, **options)
            metrics = step.metrics
        else:
            metrics = self.backend.trial_step(dt, **options)
        self.solver._concentration_scale = max(
            self.solver._concentration_scale, self.prepared.maximum_inflow_concentration,
        )
        reason = self.solver._trial_reason(metrics, end.maximum_water)
        if reason:
            raise ArithmeticError(f"Accepted tracer substep {i} failed during replay: {reason}")
        # Native acceptance includes cumulative, compensated mass accounting.
        for key, item in self.solver._ledger.items():
            item.add(float(metrics[key]))
        if not products:
            self.backend.accept()
            self.diagnostics["transport_prefix_replays"] += 1
            return None
        if self.dispersive:
            return DispersiveStep(step, self.prepared, start, end)
        return step

    def _save(self, slot):
        state = self.solver.checkpoint()
        size = sum(field.capacity for field in state["backend"].values() if isinstance(field, wp.array))
        self.diagnostics["transport_checkpoints"] = max(self.diagnostics["transport_checkpoints"], slot + 1)
        self.diagnostics["transport_checkpoint_device_bytes"] = max(
            self.diagnostics["transport_checkpoint_device_bytes"], size * (slot + 1),
        )
        return state

    def _restore(self, checkpoints, slot):
        self.solver.restore(checkpoints[slot])
        if slot == 0 and self.shear is not None:
            self.backend.set_shear(self.shear)

    def jvp(self, directions):
        saved = self._save(0)
        try:
            if self.shear is not None:
                self.backend.set_shear(self.shear)
            state = {k: directions[k] for k in self.inventory}
            dw0, dw1 = directions["water"], directions["candidate_water"]
            for i in range(len(self.times) - 1):
                step = self._trial(i, products=True)
                inputs = {k: v for k, v in directions.items() if k in step.inputs}
                for key, fraction in zip(("water", "candidate_water"), self.fractions[i:i+2]):
                    inputs[key] = wp.zeros_like(dw0)
                    _accumulate(inputs[key], 1. - fraction, dw0, fraction, dw1)
                inputs.update(state)
                values = step.jvp(inputs)
                state = {k: values[k] for k in self.inventory}
                self.backend.accept()
            return values
        finally:
            self.solver.restore(saved)

    def _reverse(self, first, stop, slot, checkpoints):
        from .hydraulic_adjoint import _split

        if first + 1 == stop or slot + 1 == self.budget:
            for i in reversed(range(first, stop)):
                self._restore(checkpoints, slot)
                for j in range(first, i):
                    self._trial(j, products=False)
                yield i
            return
        middle = first + _split(stop - first, self.budget - slot)
        self._restore(checkpoints, slot)
        for j in range(first, middle):
            self._trial(j, products=False)
        checkpoints[slot + 1] = self._save(slot + 1)
        yield from self._reverse(middle, stop, slot + 1, checkpoints)
        checkpoints[slot + 1] = None
        yield from self._reverse(first, middle, slot, checkpoints)

    def vjp(self, weights):
        checkpoints = [None] * self.budget
        checkpoints[0] = self._save(0)
        controls = {k: wp.zeros_like(v) for k, v in self.inputs.items() if k not in self.inventory}
        state = weights
        try:
            for i in self._reverse(0, len(self.times)-1, 0, checkpoints):
                step = self._trial(i, products=True)
                gradient = step.vjp(state)
                state = {k: gradient[k] for k in self.inventory}
                start, end = self.fractions[i:i+2]
                dw0, dw1 = gradient["water"], gradient["candidate_water"]
                _accumulate(controls["water"], 1. - start, dw0, 1. - end, dw1)
                _accumulate(controls["candidate_water"], start, dw0, end, dw1)
                for key, value in gradient.items():
                    if key in controls and key not in ("water", "candidate_water"):
                        _accumulate(controls[key], 1., value, 0., value)
            return dict(controls, **state)
        finally:
            self.solver.restore(checkpoints[0])
