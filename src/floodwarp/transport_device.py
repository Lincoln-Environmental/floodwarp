# SPDX-License-Identifier: AGPL-3.0-only
"""Owned device water receipts and explicit host export for native transport."""

from dataclasses import dataclass

import warp as wp
from floodwarp.grid_metrics import face_span

from floodwarp.transport_receipts import (
    AcceptedHydraulicStage, AcceptedHydraulicStep, AcceptedSourceStage,
    TRANSPORT_RECEIPT_API, TRANSPORT_SOURCE_REVISION,
)

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _depth(state: wp.array(dtype=wp.vec3d), depth: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    depth[cell] = state[cell][0]


@wp.kernel
def _volume(flux: wp.array(dtype=wp.vec3d), weight: wp.float64, width: wp.float64,
        nx: int, axis: int, metrics: wp.array(dtype=wp.vec3d),
        result: wp.array(dtype=wp.float64), net: wp.array(dtype=wp.float64),
        absolute: wp.array(dtype=wp.float64)):
    face = wp.tid()
    value = weight * face_span(metrics, face, nx, axis, width) * flux[face][0]
    result[face] = value
    net[face] = net[face] + value
    absolute[face] = absolute[face] + wp.abs(value)


@wp.kernel
def _sources(amounts: wp.array(dtype=wp.vec2d), offset: int,
        injection: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
        total_injection: wp.array(dtype=wp.float64), total_extraction: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    amount = amounts[offset + cell]
    injection[cell] = amount[0]
    extraction[cell] = amount[1]
    total_injection[cell] = total_injection[cell] + amount[0]
    total_extraction[cell] = total_extraction[cell] + amount[1]


@wp.kernel
def _reversal(net: wp.array(dtype=wp.float64), gross: wp.array(dtype=wp.float64),
        absolute: wp.float64, relative: wp.float64, status: wp.array(dtype=wp.int32)):
    face = wp.tid()
    value = wp.abs(net[face])
    if gross[face] > value + absolute + relative * wp.max(value, gross[face]):
        wp.atomic_or(status, 0, 1)


def _depth_array(state):
    result = wp.empty(state.size, dtype=wp.float64, device=state.device)
    wp.launch(_depth, dim=state.size, inputs=[state, result], device=state.device)
    return result


@dataclass(frozen=True, slots=True)
class DeviceHydraulicStage:
    index: int
    evaluation_time: float
    quadrature_weight: float
    water_depth_start: wp.array
    water_depth_end: wp.array
    qx_volume: wp.array
    qy_volume: wp.array


@dataclass(frozen=True, slots=True)
class DeviceSourceStage:
    phase: str
    duration: float
    injection_depth: wp.array
    extraction_depth: wp.array


@dataclass(frozen=True, slots=True)
class DeviceAcceptedHydraulicStep:
    """Flat, owned Warp arrays; native advancement never overwrites a receipt.

    The frozen record binds its storage. Treat its arrays as read-only. Explicit
    ``to_host`` is the only native receipt operation that downloads full fields.
    The shape is the native south-to-north (ny, nx) cell shape.
    """

    method: str
    start_time: float
    end_time: float
    step_index: int
    shape: tuple
    q_start: wp.array
    q_end: wp.array
    water_depth_start: wp.array
    water_depth_end: wp.array
    qx_volume: wp.array
    qy_volume: wp.array
    absolute_face_volumes: tuple
    injection_depth: wp.array
    extraction_depth: wp.array
    stages: tuple
    sources: tuple
    native_rejected_trials: int = 0
    api_version: int = TRANSPORT_RECEIPT_API
    source_revision: str = TRANSPORT_SOURCE_REVISION
    is_device_receipt: bool = True
    device_resident: bool = True

    @property
    def duration(self):
        return self.end_time - self.start_time

    @property
    def device(self):
        return self.water_depth_start.device

    def has_stage_reversal(self, *, absolute_rate_tolerance=0.0, relative_tolerance=0.0):
        import math

        if (not math.isfinite(absolute_rate_tolerance) or absolute_rate_tolerance < 0.0
                or not math.isfinite(relative_tolerance) or relative_tolerance < 0.0):
            raise ValueError("Reversal tolerances must be finite and nonnegative")
        status = wp.zeros(1, dtype=wp.int32, device=self.device)
        for net, gross in zip((self.qx_volume, self.qy_volume), self.absolute_face_volumes, strict=True):
            wp.launch(_reversal, dim=net.size,
                inputs=[net, gross, absolute_rate_tolerance * self.duration, relative_tolerance, status],
                device=self.device)
        return bool(status.numpy()[0])

    def to_host(self):
        ny, nx = self.shape
        stages = tuple(AcceptedHydraulicStage(
            item.index, item.evaluation_time, item.quadrature_weight,
            item.water_depth_start.numpy().reshape(ny, nx),
            item.water_depth_end.numpy().reshape(ny, nx),
            item.qx_volume.numpy().reshape(ny, nx + 1),
            item.qy_volume.numpy().reshape(ny + 1, nx),
        ) for item in self.stages)
        sources = tuple(AcceptedSourceStage(
            item.phase, item.duration, item.injection_depth.numpy().reshape(ny, nx),
            item.extraction_depth.numpy().reshape(ny, nx),
        ) for item in self.sources)
        return AcceptedHydraulicStep(
            self.method, self.start_time, self.end_time, self.step_index,
            self.water_depth_start.numpy().reshape(ny, nx),
            self.water_depth_end.numpy().reshape(ny, nx), stages, sources,
            self.native_rejected_trials,
        )


def accepted_device_step(solver, *, start_time, duration, entry_q):
    """Copy accepted native arrays and reduce stage volumes entirely on device."""
    device = solver.device
    shape = (solver.ny, solver.nx)
    count = solver.ny * solver.nx
    method = solver.numerical_configuration()["solver_method"]
    q_start, q_end = wp.clone(entry_q), wp.clone(solver.q)
    before, after = _depth_array(q_start), _depth_array(q_end)
    sizes = (solver.ny * (solver.nx + 1), (solver.ny + 1) * solver.nx)
    net = tuple(wp.zeros(size, dtype=wp.float64, device=device) for size in sizes)
    gross = tuple(wp.zeros(size, dtype=wp.float64, device=device) for size in sizes)
    if method == "fv1":
        states = (solver._transport_after_sources, solver.q)
        fluxes = ((solver._fields["flux_x"], solver._fields["flux_y"]),)
        weights, fractions = (1.0,), (0.0,)
        source_amounts = solver._transport_source_amounts
        source_phases = ("before_fluxes",)
    else:
        source_amounts = solver._amounts
        source_phases = ("before_fluxes", "after_fluxes")
        fluxes = solver._flux
        if method == "fv1_hancock":
            states = (solver._start, solver._end)
            weights, fractions = (1.0,), (0.5,)
        else:
            states = (solver._start, solver._stage, solver._end)
            weights, fractions = (0.5, 0.5), (0.0, 1.0)
    depths = tuple(_depth_array(state) for state in states)
    stages = []
    for index, stage in enumerate(fluxes):
        volumes = []
        for axis, width in enumerate((solver._dy, solver._dx)):
            values = wp.empty(sizes[axis], dtype=wp.float64, device=device)
            wp.launch(_volume, dim=sizes[axis], inputs=[stage[axis], weights[index] * duration, width, solver.nx, axis, solver._metrics,
                values, net[axis], gross[axis]], device=device)
            volumes.append(values)
        stages.append(DeviceHydraulicStage(index, start_time + fractions[index] * duration,
            weights[index], depths[index], depths[index + 1], volumes[0], volumes[1]))
    injection = wp.zeros(count, dtype=wp.float64, device=device)
    extraction = wp.zeros_like(injection)
    sources = []
    for index, phase in enumerate(source_phases):
        source_in = wp.empty_like(injection)
        source_out = wp.empty_like(extraction)
        wp.launch(_sources, dim=count,
            inputs=[source_amounts, index * count, source_in, source_out, injection, extraction], device=device)
        sources.append(DeviceSourceStage(phase, duration / len(source_phases), source_in, source_out))
    return DeviceAcceptedHydraulicStep(
        method, start_time, solver.time, solver.steps, shape, q_start, q_end, before, after,
        net[0], net[1], gross, injection, extraction, tuple(stages), tuple(sources),
        solver._transport_rejected_trials,
    )
