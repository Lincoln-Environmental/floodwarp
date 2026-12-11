"""Resident hydraulic segments shared by Warp pathlines and random walks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp


@wp.kernel
def gather_particle_hydraulics(
    cell_faces: wp.array2d(dtype=wp.int32),
    face_flow: wp.array(dtype=wp.float64),
    water_start: wp.array(dtype=wp.float64),
    water_end: wp.array(dtype=wp.float64),
    injected: wp.array(dtype=wp.float64),
    extracted: wp.array(dtype=wp.float64),
    duration: wp.float64,
    rates: wp.array2d(dtype=wp.float64),
    water_rate: wp.array(dtype=wp.float64),
    injection: wp.array(dtype=wp.int32),
    extraction: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    for side in range(6):
        face = cell_faces[cell, side]
        rate = wp.float64(0.0)
        if face >= 0:
            rate = face_flow[face]
        rates[cell, side] = rate
    water_rate[cell] = (water_end[cell] - water_start[cell]) / duration
    injection[cell] = int(injected[cell] > wp.float64(0.0))
    extraction[cell] = int(extracted[cell] > wp.float64(0.0))


@wp.kernel
def affine_water(
    first: wp.array(dtype=wp.float64),
    second: wp.array(dtype=wp.float64),
    fraction: wp.float64,
    result: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    result[cell] = (wp.float64(1.0) - fraction) * first[cell] + fraction * second[cell]


@wp.kernel
def compare_fields(
    first: wp.array(dtype=wp.float64),
    second: wp.array(dtype=wp.float64),
    mismatch: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    if first[cell] != second[cell]:
        wp.atomic_or(mismatch, 0, 1)


def is_device_array(value):
    return isinstance(value, wp.array)


def copy_field(value):
    """Copy accepted state on its existing device without exporting it."""
    return wp.clone(value) if is_device_array(value) else value.copy()


def checkpoint_field(value, storage, slot, name):
    """Reuse private device rollback storage while keeping public copies independent."""
    if slot is None or not is_device_array(value):
        return copy_field(value)
    fields = storage.setdefault(slot, {})
    target = fields.get(name)
    if target is None or target.shape != value.shape or target.device != value.device:
        target = wp.empty_like(value)
        fields[name] = target
    wp.copy(target, value)
    return target


def validate_device_grid(source, target, cache):
    """Validate fixed host geometry once when replaying another consumer's receipts."""
    if source is target or cache.get(id(source)) is source:
        return
    if type(source) is not type(target) or source.shape != target.shape:
        raise ValueError("Resident hydraulic and particle grid shapes differ.")
    names = ("x_faces", "y_faces", "z_faces", "active")
    if hasattr(target, "surface_elevation"):
        names += ("surface_elevation", "side_height", "elevation_datum")
    for name in names:
        if not np.array_equal(getattr(source, name), getattr(target, name)):
            raise ValueError("Resident hydraulic and particle physical geometry differ.")
    cache[id(source)] = source


def same_field(first, second, *, scratch=None):
    """Test exact water continuity, returning one device scalar only."""
    if first is second:
        return True
    first_device = is_device_array(first)
    second_device = is_device_array(second)
    if not first_device and not second_device:
        return np.array_equal(first, second)
    device = first.device if first_device else second.device
    if not first_device:
        first = wp.array(np.ascontiguousarray(first).reshape(-1), dtype=wp.float64, device=device)
    if not second_device:
        second = wp.array(np.ascontiguousarray(second).reshape(-1), dtype=wp.float64, device=device)
    if first.size != second.size or first.device != second.device:
        return False
    mismatch = scratch if scratch is not None else wp.zeros(1, dtype=wp.int32, device=device)
    mismatch.zero_()
    if first.size:
        wp.launch(compare_fields, dim=first.size,
            inputs=[first.flatten(), second.flatten(), mismatch], device=device)
    return int(mismatch.numpy()[0]) == 0


@dataclass(frozen=True, slots=True)
class DeviceParticleSegment:
    """Immutable references to one owned device flow packet and static geometry."""

    cell_lower: Any
    cell_width: Any
    neighbours: Any
    active: Any
    face_rates: Any
    water_start: Any
    water_end: Any
    water_rate: Any
    start_time: float
    end_time: float
    injection: Any
    extraction: Any
    layer_following: bool = False
    geometry_start_lower: Any = None
    geometry_start_width: Any = None
    reference_water_start: Any = None
    reference_water_end: Any = None

    def reference_water_at(self, time):
        if time == self.start_time:
            return self.water_start
        if time == self.end_time:
            return self.water_end
        result = wp.empty_like(self.water_start)
        fraction = (time - self.start_time) / (self.end_time - self.start_time)
        wp.launch(affine_water, dim=self.water_start.size,
            inputs=[self.water_start, self.water_end, wp.float64(fraction), result],
            device=self.water_start.device)
        return result

    water_at = reference_water_at


class DeviceParticleGeometry:
    """Upload fixed tracing geometry once, then gather flow using Warp kernels."""

    def __init__(self, grid, lower, width, neighbours, device):
        self.grid = grid
        self.device = wp.get_device(device)
        self.lower = wp.array(lower, dtype=wp.float64, device=self.device)
        self.width = wp.array(width, dtype=wp.float64, device=self.device)
        self.neighbours = wp.array(neighbours, dtype=wp.int32, device=self.device)
        self.active = wp.array(grid.active.reshape(-1).astype(np.int32), dtype=wp.int32, device=self.device)
        self.continuity = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.rates = wp.empty((grid.size, 6), dtype=wp.float64, device=self.device)
        self.water_rate = wp.empty(grid.size, dtype=wp.float64, device=self.device)
        self.injection = wp.empty(grid.size, dtype=wp.int32, device=self.device)
        self.extraction = wp.empty_like(self.injection)
        self._prepared = None
        self._interval = None
        self._segment = None

    def segment(self, prepared):
        if prepared is self._prepared and prepared.interval is self._interval:
            return self._segment
        if prepared.device != self.device:
            raise ValueError("Resident particle forcing and tracker devices differ.")
        problem = prepared._start_problem
        wp.launch(gather_particle_hydraulics, dim=self.grid.size,
            inputs=[problem.cell_faces, problem.face_flow, prepared.water_start,
                prepared.water_end, prepared.injection_volume, prepared.extraction_volume,
                wp.float64(prepared.duration), self.rates, self.water_rate,
                self.injection, self.extraction],
            device=self.device)
        result = DeviceParticleSegment(
            self.lower, self.width, self.neighbours, self.active, self.rates,
            prepared.water_start, prepared.water_end, self.water_rate,
            prepared.start_time, prepared.end_time, self.injection, self.extraction,
        )
        self._prepared, self._segment = prepared, result
        self._interval = prepared.interval
        return result
