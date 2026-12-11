# SPDX-License-Identifier: AGPL-3.0-only
"""Resident coupled transport assembly with fixed topology and device volumes.

Only geometry and link connectivity are prepared on the host. Accepted water,
donor directions, coefficients, matrix values and source inventories stay on
the Warp device. Explicit exchange recording remains an output operation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import warp as wp

from .solver import _CompensatedSum, _make_budget
from .flow import _readonly


@dataclass(frozen=True)
class DeviceExchangeLinks:
    """Fixed cell connectivity with signed accepted FP64 Warp water volumes.

    Positive volumes transfer first to second. Reuse connectivity with
    ``with_volumes``; call ``to_host`` only for an explicit diagnostic export.
    Volume arrays are owned by the caller and must remain unchanged during an
    advance. Link validation uses device reductions at each advance.
    """

    first_domain: str
    first_cells: Any
    second_domain: str
    second_cells: Any
    volumes: Any
    absolute_volumes: Any = None
    label: str | None = None
    device_resident = True

    def __post_init__(self):
        for name in ("first_domain", "second_domain"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError("Exchange domains must be nonempty names.")
        if self.first_domain == self.second_domain:
            raise ValueError("Exchange links must connect different domains.")
        for name in ("first_cells", "second_cells"):
            field = np.asarray(getattr(self, name))
            if (field.ndim != 1 or not np.issubdtype(field.dtype, np.integer)
                    or np.any(field < 0) or np.any(field >= np.iinfo(np.int32).max)):
                raise ValueError("Exchange cells must be nonnegative int32 indices.")
            field = field.astype(np.int32, copy=True)
            field.flags.writeable = False
            object.__setattr__(self, name, field)
        if self.first_cells.shape != self.second_cells.shape:
            raise ValueError("Exchange cell arrays must have matching shapes.")
        self._validate_arrays()
        object.__setattr__(self, "_topology_key", (
            self.first_domain, self.second_domain,
            self.first_cells.tobytes(), self.second_cells.tobytes(),
        ))

    def _validate_arrays(self):
        if (not isinstance(self.volumes, wp.array) or self.volumes.dtype != wp.float64
                or self.volumes.shape != self.first_cells.shape):
            raise ValueError("Exchange volumes must be matching flat FP64 Warp arrays.")
        if self.absolute_volumes is not None and (
                not isinstance(self.absolute_volumes, wp.array)
                or self.absolute_volumes.dtype != wp.float64
                or self.absolute_volumes.shape != self.volumes.shape
                or self.absolute_volumes.device != self.volumes.device):
            raise ValueError("Gross volumes must match signed Warp exchange volumes.")

    def with_volumes(self, volumes, *, absolute_volumes=None):
        result = object.__new__(type(self))
        for name in ("first_domain", "second_domain", "first_cells", "second_cells", "label", "_topology_key"):
            object.__setattr__(result, name, getattr(self, name))
        object.__setattr__(result, "volumes", volumes)
        object.__setattr__(result, "absolute_volumes", absolute_volumes)
        result._validate_arrays()
        return result

    def to_host(self):
        from .coupled import ExchangeLinks

        return ExchangeLinks(self.first_domain, self.first_cells, self.second_domain,
            self.second_cells, self.volumes.numpy(),
            absolute_volumes=None if self.absolute_volumes is None else self.absolute_volumes.numpy(),
            label=self.label)


def _upload(values, device, *, integer=False):
    return wp.array(np.ascontiguousarray(values, dtype=np.int32 if integer else np.float64),
        dtype=wp.int32 if integer else wp.float64, device=device)


def _csr_order(rows, size):
    order = np.argsort(rows, kind="stable")
    pointers = np.r_[0, np.cumsum(np.bincount(rows, minlength=size))].astype(np.int32)
    return pointers, order


def _local_packets(solver, intervals):
    """Rebind independently installed packet classes using cached setup checks."""
    from .device_flow import DeviceFlowInterval

    cache = getattr(solver, "_device_grid_sources", None)
    if cache is None:
        cache = {}
        solver._device_grid_sources = cache
    result = {}
    for name, packet in intervals.items():
        grid = solver.grids[name]
        source = packet.grid
        if packet.device != solver.backend._device:
            raise ValueError("Coupled packets and backend must share a Warp device.")
        if source is not grid:
            key = (name, id(source))
            if key not in cache:
                for attribute in ("shape", "x_faces", "y_faces", "z_faces", "active",
                        "surface_elevation", "side_height", "elevation_datum"):
                    first, second = getattr(grid, attribute, None), getattr(source, attribute, None)
                    if not np.array_equal(first, second):
                        raise ValueError("Resident packet geometry differs from its configured coupled domain.")
                cache[key] = source
        if isinstance(packet, DeviceFlowInterval) and source is grid:
            result[name] = packet
        else:
            values = {item.name: getattr(packet, item.name) for item in fields(DeviceFlowInterval)
                if item.init and item.name not in ("grid", "device")}
            result[name] = DeviceFlowInterval(grid=grid, device=solver.backend._device, **values)
    return result


@wp.kernel
def _copy_link_volumes(source: wp.array(dtype=wp.float64), gross: wp.array(dtype=wp.float64),
        has_gross: int, offset: int, duration: wp.float64, atol: wp.float64, rtol: wp.float64,
        volume: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)):
    item = wp.tid()
    value = source[item]
    if not wp.isfinite(value):
        wp.atomic_or(invalid, 0, 1)
    if has_gross != 0:
        absolute = gross[item]
        if not wp.isfinite(absolute) or absolute < wp.float64(0.0):
            wp.atomic_or(invalid, 0, 1)
        tolerance = atol * duration + rtol * wp.max(absolute, wp.abs(value))
        if wp.abs(absolute - wp.abs(value)) > tolerance:
            wp.atomic_or(invalid, 0, 2)
    volume[offset + item] = value


@wp.kernel
def _check_link_directions(pointers: wp.array(dtype=wp.int32), links: wp.array(dtype=wp.int32),
        signs: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)):
    group = wp.tid()
    direction = int(0)
    for entry in range(pointers[group], pointers[group + 1]):
        value = signs[entry] * volume[links[entry]]
        if value > wp.float64(0.0):
            direction = direction | 1
        elif value < wp.float64(0.0):
            direction = direction | 2
    if direction == 3:
        wp.atomic_or(invalid, 0, 4)


@wp.kernel
def _link_water(pointers: wp.array(dtype=wp.int32), links: wp.array(dtype=wp.int32),
        signs: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64),
        incoming: wp.array(dtype=wp.float64), outgoing: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    totals = wp.vec2d(wp.float64(0.0))
    correction = wp.vec2d(wp.float64(0.0))
    for entry in range(pointers[cell], pointers[cell + 1]):
        value = signs[entry] * volume[links[entry]]
        change = wp.vec2d(wp.max(-value, wp.float64(0.0)), wp.max(value, wp.float64(0.0)))
        adjusted = change - correction
        updated = totals + adjusted
        correction = (updated - totals) - adjusted
        totals = updated
    incoming[cell] = totals[0]
    outgoing[cell] = totals[1]


@wp.kernel
def _augment_local(injection: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
        incoming: wp.array(dtype=wp.float64), outgoing: wp.array(dtype=wp.float64), offset: int,
        augmented_injection: wp.array(dtype=wp.float64), augmented_extraction: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    augmented_injection[cell] = injection[cell] + incoming[offset + cell]
    augmented_extraction[cell] = extraction[cell] + outgoing[offset + cell]


@wp.kernel
def _start_water_check(water: wp.array(dtype=wp.float64), accepted: wp.array(dtype=wp.float64),
        offset: int, invalid: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    if water[cell] != accepted[offset + cell]:
        wp.atomic_or(invalid, 0, 8)


class _LinkWorkspace:
    def __init__(self, solver, links):
        self.device = solver.backend._device
        self.slices = solver.slices
        first, second = [], []
        for link in links:
            for name, cells in ((link.first_domain, link.first_cells), (link.second_domain, link.second_cells)):
                if name not in solver.grids:
                    raise ValueError("Exchange names an unknown domain.")
                grid = solver.grids[name]
                if np.any(cells >= grid.size) or np.any(~grid.active.reshape(-1)[cells]):
                    raise ValueError("Exchange cells must be active and within their grid.")
            first.append(link.first_cells + solver.slices[link.first_domain].start)
            second.append(link.second_cells + solver.slices[link.second_domain].start)
        self.first = np.concatenate(first) if first else np.empty(0, dtype=np.int32)
        self.second = np.concatenate(second) if second else np.empty(0, dtype=np.int32)
        self.count = self.first.size
        indices = np.arange(self.count, dtype=np.int32)
        ptr, order = _csr_order(np.r_[self.first, self.second], solver.size)
        self.incidence = (_upload(ptr, self.device, integer=True),
            _upload(np.r_[indices, indices][order], self.device, integer=True),
            _upload(np.r_[np.ones(self.count), -np.ones(self.count)][order], self.device))
        if self.count:
            pairs = np.column_stack((np.minimum(self.first, self.second), np.maximum(self.first, self.second)))
            groups, inverse = np.unique(pairs, axis=0, return_inverse=True)
            ptr, order = _csr_order(inverse, len(groups))
            self.groups = len(groups)
            self.directions = (_upload(ptr, self.device, integer=True),
                _upload(indices[order], self.device, integer=True),
                _upload(np.where(self.first < self.second, 1.0, -1.0)[order], self.device))
        else:
            self.groups = 0
        self.volume = wp.zeros(self.count, dtype=wp.float64, device=self.device)
        self.incoming = wp.zeros(solver.size, dtype=wp.float64, device=self.device)
        self.outgoing = wp.zeros_like(self.incoming)
        self.invalid = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.augmented = {
            name: (wp.zeros(grid.size, dtype=wp.float64, device=self.device),
                wp.zeros(grid.size, dtype=wp.float64, device=self.device))
            for name, grid in solver.grids.items()
        }
        self.assemblies = {}
        self.prepared = {}

    def prepare(self, solver, intervals, links, duration):
        self.invalid.zero_()
        offset = 0
        for link in links:
            if link.volumes.device != self.device:
                raise ValueError("Exchange arrays and coupled solver must share a device.")
            if link.volumes.size:
                wp.launch(_copy_link_volumes, dim=link.volumes.size,
                    inputs=[link.volumes, link.volumes if link.absolute_volumes is None else link.absolute_volumes,
                        int(link.absolute_volumes is not None), offset, wp.float64(duration),
                        wp.float64(solver.water_balance_atol), wp.float64(solver.water_balance_rtol),
                        self.volume, self.invalid], device=self.device)
            offset += link.volumes.size
        if self.groups:
            wp.launch(_check_link_directions, dim=self.groups,
                inputs=[*self.directions, self.volume, self.invalid], device=self.device)
        wp.launch(_link_water, dim=solver.size,
            inputs=[*self.incidence, self.volume, self.incoming, self.outgoing], device=self.device)
        invalid = int(self.invalid.numpy()[0])
        if invalid & 1:
            raise ValueError("Exchange volumes must be finite and gross volumes nonnegative.")
        if invalid & 6:
            raise ValueError("Unresolved exchange reversal: provide chronological intervals.")
        prepared = {}
        for name, grid in solver.grids.items():
            packet = intervals[name]
            augmented_injection, augmented_extraction = self.augmented[name]
            wp.launch(_augment_local, dim=grid.size,
                inputs=[packet.injection_volume, packet.extraction_volume, self.incoming,
                    self.outgoing, solver.slices[name].start, augmented_injection, augmented_extraction],
                device=self.device)
            augmented = replace(packet, injection_volume=augmented_injection, extraction_volume=augmented_extraction)
            prepared[name] = augmented.prepare(grid, solver.policy,
                solver.water_balance_atol, solver.water_balance_rtol,
                workspace=self.prepared.get(name), cache=False)
            self.prepared[name] = prepared[name]
            wp.launch(_start_water_check, dim=grid.size,
                inputs=[prepared[name].water_start, solver.backend.water,
                    solver.slices[name].start, self.invalid], device=self.device)
        if int(self.invalid.numpy()[0]) & 8:
            raise ValueError("Interval start water differs from accepted physical water.")
        return prepared


@wp.kernel
def _dispersion_values(data: wp.array(dtype=wp.float64), destinations: wp.array(dtype=wp.int32),
        duration: wp.float64, output: wp.array(dtype=wp.float64)):
    entry = wp.tid()
    output[destinations[entry]] = duration * data[entry]


@wp.kernel
def _local_faces(flow: wp.array(dtype=wp.float64), inflow: wp.array(dtype=wp.float64),
        affine: wp.array(dtype=wp.float64), left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
        left_entry: wp.array(dtype=wp.int32), right_entry: wp.array(dtype=wp.int32), offset: int,
        duration: wp.float64, coefficients: wp.array(dtype=wp.float64), face_offset: wp.array(dtype=wp.float64)):
    face = wp.tid()
    q = flow[face]
    if left_entry[face] >= 0:
        coefficients[left_entry[face]] = duration * wp.max(q, wp.float64(0.0))
    if right_entry[face] >= 0:
        coefficients[right_entry[face]] = duration * wp.min(q, wp.float64(0.0))
    value = duration * affine[face]
    if (q >= wp.float64(0.0) and left[face] < 0) or (q < wp.float64(0.0) and right[face] < 0):
        value += duration * q * inflow[face]
    face_offset[offset + face] = value


@wp.kernel
def _local_cells(water: wp.array(dtype=wp.float64), injection: wp.array(dtype=wp.float64),
        concentration: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
        loading: wp.array(dtype=wp.float64), offset: int, fraction: wp.float64,
        target_water: wp.array(dtype=wp.float64), target_injection: wp.array(dtype=wp.float64),
        target_extraction: wp.array(dtype=wp.float64), target_loading: wp.array(dtype=wp.float64),
        target_source: wp.array(dtype=wp.float64), maximum_water: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    index = offset + cell
    target_water[index] = water[cell]
    target_injection[index] = fraction * injection[cell] * concentration[cell]
    target_extraction[index] = fraction * extraction[cell]
    target_loading[index] = fraction * loading[cell]
    target_source[index] = target_injection[index] + target_loading[index]
    wp.atomic_max(maximum_water, 0, water[cell])


@wp.kernel
def _exchange_faces(volume: wp.array(dtype=wp.float64), first_entry: wp.array(dtype=wp.int32),
        second_entry: wp.array(dtype=wp.int32), offset: int, fraction: wp.float64,
        coefficients: wp.array(dtype=wp.float64), affine: wp.array(dtype=wp.float64)):
    link = wp.tid()
    value = fraction * volume[link]
    coefficients[first_entry[link]] = wp.max(value, wp.float64(0.0))
    coefficients[second_entry[link]] = wp.min(value, wp.float64(0.0))
    affine[offset + link] = wp.float64(0.0)


@wp.kernel
def _matrix_values(indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
        origins: wp.array(dtype=wp.int32), signs: wp.array(dtype=wp.float64),
        face_coefficients: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
        extraction: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        data: wp.array(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64),
        reservoir: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    diag = wp.float64(0.0)
    for entry in range(indptr[cell], indptr[cell + 1]):
        value = water[cell] + extraction[cell]
        if origins[entry] >= 0:
            value = signs[entry] * face_coefficients[origins[entry]]
        data[entry] = value
        if indices[entry] == cell:
            diag += value
    retained = active[cell] != 0 and water[cell] == wp.float64(0.0) and diag == wp.float64(0.0)
    reservoir[cell] = int(retained)
    if active[cell] == 0 or retained:
        for entry in range(indptr[cell], indptr[cell + 1]):
            data[entry] = wp.float64(0.0)
            if origins[entry] < 0:
                data[entry] = wp.float64(1.0)
        diag = wp.float64(1.0)
    diagonal[cell] = diag


class _Assembly:
    """Cache immutable sparse topology; update values entirely with Warp."""

    def __init__(self, solver, prepared, links):
        self.device = solver.backend._device
        self.domains = {}
        face_rows, face_columns = [], []
        lefts, rights = [], []
        face_offset = 0
        entry_offset = 0
        for name, packet in prepared.items():
            host = packet.geometry.host
            cell_offset = solver.slices[name].start
            rows = np.repeat(np.arange(host.n_faces), np.diff(packet.geometry.dispersion_indptr_host))
            valid_left = np.flatnonzero(host.left >= 0)
            valid_right = np.flatnonzero(host.right >= 0)
            face_rows.extend((rows + face_offset, valid_left + face_offset, valid_right + face_offset))
            face_columns.extend((packet.geometry.dispersion_indices_host + cell_offset,
                host.left[valid_left] + cell_offset, host.right[valid_right] + cell_offset))
            disp_positions = np.arange(entry_offset, entry_offset + len(rows))
            entry_offset += len(rows)
            left_positions = np.full(host.n_faces, -1, dtype=np.int32)
            left_positions[valid_left] = np.arange(entry_offset, entry_offset + len(valid_left))
            entry_offset += len(valid_left)
            right_positions = np.full(host.n_faces, -1, dtype=np.int32)
            right_positions[valid_right] = np.arange(entry_offset, entry_offset + len(valid_right))
            entry_offset += len(valid_right)
            self.domains[name] = dict(face_offset=face_offset, cells=host.size, faces=host.n_faces,
                dispersion=disp_positions, left_positions=left_positions, right_positions=right_positions,
                left=_upload(host.left, self.device, integer=True), right=_upload(host.right, self.device, integer=True))
            lefts.append(np.where(host.left >= 0, host.left + cell_offset, -1))
            rights.append(np.where(host.right >= 0, host.right + cell_offset, -1))
            face_offset += host.n_faces
        self.exchange_face_indices = np.arange(face_offset, face_offset + links.count, dtype=np.int32)
        exchange_first_positions = np.arange(entry_offset, entry_offset + links.count)
        exchange_second_positions = np.arange(entry_offset + links.count, entry_offset + 2 * links.count)
        face_rows.extend((self.exchange_face_indices, self.exchange_face_indices))
        face_columns.extend((links.first, links.second))
        lefts.append(links.first)
        rights.append(links.second)
        left, right = np.concatenate(lefts).astype(np.int32), np.concatenate(rights).astype(np.int32)
        rows = np.concatenate(face_rows).astype(np.int32)
        columns = np.concatenate(face_columns).astype(np.int32)
        pointers, order = _csr_order(rows, len(left))
        reverse_order = np.empty_like(order)
        reverse_order[order] = np.arange(order.size)
        for data in self.domains.values():
            data["dispersion"] = _upload(reverse_order[data["dispersion"]], self.device, integer=True)
            for name in ("left_positions", "right_positions"):
                positions = data[name]
                positions[positions >= 0] = reverse_order[positions[positions >= 0]]
                data[name] = _upload(positions, self.device, integer=True)
        self.exchange_first = _upload(reverse_order[exchange_first_positions], self.device, integer=True)
        self.exchange_second = _upload(reverse_order[exchange_second_positions], self.device, integer=True)
        rows, columns = rows[order], columns[order]
        valid_left, valid_right = left[rows] >= 0, right[rows] >= 0
        matrix_rows = np.r_[left[rows[valid_left]], right[rows[valid_right]], np.arange(solver.size)]
        matrix_columns = np.r_[columns[valid_left], columns[valid_right], np.arange(solver.size)]
        matrix_origins = np.r_[np.flatnonzero(valid_left), np.flatnonzero(valid_right), np.full(solver.size, -1)]
        matrix_signs = np.r_[np.ones(np.count_nonzero(valid_left)), -np.ones(np.count_nonzero(valid_right)), np.ones(solver.size)]
        matrix_pointers, matrix_order = _csr_order(matrix_rows, solver.size)
        incident_cells = np.r_[left[left >= 0], right[right >= 0]]
        incident_faces = np.r_[np.flatnonzero(left >= 0), np.flatnonzero(right >= 0)]
        incident_signs = np.r_[np.ones(np.count_nonzero(left >= 0)), -np.ones(np.count_nonzero(right >= 0))]
        divptr, divorder = _csr_order(incident_cells, solver.size)
        if max(len(columns), len(matrix_columns), len(incident_faces)) >= np.iinfo(np.int32).max:
            raise ValueError("Coupled resident topology exceeds int32 capacity.")
        self.origins = _upload(matrix_origins[matrix_order], self.device, integer=True)
        self.signs = _upload(matrix_signs[matrix_order], self.device)
        arrays = dict(
            face_indptr=_upload(pointers, self.device, integer=True),
            face_indices=_upload(columns, self.device, integer=True),
            matrix_indptr=_upload(matrix_pointers, self.device, integer=True),
            matrix_indices=_upload(matrix_columns[matrix_order], self.device, integer=True),
            divergence_indptr=_upload(divptr, self.device, integer=True),
            divergence_faces=_upload(incident_faces[divorder], self.device, integer=True),
            divergence_signs=_upload(incident_signs[divorder], self.device),
            left=_upload(left, self.device, integer=True), right=_upload(right, self.device, integer=True),
            exchange_faces=_upload(self.exchange_face_indices, self.device, integer=True),
            exchange_signs=_upload(np.ones(links.count), self.device),
            face_data=wp.zeros(len(columns), dtype=wp.float64, device=self.device),
            face_offset=wp.zeros(len(left), dtype=wp.float64, device=self.device),
            matrix_data=wp.zeros(len(matrix_columns), dtype=wp.float64, device=self.device),
            reservoir=wp.zeros(solver.size, dtype=wp.int32, device=self.device),
        )
        for name in ("water_end", "source_mass", "extraction_volume", "injection_mass", "loading_mass", "diagonal"):
            arrays[name] = wp.zeros(solver.size, dtype=wp.float64, device=self.device)
        self.maximum_water = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.step = SimpleNamespace(size=solver.size, active=solver.backend.active, device_resident=True, **arrays)

    def assemble(self, solver, prepared, external, links, start, end):
        step = self.step
        duration = end - start
        packet_duration = next(iter(prepared.values())).duration
        fraction = duration / packet_duration
        self.maximum_water.zero_()
        for name, packet in prepared.items():
            problem = packet.problem_at(end, role="end")
            data = self.domains[name]
            if problem.dispersion_data.size:
                wp.launch(_dispersion_values, dim=problem.dispersion_data.size,
                    inputs=[problem.dispersion_data, data["dispersion"], wp.float64(duration), step.face_data], device=self.device)
            wp.launch(_local_faces, dim=data["faces"],
                inputs=[problem.face_flow, problem.inflow, problem.dispersion_offset, data["left"], data["right"],
                    data["left_positions"], data["right_positions"], data["face_offset"], wp.float64(duration),
                    step.face_data, step.face_offset], device=self.device)
            raw = external[name]
            wp.launch(_local_cells, dim=data["cells"],
                inputs=[problem.water_volume, raw.injection_volume, raw.injection_concentration,
                    raw.extraction_volume, raw.mass_loading, solver.slices[name].start, wp.float64(fraction),
                    step.water_end, step.injection_mass, step.extraction_volume,
                    step.loading_mass, step.source_mass, self.maximum_water], device=self.device)
        if links.count:
            wp.launch(_exchange_faces, dim=links.count,
                inputs=[links.volume, self.exchange_first, self.exchange_second,
                    int(self.exchange_face_indices[0]), wp.float64(fraction), step.face_data, step.face_offset], device=self.device)
        wp.launch(_matrix_values, dim=solver.size,
            inputs=[step.matrix_indptr, step.matrix_indices, self.origins, self.signs,
                step.face_data, step.water_end, step.extraction_volume, step.active,
                step.matrix_data, step.diagonal, step.reservoir], device=self.device)
        return step


def advance_device_coupled(solver, intervals, exchanges, *, record_exchange=False):
    """Advance one joint device interval with the existing physical acceptance gates."""
    from .coupled import CoupledAdvanceReport

    if solver.backend_name != "warp":
        raise ValueError("Device intervals require the Warp coupled backend.")
    if not all(getattr(packet, "device_resident", False) for packet in intervals.values()):
        raise TypeError("Use resident packets for every coupled domain.")
    intervals = _local_packets(solver, intervals)
    first = next(iter(intervals.values()))
    start, end = first.start_time, first.end_time
    if start != solver.current_time:
        raise ValueError("Coupled interval must start at the accepted time.")
    if any(packet.start_time != start or packet.end_time != end for packet in intervals.values()):
        raise ValueError("All coupled intervals must share their start and end times.")
    links = []
    for link in exchanges:
        if not getattr(link, "device_resident", False):
            from ..interchange import import_exchange_links

            link = import_exchange_links(link)
            link = DeviceExchangeLinks(link.first_domain, link.first_cells, link.second_domain, link.second_cells,
                _upload(link.volumes, solver.backend._device),
                None if link.absolute_volumes is None else _upload(link.absolute_volumes, solver.backend._device), link.label)
        elif not getattr(link, "device_resident", False) or not hasattr(link, "_topology_key"):
            raise TypeError("exchanges must contain ExchangeLinks or DeviceExchangeLinks.")
        links.append(link)
    key = tuple(link._topology_key for link in links)
    if not hasattr(solver, "_device_link_workspaces"):
        solver._device_link_workspaces = {}
    workspace = solver._device_link_workspaces.get(key)
    if workspace is None:
        workspace = _LinkWorkspace(solver, links)
        solver._device_link_workspaces[key] = workspace
    prepared = workspace.prepare(solver, intervals, links, end - start)
    geometry_key = tuple(id(packet.geometry) for packet in prepared.values())
    assembly = workspace.assemblies.get(geometry_key)
    if assembly is None:
        assembly = _Assembly(solver, prepared, workspace)
        workspace.assemblies[geometry_key] = assembly
    checkpoint = solver.checkpoint(slot="resident_coupled_advance")
    initial_count, initial_iterations = solver.accepted_steps, solver.linear_iterations
    forward, reverse = _CompensatedSum(), _CompensatedSum()
    receipts = np.zeros(workspace.count) if record_exchange else None
    try:
        while solver.current_time < end:
            next_time = min(end, solver.current_time + solver.maximum_time_step)
            if next_time <= solver.current_time:
                raise RuntimeError("Coupled timestep is below representable clock resolution.")
            step = assembly.assemble(solver, prepared, intervals, workspace, solver.current_time, next_time)
            metrics = solver.backend.trial(step, solver.linear_options)
            solver._check_trial(metrics, float(assembly.maximum_water.numpy()[0]))
            if receipts is not None:
                receipts += solver.backend.sample_flux(assembly.exchange_face_indices)
            solver.backend.accept()
            solver._water = None
            solver.current_time = next_time
            solver.accepted_steps += 1
            solver.linear_iterations += metrics["linear_iterations"]
            solver._scale = max(solver._scale, metrics["maximum"])
            for name, accumulator in solver._ledger.items():
                accumulator.add(float(metrics[name]))
            forward.add(metrics["exchange_forward"])
            reverse.add(metrics["exchange_reverse"])
            solver.last_budget = _make_budget(solver._initial_mass, metrics["mass_after"],
                {name: value.total for name, value in solver._ledger.items()})
        grouped = None
        if receipts is not None:
            stops = np.cumsum([link.volumes.size for link in links])
            grouped = tuple(_readonly(values) for values in np.split(receipts, stops[:-1])) if links else ()
        report = CoupledAdvanceReport(solver.last_budget, solver.accepted_steps - initial_count,
            solver.linear_iterations - initial_iterations, forward.total, reverse.total, grouped)
        solver.last_report = report
        return report
    except BaseException:
        solver.restore(checkpoint)
        raise
