"""Device preparation, source births and timestep bounds for native random walks."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..mesh.terrain import TerrainGrid3D
from ..particles.device import DeviceParticleGeometry
from ..transport.model import _dispersion_tensor
from .dispersion import prepare_dispersion
from .model import WalkPacket
from .warp_backend import _uniform


@wp.kernel
def source_groups(
    cells: wp.array(dtype=wp.int32), faces: wp.array(dtype=wp.int32),
    kinds: wp.array(dtype=wp.int32), sides: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32), injection: wp.array(dtype=wp.float64),
    concentration: wp.array(dtype=wp.float64), loading: wp.array(dtype=wp.float64),
    face_flow: wp.array(dtype=wp.float64), inflow: wp.array(dtype=wp.float64),
    duration: wp.float64, amounts: wp.array(dtype=wp.float64),
    present: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32),
):
    group = wp.tid()
    cell = cells[group]
    amount = wp.float64(0.0)
    if active[cell] != 0:
        kind = kinds[group]
        if kind == 0:
            amount = injection[cell] * concentration[cell]
        elif kind == 1:
            amount = loading[cell]
        else:
            face = faces[group]
            rate = face_flow[face]
            incoming = rate > wp.float64(0.0)
            if sides[group] % 2 == 1:
                incoming = rate < wp.float64(0.0)
            if incoming:
                amount = wp.abs(rate) * duration * inflow[face]
    if not wp.isfinite(amount) or amount < wp.float64(0.0):
        wp.atomic_or(failure, 0, 1)
    amounts[group] = amount
    present[group] = int(amount > wp.float64(0.0))


@wp.kernel
def compact_groups(
    present: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
    selected: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), total: int,
):
    group = wp.tid()
    if present[group] != 0:
        selected[offsets[group]] = group
    if group == total - 1:
        count[0] = offsets[group] + present[group]


@wp.kernel
def source_mass_partials(
    amounts: wp.array(dtype=wp.float64), kinds: wp.array(dtype=wp.int32),
    total: int, partials: wp.array2d(dtype=wp.float64),
):
    block, kind = wp.tid()
    value = wp.float64(0.0)
    compensation = wp.float64(0.0)
    for group in range(block * 256, wp.min((block + 1) * 256, total)):
        if kinds[group] == kind:
            increment = amounts[group] - compensation
            updated = value + increment
            compensation = (updated - value) - increment
            value = updated
    partials[block, kind] = value - compensation


@wp.kernel
def source_mass_finish(
    partials: wp.array2d(dtype=wp.float64), blocks: int,
    result: wp.array(dtype=wp.float64),
):
    kind = wp.tid()
    value = wp.float64(0.0)
    compensation = wp.float64(0.0)
    for block in range(blocks):
        increment = partials[block, kind] - compensation
        updated = value + increment
        compensation = (updated - value) - increment
        value = updated
    result[kind] = value - compensation


@wp.kernel
def birth_parcels(
    selected: wp.array(dtype=wp.int32), group_cells: wp.array(dtype=wp.int32),
    group_sides: wp.array(dtype=wp.int32), group_amounts: wp.array(dtype=wp.float64),
    lower: wp.array2d(dtype=wp.float64), width: wp.array2d(dtype=wp.float64),
    water_start: wp.array(dtype=wp.float64), water_end: wp.array(dtype=wp.float64),
    start: wp.float64, duration: wp.float64, seed: wp.uint64,
    first_id: wp.int64, first_member: int, members: int, per_source: int, offset: int,
    positions: wp.array2d(dtype=wp.float64), logical: wp.array2d(dtype=wp.float64),
    masses: wp.array(dtype=wp.float64), extracted: wp.array(dtype=wp.float64),
    times: wp.array(dtype=wp.float64), releases: wp.array(dtype=wp.float64),
    activation: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32), exit_faces: wp.array(dtype=wp.int32),
    particle_ids: wp.array(dtype=wp.int64), source_ids: wp.array(dtype=wp.int64),
    crossings: wp.array(dtype=wp.int64), attempts: wp.array(dtype=wp.int64),
    rejections: wp.array(dtype=wp.int64),
):
    local = wp.tid()
    group_index = local // members
    member = first_member + local % members
    group = selected[group_index]
    cell = group_cells[group]
    side = group_sides[group]
    particle = offset + local
    identifier = first_id + wp.int64(group_index) * wp.int64(per_source) + wp.int64(member)
    for axis in range(3):
        position = lower[cell, axis] + width[cell, axis] * _uniform(seed, identifier, wp.int64(0), wp.int64(10 + axis))
        if side >= 0 and axis == side // 2:
            position = lower[cell, axis] + wp.float64(side % 2) * width[cell, axis]
        positions[particle, axis] = position
        logical[particle, axis] = position
    amount = group_amounts[group]
    mass = amount / wp.float64(per_source)
    if member == per_source - 1:
        mass = amount - wp.float64(per_source - 1) * mass
    birth = start + (wp.float64(member) + wp.float64(0.5)) * duration / wp.float64(per_source)
    fraction = (birth - start) / duration
    water = (wp.float64(1.0) - fraction) * water_start[cell] + fraction * water_end[cell]
    condition = int(0)
    if water <= wp.float64(0.0):
        condition = 2
    label = wp.int64(cell)
    if side >= 0:
        label = -wp.int64(side + 2)
    masses[particle] = mass
    extracted[particle] = wp.float64(0.0)
    times[particle] = birth
    releases[particle] = birth
    activation[particle] = birth
    cells[particle] = cell
    status[particle] = condition
    exit_faces[particle] = -1
    particle_ids[particle] = identifier
    source_ids[particle] = label
    crossings[particle] = wp.int64(0)
    attempts[particle] = wp.int64(0)
    rejections[particle] = wp.int64(0)


@wp.kernel
def factor_resident_tensor(
    physical: wp.array3d(dtype=wp.float64), slopes: wp.array2d(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), factor: wp.array3d(dtype=wp.float64),
    inverse: wp.array3d(dtype=wp.float64), projector: wp.array3d(dtype=wp.float64),
    diagonal: wp.array2d(dtype=wp.float64), logdet: wp.array(dtype=wp.float64),
    ranks: wp.array(dtype=wp.int32), reference: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    transform = wp.mat33d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
        wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
        -slopes[cell, 0], -slopes[cell, 1], wp.float64(1.0))
    tensor = wp.mat33d(wp.float64(0.0))
    for row in range(3):
        for column in range(3):
            tensor[row, column] = wp.float64(0.5) * (
                physical[cell, row, column] + physical[cell, column, row])
    tensor = transform * tensor * wp.transpose(transform)
    for row in range(3):
        diagonal[cell, row] = tensor[row, row]
        for column in range(3):
            factor[cell, row, column] = wp.float64(0.0)
            inverse[cell, row, column] = wp.float64(0.0)
            projector[cell, row, column] = wp.float64(0.0)
    ranks[cell] = 0
    logdet[cell] = wp.float64(0.0)
    if active[cell] != 0:
        matrix_scale = wp.float64(0.0)
        for row in range(3):
            for column in range(3):
                matrix_scale = wp.max(matrix_scale, wp.abs(tensor[row, column]))
        if not wp.isfinite(matrix_scale):
            wp.atomic_or(failure, 0, 1)
        normalised = tensor
        if matrix_scale > wp.float64(0.0):
            normalised = tensor / matrix_scale
        vectors, spectrum = wp.eig3(normalised)
        spectrum = spectrum * matrix_scale
        for first in range(3):
            for second in range(first + 1, 3):
                if spectrum[second] < spectrum[first]:
                    previous = spectrum[first]
                    spectrum[first] = spectrum[second]
                    spectrum[second] = previous
                    for row in range(3):
                        entry = vectors[row, first]
                        vectors[row, first] = vectors[row, second]
                        vectors[row, second] = entry
        scale = wp.max(wp.max(wp.abs(spectrum[0]), wp.abs(spectrum[1])),
            wp.max(wp.abs(spectrum[2]), wp.float64(2.2250738585072014e-308)))
        threshold = wp.float64(5.684341886080802e-14) * scale
        count = int(0)
        determinant = wp.float64(0.0)
        for axis in range(3):
            value = spectrum[axis]
            if not wp.isfinite(value) or value < -threshold:
                wp.atomic_or(failure, 0, 1)
            if value > threshold:
                pivot = int(0)
                for row in range(1, 3):
                    if wp.abs(vectors[row, axis]) > wp.abs(vectors[pivot, axis]):
                        pivot = row
                sign = wp.float64(1.0)
                if vectors[pivot, axis] < wp.float64(0.0):
                    sign = wp.float64(-1.0)
                for row in range(3):
                    factor[cell, row, count] = sign * vectors[row, axis] * wp.sqrt(value)
                    for column in range(3):
                        basis = vectors[row, axis] * vectors[column, axis]
                        inverse[cell, row, column] = inverse[cell, row, column] + basis / value
                        projector[cell, row, column] = projector[cell, row, column] + basis
                determinant = determinant + wp.log(value)
                count = count + 1
        ranks[cell] = count
        logdet[cell] = determinant
        if count > 0:
            wp.atomic_min(reference, 0, cell)
        for row in range(3):
            for column in range(3):
                if not wp.isfinite(inverse[cell, row, column]):
                    wp.atomic_or(failure, 0, 1)


@wp.kernel
def check_common_subspace(
    projector: wp.array3d(dtype=wp.float64), ranks: wp.array(dtype=wp.int32),
    reference: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    if ranks[cell] > 0:
        other = reference[0]
        if ranks[cell] != ranks[other]:
            wp.atomic_or(failure, 0, 2)
        for row in range(3):
            for column in range(3):
                if wp.abs(projector[cell, row, column] - projector[other, row, column]) > wp.float64(2.0e-11):
                    wp.atomic_or(failure, 0, 2)


@wp.kernel
def stochastic_timestep(
    width: wp.array2d(dtype=wp.float64), diagonal: wp.array2d(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), rates: wp.array2d(dtype=wp.float64),
    water_start: wp.array(dtype=wp.float64), water_end: wp.array(dtype=wp.float64),
    extraction: wp.array(dtype=wp.float64), duration: wp.float64,
    diffusion_cfl: wp.float64, advection_cfl: wp.float64,
    maximum: wp.float64, cap: wp.array(dtype=wp.float64),
    extraction_rate: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    removed = extraction[cell] / duration
    extraction_rate[cell] = removed
    if active[cell] != 0:
        limit = maximum
        diffusion = wp.float64(0.0)
        for axis in range(3):
            diffusion = diffusion + diagonal[cell, axis] / (width[cell, axis] * width[cell, axis])
        if diffusion > wp.float64(0.0):
            limit = wp.min(limit, wp.float64(0.5) * diffusion_cfl * diffusion_cfl / diffusion)
        throughput = wp.float64(0.0)
        for side in range(6):
            throughput = throughput + wp.abs(rates[cell, side])
        throughput = throughput + removed
        first = water_start[cell]
        second = water_end[cell]
        capacity = wp.max(first, second)
        if first > wp.float64(0.0) and second > wp.float64(0.0):
            capacity = wp.min(first, second)
        if throughput > wp.float64(0.0) and capacity > wp.float64(0.0):
            limit = wp.min(limit, advection_cfl * capacity / throughput)
        wp.atomic_min(cap, 0, limit)


def _source_layout(grid):
    """Prepare immutable source enumeration once in the reference solver order."""
    cells = np.arange(grid.size, dtype=np.int32)
    columns = cells % grid.nx
    rows = (cells // grid.nx) % grid.ny
    layers = cells // (grid.nx * grid.ny)
    x_size = grid.nz * grid.ny * (grid.nx + 1)
    y_size = grid.nz * (grid.ny + 1) * grid.nx
    groups = [cells, cells]
    faces = [np.full(grid.size, -1, dtype=np.int32), np.full(grid.size, -1, dtype=np.int32)]
    kinds = [np.zeros(grid.size, dtype=np.int32), np.ones(grid.size, dtype=np.int32)]
    sides = [np.full(grid.size, -1, dtype=np.int32), np.full(grid.size, -1, dtype=np.int32)]
    for side in range(6):
        axis = side // 2
        coordinate = (columns, rows, layers)[axis]
        maximum = (grid.nx, grid.ny, grid.nz)[axis] - 1
        selected = coordinate == (0 if side % 2 == 0 else maximum)
        chosen = cells[selected]
        if axis == 0:
            indices = (layers[selected] * grid.ny + rows[selected]) * (grid.nx + 1) + columns[selected] + side % 2
        elif axis == 1:
            indices = x_size + (layers[selected] * (grid.ny + 1) + rows[selected] + side % 2) * grid.nx + columns[selected]
        else:
            indices = x_size + y_size + ((layers[selected] + side % 2) * grid.ny + rows[selected]) * grid.nx + columns[selected]
        groups.append(chosen)
        faces.append(indices.astype(np.int32))
        kinds.append(np.full(len(chosen), 2, dtype=np.int32))
        sides.append(np.full(len(chosen), side, dtype=np.int32))
    return tuple(np.concatenate(parts) for parts in (groups, faces, kinds, sides))


class DeviceRandomWalkContext:
    """Persistent device configuration and work arrays for fixed native geometry."""

    def __init__(self, solver):
        self.solver = solver
        self.device = wp.get_device(solver.device)
        grid = solver.grid
        self.geometry = DeviceParticleGeometry(grid, solver._logical_lower,
            solver._logical_width, solver._geometry._neighbours, self.device)
        self.volumes = wp.array(solver._logical_grid.cell_volumes.reshape(-1), dtype=wp.float64, device=self.device)
        self.extraction_rate = wp.empty(grid.size, dtype=wp.float64, device=self.device)
        self.factor = wp.empty((grid.size, 3, 3), dtype=wp.float64, device=self.device)
        self.inverse = wp.empty_like(self.factor)
        self.diagonal = wp.empty((grid.size, 3), dtype=wp.float64, device=self.device)
        self.logdet = wp.empty(grid.size, dtype=wp.float64, device=self.device)
        self.rank = wp.empty(grid.size, dtype=wp.int32, device=self.device)
        self.modes = wp.array(solver.boundary_modes, dtype=wp.int32, device=self.device)
        self.cap = wp.empty(1, dtype=wp.float64, device=self.device)
        self.failure = wp.zeros(1, dtype=wp.int32, device=self.device)
        slopes = np.zeros((grid.size, 2))
        if isinstance(grid, TerrainGrid3D):
            slopes = np.broadcast_to(grid.cell_slopes()[None, ...], grid.shape + (2,)).reshape(-1, 2).copy()
        self.slopes_host = slopes
        self.slopes = wp.array(slopes, dtype=wp.float64, device=self.device)
        self.projector = None
        self.reference = None
        self._dispersion_token = object()
        self._modes_host = solver.boundary_modes.copy()
        layout = _source_layout(grid)
        self.group_cells, self.group_faces, self.group_kinds, self.group_sides = (
            wp.array(values, dtype=wp.int32, device=self.device) for values in layout
        )
        self.groups = len(layout[0])
        self.group_amounts = wp.empty(self.groups, dtype=wp.float64, device=self.device)
        self.present = wp.empty(self.groups, dtype=wp.int32, device=self.device)
        self.offsets = wp.empty_like(self.present)
        self.selected = wp.empty_like(self.present)
        self.group_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.blocks = (self.groups + 255) // 256
        self.mass_partials = wp.empty((self.blocks, 3), dtype=wp.float64, device=self.device)
        self.mass_totals = wp.empty(3, dtype=wp.float64, device=self.device)

    def _factors(self, prepared):
        interval = getattr(prepared, "interval", prepared)
        configuration = getattr(interval, "dispersion_configuration", None)
        token = getattr(interval, "dispersion_token", None)
        if configuration is not None and token is not None and token == self._dispersion_token:
            return
        if configuration is not None:
            tensor = _dispersion_tensor(configuration, self.solver.grid.shape).reshape(-1, 3, 3)
            if isinstance(self.solver.grid, TerrainGrid3D):
                transform = np.broadcast_to(np.eye(3), tensor.shape).copy()
                transform[:, 2, :2] = -self.slopes_host
                tensor = transform @ tensor @ np.swapaxes(transform, 1, 2)
            factors = prepare_dispersion(tensor, self.solver.grid.active.reshape(-1))
            for destination, values in zip((self.factor, self.inverse, self.logdet, self.rank), factors, strict=True):
                destination.assign(np.ascontiguousarray(values))
            self.diagonal.assign(np.ascontiguousarray(np.diagonal(tensor, axis1=1, axis2=2)))
            self._dispersion_token = token
            return
        if self.projector is None:
            self.projector = wp.empty_like(self.factor)
            self.reference = wp.empty(1, dtype=wp.int32, device=self.device)
        self.reference.fill_(self.solver.grid.size)
        self.failure.zero_()
        wp.launch(factor_resident_tensor, dim=self.solver.grid.size,
            inputs=[prepared.dispersion, self.slopes, self.geometry.active, self.factor,
                self.inverse, self.projector, self.diagonal, self.logdet, self.rank,
                self.reference, self.failure], device=self.device)
        wp.launch(check_common_subspace, dim=self.solver.grid.size,
            inputs=[self.projector, self.rank, self.reference, self.failure], device=self.device)
        failed = int(self.failure.numpy()[0])
        if failed & 2:
            raise ValueError("Nonzero random-walk dispersion tensors must share a diffusion rank and subspace; spatially changing nullspaces are unsupported.")
        if failed:
            raise ValueError("Resident dispersion inverse or eigendecomposition is not representable in FP64.")
        self._dispersion_token = object()

    def prepare(self, prepared, modes):
        self._factors(prepared)
        if not np.array_equal(modes, self._modes_host):
            self.modes.assign(modes)
            self._modes_host = modes.copy()
        segment = self.geometry.segment(prepared)
        self.cap.fill_(self.solver.maximum_time_step)
        wp.launch(stochastic_timestep, dim=self.solver.grid.size,
            inputs=[self.geometry.width, self.diagonal, self.geometry.active,
                segment.face_rates, prepared.water_start, prepared.water_end,
                prepared.extraction_volume, wp.float64(prepared.duration),
                wp.float64(self.solver.diffusion_cfl), wp.float64(self.solver.advection_cfl),
                wp.float64(self.solver.maximum_time_step), self.cap, self.extraction_rate],
            device=self.device)
        cap = float(self.cap.numpy()[0])
        if cap <= 0.0 or not np.isfinite(prepared.duration / cap):
            raise RuntimeError("The stochastic timestep is not representable.")
        packet = WalkPacket(segment, self.volumes, self.extraction_rate, self.factor,
            self.inverse, self.logdet, self.rank, self.modes,
            self.geometry.lower, self.geometry.width, False)
        return packet, max(1, math.ceil(prepared.duration / cap))

    def prepare_sources(self, prepared):
        problem = prepared._start_problem
        self.failure.zero_()
        wp.launch(source_groups, dim=self.groups,
            inputs=[self.group_cells, self.group_faces, self.group_kinds, self.group_sides,
                self.geometry.active, prepared.injection_volume, prepared.injection_concentration,
                prepared.mass_loading, problem.face_flow, problem.inflow,
                wp.float64(prepared.duration), self.group_amounts, self.present, self.failure],
            device=self.device)
        wp.utils.array_scan(self.present, self.offsets, inclusive=False)
        wp.launch(compact_groups, dim=self.groups,
            inputs=[self.present, self.offsets, self.selected, self.group_count, self.groups],
            device=self.device)
        if int(self.failure.numpy()[0]):
            raise ValueError("Incoming source mass is not finite and nonnegative.")
        count = int(self.group_count.numpy()[0])
        parcels = count * self.solver.particles_per_source
        if self.solver._backend.count + parcels > self.solver.max_particles:
            raise RuntimeError("Incoming source parcels would exceed max_particles; interval restored.")
        wp.launch(source_mass_partials, dim=(self.blocks, 3),
            inputs=[self.group_amounts, self.group_kinds, self.groups, self.mass_partials],
            device=self.device)
        wp.launch(source_mass_finish, dim=3,
            inputs=[self.mass_partials, self.blocks, self.mass_totals], device=self.device)
        return count, self.mass_totals.numpy().copy()

    def append_sources(self, prepared, *, groups, first_id, first_member, members):
        if groups == 0 or members == 0:
            return
        backend = self.solver._backend
        count = groups * members
        offset = backend._count
        backend._ensure_capacity(offset + count)
        state = backend._accepted
        wp.launch(birth_parcels, dim=count,
            inputs=[self.selected, self.group_cells, self.group_sides, self.group_amounts,
                self.geometry.lower, self.geometry.width, prepared.water_start, prepared.water_end,
                wp.float64(prepared.start_time), wp.float64(prepared.duration),
                wp.uint64(self.solver.seed), wp.int64(first_id), first_member, members,
                self.solver.particles_per_source, offset,
                state["positions"], state["logical_positions"], state["masses"],
                state["extracted_mass"], state["times"], state["release_times"],
                state["activation_times"], state["cells"], state["status"], state["exit_faces"],
                state["particle_ids"], state["source_ids"], state["crossing_counts"],
                state["diffusion_attempts"], state["diffusion_rejections"]], device=self.device)
        backend._count += count
        backend._graph = None
        backend._resize_statistics()
        backend._last_statistics = None
