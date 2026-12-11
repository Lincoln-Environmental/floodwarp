"""Fixed transport topology uploaded once for resident numerical preparation."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import warp as wp

from ..mesh.terrain import TerrainGrid3D
from .model import TransportProblem


class DeviceTransportGeometry:
    """Immutable geometry and structural CSR shared by consecutive intervals.

    Geometry construction is a setup operation. Every water-dependent gradient,
    dispersion coefficient, diagonal and stability rate is formed on the device.
    Structural zeros remain allocated so wetting/drying never rebuilds CSR.
    """

    def __init__(self, grid, device):
        self.grid = grid
        self.device = wp.get_device(device)
        self.host = TransportProblem(grid, grid.cell_volumes * grid.active, 0.0,
            0.0, 0.0, allow_dry=True)
        model = self.host
        self.size, self.n_faces = model.size, model.n_faces
        self.shape = grid.shape
        self.terrain = isinstance(grid, TerrainGrid3D) and bool(np.any(
            grid.side_height[np.any(grid.active, axis=0)] != 0.0))
        self._constants = OrderedDict()
        for name in ("active", "left", "right", "axis", "cell_faces", "neighbours"):
            setattr(self, name, self.upload(getattr(model, name), wp.int32))
        for name in ("centres", "cell_widths", "face_area"):
            setattr(self, name, self.upload(getattr(model, name)))
        self.cell_volume = self.upload(grid.cell_volumes.reshape(-1))
        self.open_face = self.upload(model._open_face, wp.int32)
        sides = np.full(model.n_faces, -1, dtype=np.int32)
        for index, side in enumerate(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
            sides[model._side_face_indices[side].ravel()] = index
        self.side = self.upload(sides, wp.int32)
        self.side_host = sides
        self.side_face_indices = model._side_face_indices
        # Every face may use its adjacent cells and either cell's six neighbours.
        # The sorted union preserves the reference row accumulation order.
        pointers, indices = [0], []
        rows = []
        for face in range(model.n_faces):
            columns = set()
            if model._open_face[face]:
                for cell in (int(model.left[face]), int(model.right[face])):
                    if cell >= 0:
                        columns.add(cell)
                        columns.update(int(value) for value in model.neighbours[cell] if value >= 0)
            row = sorted(columns)
            rows.append(row)
            indices.extend(row)
            pointers.append(len(indices))
        self.dispersion_indptr_host = np.asarray(pointers, dtype=np.int32)
        self.dispersion_indices_host = np.asarray(indices, dtype=np.int32)
        self.dispersion_indptr = self.upload(self.dispersion_indptr_host, wp.int32)
        self.dispersion_indices = self.upload(self.dispersion_indices_host, wp.int32)
        cell_pointers, cell_indices = [0], []
        for cell in range(model.size):
            columns = set()
            if model.active[cell]:
                for face in model.cell_faces[cell]:
                    columns.update(rows[int(face)])
            cell_indices.extend(sorted(columns))
            cell_pointers.append(len(cell_indices))
        self.cell_indptr = self.upload(cell_pointers, wp.int32)
        self.cell_indices = self.upload(cell_indices, wp.int32)
        physical = model.centres
        face_centres = np.zeros((model.n_faces, 3))
        normals = np.zeros((model.n_faces, 3))
        areas = model.face_area.copy()
        if self.terrain:
            physical = np.asarray(grid.physical_cell_centres())
            face_centres, vectors = grid.physical_face_geometry()
            areas = np.linalg.norm(vectors, axis=1)
            normals[model._open_face] = vectors[model._open_face] / areas[model._open_face, None]
        else:
            normals[np.arange(model.n_faces), model.axis] = 1.0
            for face in range(model.n_faces):
                left, right, axis = model.left[face], model.right[face], model.axis[face]
                if left >= 0 and right >= 0:
                    face_centres[face] = model.centres[left]
                    face_centres[face, axis] += 0.5 * model.cell_widths[left, axis]
                else:
                    cell = left if left >= 0 else right
                    orientation = 1.0 if left >= 0 else -1.0
                    face_centres[face] = model.centres[cell]
                    face_centres[face, axis] += orientation * 0.5 * model.cell_widths[cell, axis]
        self.physical_centres = self.upload(physical, wp.vec3d)
        self.face_centres = self.upload(face_centres, wp.vec3d)
        self.normals = self.upload(normals, wp.vec3d)
        self.areas = self.upload(areas)
        distances = np.zeros((model.size, 6))
        directions = np.zeros((model.size, 6, 3))
        for cell in np.flatnonzero(model.active):
            for side in range(6):
                neighbour = model.neighbours[cell, side]
                face = model.cell_faces[cell, side]
                if neighbour < 0 and model.left[face] >= 0 and model.right[face] >= 0:
                    # An inactive interior neighbour is never a gradient sample.
                    # Native terrain geometry need not define closed-face moments.
                    distances[cell, side] = 1.0
                    continue
                displacement = ((physical[neighbour] if neighbour >= 0 else face_centres[face]) - physical[cell])
                distance = float(np.linalg.norm(displacement))
                if not np.isfinite(distance) or distance <= 0.0:
                    raise ValueError("Active gradient geometry requires positive finite distances.")
                distances[cell, side] = distance
                directions[cell, side] = displacement / distance
        self.sample_distances = self.upload(distances)
        self.sample_directions = self.upload(directions)
        # Tangential boundary finite differences match np.gradient(edge_order=2).
        gradient_indices = np.full((model.n_faces, 3, 3), -1, dtype=np.int32)
        gradient_weights = np.zeros((model.n_faces, 3, 3))
        coordinates = (grid.x_centres, grid.y_centres, grid.z_centres)
        for side, faces in model._side_face_indices.items():
            normal_axis = "xyz".index(side[0])
            tangential = [axis for axis in (2, 1, 0) if axis != normal_axis]
            for array_axis, axis in enumerate(tangential):
                count = faces.shape[array_axis]
                if count <= 1:
                    continue
                positions = coordinates[axis]
                for location in np.ndindex(faces.shape):
                    index = location[array_axis]
                    if count == 2:
                        selected = [0, 1]
                    elif index == 0:
                        selected = [0, 1, 2]
                    elif index == count - 1:
                        selected = [count - 3, count - 2, count - 1]
                    else:
                        selected = [index - 1, index, index + 1]
                    offsets = positions[selected] - positions[index]
                    matrix = np.vstack([offsets ** power for power in range(len(selected))])
                    target = np.zeros(len(selected))
                    target[1] = 1.0
                    weights = np.linalg.solve(matrix, target)
                    face = faces[location]
                    for slot, sample in enumerate(selected):
                        neighbour_location = list(location)
                        neighbour_location[array_axis] = sample
                        gradient_indices[face, axis, slot] = faces[tuple(neighbour_location)]
                        gradient_weights[face, axis, slot] = weights[slot]
        self.boundary_gradient_indices = self.upload(gradient_indices, wp.int32)
        self.boundary_gradient_weights = self.upload(gradient_weights)

    def upload(self, values, dtype=wp.float64):
        if isinstance(values, wp.array):
            if values.device != self.device or values.dtype != dtype:
                raise ValueError("Resident field dtype/device differs from transport geometry.")
            return values
        return wp.array(np.asarray(values, dtype=np.int32 if dtype == wp.int32 else np.float64),
            dtype=dtype, device=self.device)

    def constant(self, value, size):
        key = (float(value), int(size))
        if key not in self._constants:
            if len(self._constants) >= 16:
                self._constants.popitem(last=False)
            self._constants[key] = wp.full(size, value=float(value), dtype=wp.float64, device=self.device)
        self._constants.move_to_end(key)
        return self._constants[key]


def device_geometry(grid, device):
    """Return one setup allocation per live grid and execution device."""
    key = str(wp.get_device(device))
    cache = getattr(grid, "_resident_transport_geometry", None)
    if cache is None:
        cache = {}
        grid._resident_transport_geometry = cache
    if key not in cache:
        cache[key] = DeviceTransportGeometry(grid, device)
    return cache[key]
