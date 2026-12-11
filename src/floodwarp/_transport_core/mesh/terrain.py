"""Native terrain face moments and a continuous map for particle coordinates.

The upward logical coordinate is ``u = -depth``. Native FV face moments define
the Eulerian geometry. Particle positions use a separate, explicit continuous
surface reconstruction through native centres and side-face midpoints: each
cell is split into four bilinear patches, with shared corner heights averaged
from active-cell corner predictions. Inactive DEM samples never participate.
This reconstruction is affine-exact on a plane with complete native support;
the native moments do not uniquely specify a continuous surface on a general DEM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .structured3d import StructuredGrid3D


def _readonly(values: Any) -> np.ndarray:
    result = np.ascontiguousarray(values)
    return np.frombuffer(result.tobytes(), dtype=result.dtype).reshape(result.shape)


@dataclass(frozen=True, slots=True, init=False)
class TerrainGrid3D(StructuredGrid3D):
    """A volume-preserving terrain slab with native finite-volume face moments.

    Array order remains ``(nz, ny, nx)`` with upward logical ``z_faces``. All
    physical positions are relative to ``elevation_datum``; add that datum to
    physical z only when absolute elevations are required. Dispersion tensors
    and exposed particle positions are physical Cartesian quantities.

    :param surface_elevation: Native relative centre elevations, ``(ny, nx)``.
    :param side_height: Native W/E/S/N face-height offsets, ``(ny, nx, 4)``.
    :param elevation_datum: Absolute elevation corresponding to physical z=0.
    """

    surface_elevation: np.ndarray
    side_height: np.ndarray
    elevation_datum: float
    _map_x: np.ndarray
    _map_y: np.ndarray
    _map_height: np.ndarray
    _native_receipt_signature: str | None

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        *,
        x_faces: Any | None = None,
        y_faces: Any | None = None,
        z_faces: Any | None = None,
        active: Any | None = None,
        surface_elevation: Any,
        side_height: Any,
        elevation_datum: float = 0.0,
    ) -> None:
        StructuredGrid3D.__init__(
            self,
            nx,
            ny,
            nz,
            x_faces=x_faces,
            y_faces=y_faces,
            z_faces=z_faces,
            active=active,
        )
        if not np.array_equal(self.active, np.broadcast_to(self.active[0], self.shape)):
            raise ValueError(
                "Terrain slabs require the same active columns in every layer."
            )
        surface = np.asarray(surface_elevation, dtype=np.float64)
        sides = np.asarray(side_height, dtype=np.float64)
        if surface.shape != (self.ny, self.nx) or not np.all(np.isfinite(surface)):
            raise ValueError("surface_elevation must be finite with shape (ny, nx).")
        if sides.shape != (self.ny, self.nx, 4) or not np.all(np.isfinite(sides)):
            raise ValueError("side_height must be finite with shape (ny, nx, 4).")
        datum = float(elevation_datum)
        if not np.isfinite(datum):
            raise ValueError("elevation_datum must be finite.")
        columns = self.active[0]
        surface = np.where(columns, surface, 0.0)
        sides = np.where(columns[..., None], sides, 0.0)
        pairs = (
            (
                columns[:, :-1] & columns[:, 1:],
                surface[:, :-1] + sides[:, :-1, 1],
                surface[:, 1:] + sides[:, 1:, 0],
            ),
            (
                columns[:-1, :] & columns[1:, :],
                surface[:-1, :] + sides[:-1, :, 3],
                surface[1:, :] + sides[1:, :, 2],
            ),
        )
        for usable, first, second in pairs:
            scale = np.maximum(1.0, np.maximum(np.abs(first), np.abs(second)))
            if np.any(
                usable & (np.abs(first - second) > 128.0 * np.finfo(float).eps * scale)
            ):
                raise ValueError(
                    "Adjacent active terrain cells must share face-centre heights."
                )
        object.__setattr__(self, "surface_elevation", _readonly(surface))
        object.__setattr__(self, "side_height", _readonly(sides))
        object.__setattr__(self, "elevation_datum", datum)
        object.__setattr__(self, "_native_receipt_signature", None)
        for name in ("x_faces", "y_faces", "z_faces", "active"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        self._build_surface_map()

    def transport_payload(self) -> dict[str, Any]:
        """Export versioned terrain data without losing the physical geometry."""
        from ..interchange import export_transport_payload

        return export_transport_payload(self, "terrain_grid3d")

    def _build_surface_map(self) -> None:
        map_x = np.empty(2 * self.nx + 1, dtype=np.float64)
        map_y = np.empty(2 * self.ny + 1, dtype=np.float64)
        map_x[::2], map_x[1::2] = self.x_faces, self.x_centres
        map_y[::2], map_y[1::2] = self.y_faces, self.y_centres
        heights = np.zeros((2 * self.ny + 1, 2 * self.nx + 1), dtype=np.float64)
        counts = np.zeros_like(heights)
        zero = np.zeros((self.ny, self.nx), dtype=np.float64)
        offsets_x = (self.side_height[..., 0], zero, self.side_height[..., 1])
        offsets_y = (self.side_height[..., 2], zero, self.side_height[..., 3])
        active = self.active[0]
        for row, offset_y in enumerate(offsets_y):
            rows = slice(row, row + 2 * self.ny, 2)
            for column, offset_x in enumerate(offsets_x):
                columns = slice(column, column + 2 * self.nx, 2)
                heights[rows, columns] += active * (
                    self.surface_elevation + offset_x + offset_y
                )
                counts[rows, columns] += active
        np.divide(heights, counts, out=heights, where=counts > 0.0)
        object.__setattr__(self, "_map_x", _readonly(map_x))
        object.__setattr__(self, "_map_y", _readonly(map_y))
        object.__setattr__(self, "_map_height", _readonly(heights))

    def _surface_values(self, xy: Any) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(xy, dtype=np.float64)
        if points.ndim < 1 or points.shape[-1] != 2 or not np.all(np.isfinite(points)):
            raise ValueError(
                "Terrain horizontal coordinates must be finite (..., 2) arrays."
            )
        indices = []
        fractions = []
        widths = []
        for axis, faces in enumerate((self._map_x, self._map_y)):
            coordinate = points[..., axis]
            tolerance = (
                64.0 * np.finfo(float).eps * max(1.0, abs(faces[0]), abs(faces[-1]))
            )
            if np.any(coordinate < faces[0] - tolerance) or np.any(
                coordinate > faces[-1] + tolerance
            ):
                raise ValueError(
                    "Terrain coordinates lie outside the horizontal grid footprint."
                )
            coordinate = np.clip(coordinate, faces[0], faces[-1])
            index = np.clip(
                np.searchsorted(faces, coordinate, side="right") - 1, 0, len(faces) - 2
            )
            width = faces[index + 1] - faces[index]
            indices.append(index)
            fractions.append((coordinate - faces[index]) / width)
            widths.append(width)
        i, j = indices
        tx, ty = fractions
        h00 = self._map_height[j, i]
        h10 = self._map_height[j, i + 1]
        h01 = self._map_height[j + 1, i]
        h11 = self._map_height[j + 1, i + 1]
        height = (1.0 - ty) * ((1.0 - tx) * h00 + tx * h10) + ty * (
            (1.0 - tx) * h01 + tx * h11
        )
        slope_x = ((1.0 - ty) * (h10 - h00) + ty * (h11 - h01)) / widths[0]
        slope_y = ((1.0 - tx) * (h01 - h00) + tx * (h11 - h10)) / widths[1]
        return height, np.stack((slope_x, slope_y), axis=-1)

    def terrain_height(self, xy: Any) -> np.ndarray:
        """Evaluate the continuous particle surface relative to the datum."""
        return self._surface_values(xy)[0]

    def terrain_gradient(self, xy: Any) -> np.ndarray:
        """Return the local bilinear-patch slopes used by the pointwise map."""
        return self._surface_values(xy)[1]

    def logical_to_physical(self, points: Any) -> np.ndarray:
        """Map (...,3) logical positions to physical positions relative to datum."""
        values = np.asarray(points, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != 3 or not np.all(np.isfinite(values)):
            raise ValueError("Terrain positions must be finite (..., 3) arrays.")
        result = values.copy()
        result[..., 2] += self.terrain_height(values[..., :2])
        return result

    def physical_to_logical(self, points: Any) -> np.ndarray:
        """Invert the volume-preserving terrain shear exactly."""
        values = np.asarray(points, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != 3 or not np.all(np.isfinite(values)):
            raise ValueError("Terrain positions must be finite (..., 3) arrays.")
        result = values.copy()
        result[..., 2] -= self.terrain_height(values[..., :2])
        return result

    def cell_slopes(self) -> np.ndarray:
        """Return native face-moment tangent slopes with shape (ny,nx,2)."""
        sx = (self.side_height[..., 1] - self.side_height[..., 0]) / self.dx[None, :]
        sy = (self.side_height[..., 3] - self.side_height[..., 2]) / self.dy[:, None]
        return np.stack((sx, sy), axis=-1)

    def physical_velocity(self, logical_velocity: Any) -> np.ndarray:
        """Map cell-centred contravariant velocity to physical Cartesian velocity."""
        values = np.asarray(logical_velocity, dtype=np.float64)
        if values.shape not in (self.shape + (3,), (self.size, 3)):
            raise ValueError("Cell velocity must have shape (nz,ny,nx,3) or (size,3).")
        result = values.copy().reshape(self.shape + (3,))
        slopes = self.cell_slopes()
        result[..., 2] += (
            slopes[None, ..., 0] * result[..., 0]
            + slopes[None, ..., 1] * result[..., 1]
        )
        return result.reshape(values.shape)

    def physical_cell_centres(self) -> np.ndarray:
        """Return native collocation centres (size,3), relative to datum."""
        uu, yy, xx = np.meshgrid(
            self.z_centres, self.y_centres, self.x_centres, indexing="ij"
        )
        return np.column_stack(
            (xx.ravel(), yy.ravel(), (uu + self.surface_elevation).ravel())
        )

    def physical_face_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Return native face centres and positive-axis oriented area vectors.

        Faces are concatenated x, y, then upward-logical-z in the same order as
        ``TransportProblem``. Area vectors are integrated native face moments;
        their norms are not the surface integral of curved-patch area.
        """
        surface_x = np.zeros((self.ny, self.nx + 1), dtype=np.float64)
        count_x = np.zeros_like(surface_x)
        surface_y = np.zeros((self.ny + 1, self.nx), dtype=np.float64)
        count_y = np.zeros_like(surface_y)
        active = self.active[0]
        for orientation in (0, 1):
            x_slice = slice(orientation, self.nx + orientation)
            surface_x[:, x_slice] += active * (
                self.surface_elevation + self.side_height[..., orientation]
            )
            count_x[:, x_slice] += active
            y_slice = slice(orientation, self.ny + orientation)
            surface_y[y_slice, :] += active * (
                self.surface_elevation + self.side_height[..., 2 + orientation]
            )
            count_y[y_slice, :] += active
        np.divide(surface_x, count_x, out=surface_x, where=count_x > 0.0)
        np.divide(surface_y, count_y, out=surface_y, where=count_y > 0.0)
        centres = []
        vectors = []
        axes = (
            (self.z_centres, self.y_centres, self.x_faces, surface_x),
            (self.z_centres, self.y_faces, self.x_centres, surface_y),
            (self.z_faces, self.y_centres, self.x_centres, self.surface_elevation),
        )
        for axis, (u_values, y_values, x_values, surface) in enumerate(axes):
            uu, yy, xx = np.meshgrid(u_values, y_values, x_values, indexing="ij")
            centres.append(
                np.column_stack((xx.ravel(), yy.ravel(), (uu + surface).ravel()))
            )
            area = np.zeros(uu.shape + (3,), dtype=np.float64)
            if axis == 0:
                area[..., 0] = self.dz[:, None, None] * self.dy[None, :, None]
            elif axis == 1:
                area[..., 1] = self.dz[:, None, None] * self.dx[None, None, :]
            else:
                projected = self.dy[:, None] * self.dx[None, :]
                slopes = self.cell_slopes()
                area[..., 0] = -projected * slopes[..., 0]
                area[..., 1] = -projected * slopes[..., 1]
                area[..., 2] = projected
            vectors.append(area.reshape(-1, 3))
        return np.concatenate(centres), np.concatenate(vectors)
