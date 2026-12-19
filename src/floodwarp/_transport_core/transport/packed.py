"""Shared diffusion hierarchy and the serial packed cycle for stationary transport."""

import numpy as np
from numba import njit

from ..mesh.structured3d import StructuredGrid3D


@njit(inline="always")
def _neighbors(i, begin, end, width, east, north, x):
    # Links at row ends are exactly zero, including incomplete aggregates.
    value = 0.0
    if i > begin:
        value += east[i - 1] * x[i - 1]
    if i + 1 < end:
        value += east[i] * x[i + 1]
    if i - width >= begin:
        value += north[i - width] * x[i - width]
    if i + width < end:
        value += north[i] * x[i + width]
    return value


@njit(cache=True, nogil=True)
def _cycle(values, output, offsets, widths, east, north, diagonal, dt, rhs, x):
    """One forward/backward Gauss-Seidel pair and a constant correction per aggregate."""
    rhs[:values.size] = values
    x.fill(0.0)
    last = len(widths) - 1
    for level in range(last):
        begin, end = offsets[level], offsets[level + 1]
        width = widths[level]
        rhs[end:offsets[level + 2]] = 0.0
        for i in range(begin, end):
            value = _neighbors(i, begin, end, width, east, north, x)
            x[i] = (rhs[i] + dt * value) / diagonal[i]
        for row in range((end - begin) // width):
            parent = end + (row // 2) * widths[level + 1]
            for col in range(width):
                i = begin + row * width + col
                value = _neighbors(i, begin, end, width, east, north, x)
                rhs[parent + col // 2] += rhs[i] + dt * value - diagonal[i] * x[i]
    x[-1] = rhs[-1] / diagonal[-1]
    for level in range(last - 1, -1, -1):
        begin, end = offsets[level], offsets[level + 1]
        width = widths[level]
        for row in range((end - begin) // width):
            parent = end + (row // 2) * widths[level + 1]
            for col in range(width):
                x[begin + row * width + col] += x[parent + col // 2]
        for i in range(end - 1, begin - 1, -1):
            value = _neighbors(i, begin, end, width, east, north, x)
            x[i] = (rhs[i] + dt * value) / diagonal[i]
    output[:] = x[:output.size]


def _links(problem, side):
    """Read the positive, shared interior conductances from the prepared face rows."""
    faces = problem.cell_faces[:, side]
    starts = problem.dispersion_indptr[faces]
    interior = problem.dispersion_indptr[faces + 1] - starts == 2
    weights = np.zeros(problem.size)
    weights[interior] = problem.dispersion_data[starts[interior]]
    return weights.reshape(problem.shape[1:])


def _sum_links(east, north):
    total = east + north
    total[:, 1:] += east[:, :-1]
    total[1:, :] += north[:-1, :]
    return total


def _coarsen(mass, loss, east, north):
    # P is piecewise constant. P.T A P cancels internal links, adds parallel
    # links and sums cell inventories. Pad the far edges only for the reduction.
    ny, nx = mass.shape
    padded = np.pad(np.stack((mass, loss, east, north)), ((0, 0), (0, ny % 2), (0, nx % 2)))
    blocks = padded.reshape(4, (ny + 1) // 2, 2, (nx + 1) // 2, 2)
    storage, sinks = blocks[:2].sum(axis=(2, 4))
    return storage, sinks, blocks[2, :, :, :, 1].sum(axis=1), blocks[3, :, 1, :, :].sum(axis=2)


def plane_fields(problem):
    """Return shared storage, loss diagonal and links for a fully wet diffusion layer."""
    if (type(problem.grid) is not StructuredGrid3D or problem.shape[0] != 1
            or not problem.active.all() or problem.storage_dtype != np.float64
            or np.any(problem.face_flow)):
        return None
    if any(np.any(problem.dispersion[..., i, j]) for i, j in ((0, 1), (0, 2), (1, 2))):
        return None
    mass = problem.water_volume.reshape(problem.shape[1:])
    east, north = _links(problem, 1), _links(problem, 3)
    if not (east.any() or north.any()):
        return None
    return mass, problem.linear_diagonal.reshape(mass.shape), east, north


def plane_levels(mass, rate, east, north):
    """Piecewise constant Galerkin hierarchy, including partial edge aggregates."""
    loss = np.maximum(rate - _sum_links(east, north), 0.0)
    while True:
        yield mass, rate, east, north
        if mass.size == 1:
            return
        mass, loss, east, north = _coarsen(mass, loss, east, north)
        rate = loss + _sum_links(east, north)


def make_packed_cycle(problem):
    """Specialise the fully wet diffusion problem. Other systems use packed CSR."""
    fields = plane_fields(problem)
    return None if fields is None else PackedCycle(*fields)


class PackedCycle:
    """Solver-owned contiguous levels and scratch for a stationary, fully wet layer."""

    def __init__(self, mass, rate, east, north):
        widths, offsets, fields = [], [0], []
        for mass, rate, east, north in plane_levels(mass, rate, east, north):
            widths.append(mass.shape[1])
            offsets.append(offsets[-1] + mass.size)
            fields.append((mass, rate, east, north))
        self.offsets = np.asarray(offsets)
        self.widths = np.asarray(widths)
        self.mass, self.rate, self.east, self.north = (
            np.concatenate(field, axis=None) for field in zip(*fields, strict=True)
        )
        self.rhs = np.empty_like(self.mass)
        self.x = np.empty_like(self.mass)
        self.diagonal = np.empty_like(self.mass)
        self.dt = None

    def prepare(self, dt):
        if dt != self.dt:
            np.multiply(self.rate, dt, out=self.diagonal)
            self.diagonal += self.mass
            self.dt = dt

    def apply(self, values, output):
        # Warp CPU arrays expose zero-copy NumPy views. No transfer or conversion.
        _cycle(np.asarray(values), np.asarray(output), self.offsets, self.widths, self.east,
               self.north, self.diagonal, self.dt, self.rhs, self.x)
