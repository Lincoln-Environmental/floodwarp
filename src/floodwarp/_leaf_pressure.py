# SPDX-License-Identifier: AGPL-3.0-only
"""Packed, symmetric pressure V-cycle for a finite-volume leaf graph.

A = diag(area) + incidence.T @ diag(weight) @ incidence. Both sides
of each subface read the very same weight. Piecewise constant prolongation
and its transpose give P.T @ A @ P by adding areas and summing parallel
links between aggregates. Only these link sums change with depth and dt.
"""

import numpy as np
import warp as wp

from ._surface_pressure import PressurePCG
from ._transport_core.backend.warp_vector import (
    _REDUCTION_CHUNK,
    WarpVectorOps,
    reduction_width,
    store_partial,
)

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class Level:
    area: wp.array(dtype=wp.float64)
    offsets: wp.array(dtype=wp.int32)
    column: wp.array(dtype=wp.int32)
    edge: wp.array(dtype=wp.int32)
    weight: wp.array(dtype=wp.float64)
    inverse: wp.array(dtype=wp.float64)
    rhs: wp.array(dtype=wp.float64)
    x: wp.array(dtype=wp.float64)
    work: wp.array(dtype=wp.float64)


@wp.struct
class _Transfer:
    parent: wp.array(dtype=wp.int32)
    start: wp.array(dtype=wp.int32)
    children: wp.array(dtype=wp.int32)
    first: wp.array(dtype=wp.int32)
    contributors: wp.array(dtype=wp.int32)


@wp.kernel
def _links(fine: Level, coarse: Level, transfer: _Transfer):
    e = wp.tid()
    total = wp.float64(0.0)
    for p in range(transfer.first[e], transfer.first[e + 1]):
        total += fine.weight[transfer.contributors[p]]
    coarse.weight[e] = total


@wp.func
def diagonal(i: int, level: Level):
    total = level.area[i]
    for p in range(level.offsets[i], level.offsets[i + 1]):
        total += level.weight[level.edge[p]]
    return total


@wp.kernel
def _refresh(level: Level):
    i = wp.tid()
    level.inverse[i] = wp.float64(1.0) / diagonal(i, level)


@wp.func
def action(i: int, level: Level, x: wp.array(dtype=wp.float64)):
    xi = x[i]
    total = level.area[i] * xi
    for p in range(level.offsets[i], level.offsets[i + 1]):
        total += level.weight[level.edge[p]] * (xi - x[level.column[p]])
    return total


@wp.kernel
def _product(
    level: Level,
    x: wp.array(dtype=wp.float64),
    ax: wp.array(dtype=wp.float64),
    partial: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    width = reduction_width()
    start = tid / width * _REDUCTION_CHUNK
    total = wp.float64(0.0)
    for i in range(
        start + tid % width, wp.min(start + _REDUCTION_CHUNK, x.shape[0]), width
    ):
        y = action(i, level, x)
        ax[i] = y
        total += x[i] * y
    store_partial(tid, total, partial)


@wp.kernel
def _smooth(level: Level, omega: wp.float64):
    i = wp.tid()
    level.x[i] = omega * level.inverse[i] * level.rhs[i]


@wp.kernel
def _restrict(fine: Level, coarse: Level, transfer: _Transfer):
    # One gather per aggregate, including across split faces. No scatter
    # atomics or dependence on the order in which CUDA blocks complete.
    j = wp.tid()
    total = wp.float64(0.0)
    for p in range(transfer.start[j], transfer.start[j + 1]):
        i = transfer.children[p]
        total += fine.rhs[i] - action(i, fine, fine.x)
    coarse.rhs[j] = total


@wp.kernel
def _prolong(fine: Level, coarse: Level, transfer: _Transfer):
    i = wp.tid()
    fine.work[i] = fine.x[i] + coarse.x[transfer.parent[i]]


@wp.kernel
def _post(level: Level, omega: wp.float64):
    i = wp.tid()
    residual = level.rhs[i] - action(i, level, level.work)
    level.x[i] = level.work[i] + omega * level.inverse[i] * residual


def _offsets(rows, n):
    return np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]


class LeafCycle:
    """Static maps and contiguous per-field storage for a truncated cycle."""

    def __init__(self, grid, ids, faces, device, max_levels=3):
        def indices(a):
            return wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=device)

        self.levels, self.transfers = [], []
        row = np.full(grid.n, -1, np.int32)
        row[ids] = np.arange(ids.size)
        self.row, self.ids, self.faces = indices(row), indices(ids), indices(faces)
        a, b = row[grid.left[faces]], row[grid.right[faces]]
        area = grid.areas[ids]
        xy = grid.centres[ids]
        widths = grid.widths[ids]
        origin = (xy - 0.5 * widths).min(axis=0)
        counts = []
        while True:
            level = Level()
            counts.append((area.size, a.size))
            self.levels.append(level)
            # Each physical face contributes to two adjacency lists.
            rows = np.r_[a, b]
            order = np.argsort(rows, kind="stable")
            level.area = wp.array(area, dtype=wp.float64, device=device)
            level.offsets = indices(_offsets(rows, area.size))
            level.column = indices(np.r_[b, a][order])
            level.edge = indices(order % max(1, a.size))
            if len(counts) == max_levels or area.size <= 4 or not a.size:
                break
            # Keep different resolutions separate when binning. The graph,
            # not the bin geometry, determines all coarse couplings.
            bins = np.floor((xy - origin) / (2 * widths))
            _, first, parent = np.unique(
                np.c_[widths, bins], axis=0, return_index=True, return_inverse=True
            )
            parent = parent.ravel()
            n = first.size
            if n == area.size:
                break
            transfer = _Transfer()
            self.transfers.append(transfer)
            transfer.parent = indices(parent)
            transfer.start = indices(_offsets(parent, n))
            transfer.children = indices(np.argsort(parent, kind="stable"))
            u, v = parent[a], parent[b]
            keep = np.flatnonzero(u != v)
            keys = np.minimum(u, v)[keep] * n + np.maximum(u, v)[keep]
            pairs, which = np.unique(keys, return_inverse=True)
            transfer.first = indices(_offsets(which, pairs.size))
            transfer.contributors = indices(keep[np.argsort(which, kind="stable")])
            a, b = np.divmod(pairs, n)
            area = np.bincount(parent, weights=area)
            xy, widths = xy[first], 2 * widths[first]

        self.buffers = []
        for field in ("weight", "inverse", "rhs", "x", "work"):
            sizes = [edges if field == "weight" else nodes for nodes, edges in counts]
            storage = wp.empty(sum(sizes), dtype=wp.float64, device=device)
            self.buffers.append(storage)
            offset = 0
            for level, size in zip(self.levels, sizes):
                # Warp does not support zero-length slices.
                view = (
                    storage[offset : offset + size]
                    if size
                    else wp.empty(0, dtype=wp.float64, device=device)
                )
                setattr(level, field, view)
                offset += size

    def refresh(self, launch):
        for j, transfer in enumerate(self.transfers):
            fine, coarse = self.levels[j : j + 2]
            if coarse.weight.size:
                launch(_links, fine, coarse, transfer, dim=coarse.weight.size)
            launch(_refresh, coarse, dim=coarse.x.size)

    def apply(self, launch):
        omega = 2.0 / 3.0
        for j, transfer in enumerate(self.transfers):
            fine, coarse = self.levels[j : j + 2]
            launch(_smooth, fine, omega, dim=fine.x.size)
            launch(_restrict, fine, coarse, transfer, dim=coarse.x.size)
        last = self.levels[-1]
        launch(_smooth, last, 1.0, dim=last.x.size)
        for j in reversed(range(len(self.transfers))):
            fine, coarse = self.levels[j : j + 2]
            launch(_prolong, fine, coarse, self.transfers[j], dim=fine.x.size)
            launch(_post, fine, omega, dim=fine.x.size)


class LeafPressure(PressurePCG):
    def __init__(self, grid, mask, device, preconditioner="packed"):
        ids = np.flatnonzero(mask)
        faces = np.flatnonzero(mask[grid.left] & mask[grid.right])
        levels = 3 if preconditioner == "packed" else 1
        super().__init__(LeafCycle(grid, ids, faces, device, levels), device)
        # Here r is a volume. A depth tolerance for metre-scale cells
        # would permit much larger depth errors on sub-metre leaves.
        self.absolute_sq *= min(1.0, float(grid.areas[ids].min())) ** 2
        self.face_ids = faces
        self._commands = {}

    def launch(self, kernel, *args, dim=None, block_dim=256):
        dim = self.count if dim is None else dim
        if not dim:
            return
        if self.device.is_capturing:
            wp.launch(
                kernel, dim=dim, inputs=args, device=self.device, block_dim=block_dim
            )
            return
        key = (kernel, dim, block_dim, *args)
        if key not in self._commands:
            self._commands[key] = wp.launch(
                kernel,
                dim=dim,
                inputs=args,
                device=self.device,
                record_cmd=True,
                block_dim=block_dim,
            )
        self._commands[key].launch()

    def precondition(self):
        self.mg.apply(self.launch)

    def product(self):
        self.reduce(_product, self.level, self.p, self.ap, output=self.denominator)

    def pcg(self):
        self.mg.refresh(self.launch)
        wp.capture_while(self.again, while_body=self.iteration)

    def preload(self):
        for module in (__name__, PressurePCG.__module__, WarpVectorOps.__module__):
            wp.load_module(module=module, device=self.device)
