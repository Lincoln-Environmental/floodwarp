# SPDX-License-Identifier: AGPL-3.0-or-later
"""Balanced block and quadtree geometry adapted from DarcyWarp adc58dd."""

import copy
import itertools
from collections import defaultdict

import numpy as np

from .refinement import _check_extent, _FeatureMapping, _unit_edges


def as_local_grid(plan):
    """Expose a DIS, block or quadtree plan as east/north faces, in input order.

    DIS leaf i corresponds to row * nx + column (north-first). Use the same
    returned object for coupled models to avoid building an overlap map.
    Existing leaf plans, including DarcyWarp plans, pass through unchanged.
    """
    if hasattr(plan, "delr") and hasattr(plan, "delc"):
        return _RectilinearCells(plan)
    if all(hasattr(plan, key) for key in ("n", "centres", "widths", "areas", "left", "right", "axis", "span")):
        return plan
    raise TypeError("Expected a rectilinear, block or quadtree grid")


class _RectilinearCells(_FeatureMapping):
    """A flat view of a DIS plan for local solvers. No raster remapping."""

    method = "rectilinear"

    def __init__(self, plan):
        self.plan = plan
        self.extent = plan.extent
        self.n = plan.nx * plan.ny
        ids = np.arange(self.n).reshape(plan.ny, plan.nx)
        x, y = np.meshgrid(plan.x_centres, plan.y_centres)
        self.centres = np.column_stack((x.ravel(), y.ravel()))
        self.widths = np.column_stack((np.tile(plan.delr, plan.ny), np.repeat(plan.delc, plan.nx)))
        self.areas = self.widths.prod(axis=1)
        self.level = np.zeros(self.n, dtype=int)
        # DIS row numbers increase southwards. Flux orientation is positive north.
        self.left = np.r_[ids[:, :-1].ravel(), ids[1:].ravel()]
        self.right = np.r_[ids[:, 1:].ravel(), ids[:-1].ravel()]
        self.axis = np.zeros(self.left.size, dtype=int)
        self.axis[ids[:, :-1].size:] = 1
        self.span = self.widths[self.left, 1-self.axis]
        self._sides = {"west": ids[:, 0], "east": ids[:, -1], "south": ids[-1], "north": ids[0]}
        for a in (self.centres, self.widths, self.areas, self.level, self.left, self.right,
                  self.axis, self.span, *self._sides.values()):
            a.setflags(write=False)

    @property
    def cell_areas(self):
        return self.areas

    @property
    def solver_kwargs(self):
        return {"grid": self}

    def boundary_cells(self, side):
        if side not in self._sides:
            raise ValueError("Expected west, east, south or north")
        return self._sides[side]

    def boundary_spans(self, side):
        return self.widths[self.boundary_cells(side), int(side in ("west", "east"))]

    def world_to_cell(self, x, y):
        row, col = self.plan.world_to_cell(x, y)
        return row*self.plan.nx + col

    def cell_to_world(self, cell):
        return self.plan.cell_to_world(*np.divmod(cell, self.plan.nx))

    def intersect_line(self, line):
        return [(row*self.plan.nx+col, start, end)
                for row, col, start, end in self.plan.intersect_line(line)]

    def intersect_polygon(self, polygon):
        rows, cols, areas = self.plan.intersect_polygon(polygon)
        return rows*self.plan.nx+cols, areas

    def summary(self, *, layers=1, bytes_per_cell=None):
        return self.plan.summary(layers=layers, bytes_per_cell=bytes_per_cell)

    def remap(self, values, *, source, extensive=False):
        # DIS-to-DIS transfers need no spatial index or geometry dependencies.
        if hasattr(getattr(source, "plan", source), "delr"):
            from .refinement import RectilinearGrid

            target = self.plan
            if not isinstance(target, RectilinearGrid):
                target = RectilinearGrid(delr=target.delr, delc=target.delc,
                                         x_origin=self.extent[0], y_origin=self.extent[1])
            mapped = target.remap(values, source=source, extensive=extensive)
            return mapped.reshape(*mapped.shape[:-2], self.n)
        return _remap_rectangles(values, source, self, extensive)


def _boxes(grid):
    """Unit-extent boxes in field order, preserving common integer vertices."""
    import shapely as sh

    grid = getattr(grid, "plan", grid)
    if hasattr(grid, "delr"):
        x, y = _unit_edges(grid.delr), _unit_edges(grid.delc[::-1])[::-1]
        return sh.box(x[:-1], y[1:, None], x[1:], y[:-1, None]).ravel()
    data = np.asarray(grid._leaves)
    high = data[:, :2]+data[:, 2:]
    # A restricted mesh retains its parent's extent. DarcyWarp meshes
    # have no mask and derive the same tick counts from their outer cells.
    ticks = getattr(grid, "_ticks", None)
    if ticks is None:
        ticks = high.max(axis=0)
    return sh.box(*(data[:, :2]/ticks).T, *(high/ticks).T)


def _remap_rectangles(values, source, target, extensive):
    """Overlap in local coordinates. Uncovered portions of a target receive zero."""
    import shapely as sh
    from scipy.sparse import csr_matrix

    _check_extent(source, target)
    old, new = source.cell_areas, target.cell_areas
    a = np.asarray(values, dtype=float)
    if a.shape[-old.ndim:] != old.shape or not np.isfinite(a).all():
        raise ValueError("Expected finite source-grid fields")
    if source is target:
        return a.copy()
    # Keep the tree on the leaf side even for very large source rasters.
    leaf, other = (target, source) if hasattr(source, "delr") else (source, target)
    tree = getattr(leaf, "_overlap_tree", None)
    if tree is None:
        tree = sh.STRtree(_boxes(leaf))
        if isinstance(leaf, LocalGrid):
            leaf._overlap_tree = tree
    boxes = _boxes(other)
    a_index, b_index = tree.query(boxes)
    u, v = sh.bounds(boxes)[a_index], sh.bounds(tree.geometries)[b_index]
    lengths = np.minimum(u[:, 2:], v[:, 2:]) - np.maximum(u[:, :2], v[:, :2])
    keep = np.all(lengths > 0., axis=1)
    rows, cols = (b_index, a_index) if other is source else (a_index, b_index)
    bounds = u if (other is source) == extensive else v
    fraction = lengths[keep]/(bounds[keep, 2:] - bounds[keep, :2])
    overlap = csr_matrix((fraction.prod(axis=1), (rows[keep], cols[keep])), shape=(new.size, old.size))
    return (overlap @ a.reshape(-1, old.size).T).T.reshape((*a.shape[:-old.ndim], *new.shape))


def _interfaces(leaves):
    """Match intervals on shared grid lines, using exact integer coordinates."""
    for axis in (0, 1):
        lines = defaultdict(lambda: ([], []))
        for i, cell in enumerate(leaves):
            u, v, w = cell[axis], cell[1 - axis], cell[2]
            lines[u][1].append((v, v + w, i))
            lines[u + w][0].append((v, v + w, i))
        for coord, (a, b) in lines.items():
            if not a or not b:
                continue
            a.sort()
            b.sort()
            i = j = 0
            while i < len(a) and j < len(b):
                lo, hi, left = a[i]
                start, stop, right = b[j]
                u, v = max(lo, start), min(hi, stop)
                if v > u:
                    yield left, right, axis, coord, u, v
                i += int(hi <= stop)
                j += int(stop <= hi)


def _split(leaves, selected, max_cells):
    if len(leaves) + 3 * len(selected) > max_cells:
        raise ValueError("Local refinement exceeds max_cells")
    result = []
    for i, (x, y, w) in enumerate(leaves):
        if i in selected:
            d = w // 2
            result.extend((x + u, y + v, d) for v in (0, d) for u in (0, d))
        else:
            result.append((x, y, w))
    return result


def build_local_grid(builder, *, method, block_size, max_cells):
    """Refine intersected cells or uniform rectangular tiles, then balance faces."""
    if method not in ("quadtree", "blocks"):
        raise ValueError("Expected quadtree or blocks")
    if isinstance(max_cells, bool) or not isinstance(max_cells, (int, np.integer)) or max_cells < 1:
        raise ValueError("Expected positive integer max_cells")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("Expected positive integer block_size")
    west, south, east, north = builder.extent
    nx, ny = (int(np.ceil(v / builder.base_size)) for v in (east - west, north - south))
    if nx * ny > max_cells:
        raise ValueError("Base grid exceeds max_cells")
    dx, dy = (east - west) / nx, (north - south) / ny
    size = max(dx, dy)
    target = min([size] + [h for _, h in builder.features])
    depth = int(np.ceil(np.log2(size / target))) if size <= target * 2**40 else 41
    if depth > 40 or max(nx, ny) * (1 << depth) > 2**52:
        raise ValueError("Target resolution exceeds grid coordinate precision")
    scale = 1 << depth
    unit = np.array([dx, dy]) / scale
    origin = np.array([west, south])
    if np.any(origin + unit == origin) or np.any(np.array([east, north]) - unit == [east, north]):
        raise ValueError("Target resolution exceeds grid coordinate precision")
    leaves = [(i * scale, j * scale, scale) for j in range(ny) for i in range(nx)]
    if builder.features:
        import shapely as sh

        tree = sh.STRtree([g for g, _ in builder.features])
        widths = np.array([h for _, h in builder.features])
        for level in range(depth):
            data = np.asarray(leaves)
            ids = np.flatnonzero(data[:, 2] == scale >> level)
            a = origin + data[ids, :2] * unit
            b = origin + (data[ids, :2] + data[ids, 2:]) * unit
            cells, features = tree.query(sh.box(*a.T, *b.T), predicate="intersects")
            selected = set(ids[cells[widths[features] < size / (1 << level)]])
            if not selected:
                break
            if method == "blocks":
                # Subdivide an entire base tile at once, including edge tiles.
                tile = scale * block_size
                tiles = {(leaves[i][0] // tile, leaves[i][1] // tile) for i in selected}
                selected = {i for i in ids if (leaves[i][0] // tile, leaves[i][1] // tile) in tiles}
            leaves = _split(leaves, selected, max_cells)
        while True:
            selected = set()
            for left, right, *_ in _interfaces(leaves):
                if leaves[left][2] > 2 * leaves[right][2]:
                    selected.add(left)
                if leaves[right][2] > 2 * leaves[left][2]:
                    selected.add(right)
            if not selected:
                break
            if method == "blocks":
                tiles = {(leaves[i][0] // tile, leaves[i][1] // tile) for i in selected}
                selected = {i for i, (x, y, _) in enumerate(leaves) if (x // tile, y // tile) in tiles}
            leaves = _split(leaves, selected, max_cells)
    return LocalGrid(leaves, origin, unit, scale, method)


class LocalGrid(_FeatureMapping):
    """Leaf cells in contiguous parent order. Face normals point east or north."""

    def __init__(self, leaves, origin, unit, scale, method, *, ticks=None, parent_ids=None):
        self.method = method
        self.n = len(leaves)
        self._leaves = leaves
        self._unit = unit
        self._origin = origin
        data = np.asarray(leaves)
        self._scale = scale
        self._ticks = (data[:, :2]+data[:, 2:]).max(axis=0) if ticks is None else ticks
        self._extent = (*origin, *(origin + unit*self._ticks))
        self.parent_ids = np.arange(self.n) if parent_ids is None else parent_ids
        self.parent_ids.setflags(write=False)
        self.level = np.log2(scale / data[:, 2]).astype(int)
        self.widths = data[:, 2:] * unit
        self.centres = origin + (data[:, :2] + 0.5 * data[:, 2:]) * unit
        self.areas = self.widths.prod(axis=1)
        self._edges = np.asarray(list(_interfaces(leaves)), dtype=np.int64).reshape(-1, 6)
        self.left, self.right, self.axis, _, u, v = self._edges.T
        self.span = (v - u) * unit[1 - self.axis]
        self._tree = None
        # Count exposed portions in integer ticks. Removing only one fine
        # neighbour leaves half the coarse face exposed to the exterior.
        self._sides = {}
        for side, axis, owner in (("west", 0, self.right), ("east", 0, self.left),
                                  ("south", 1, self.right), ("north", 1, self.left)):
            exposed = data[:, 2].copy()
            mask = self.axis == axis
            np.subtract.at(exposed, owner[mask], (v-u)[mask])
            ids = np.flatnonzero(exposed)
            span = exposed[ids]*unit[1-axis]
            ids.setflags(write=False)
            span.setflags(write=False)
            self._sides[side] = (ids, span)
        for values in (self.centres, self.widths, self.areas, self.level, self.span,
                       self.left, self.right, self.axis, self._edges):
            values.setflags(write=False)

    @property
    def solver_kwargs(self):
        """Pass this leaf mesh to create_overland_solver without rasterisation."""
        return {"grid": self}

    def boundary_cells(self, side):
        """Leaf IDs on a cardinal exterior side, ordered by leaf ID."""
        if side not in self._sides:
            raise ValueError("Expected west, east, south or north")
        return self._sides[side][0]

    def boundary_spans(self, side):
        """Exposed lengths, including partial faces, in boundary_cells(side) order."""
        if side not in self._sides:
            raise ValueError("Expected west, east, south or north")
        return self._sides[side][1]

    def with_cell_ordered_faces(self):
        """Return a mesh with nearby face records for neighbouring leaf IDs.

        Keep each axis together and sort split faces by the coarser cell.
        Stable sorting preserves the original gather order around every
        cell. Leaf IDs are unchanged. Construct flow and transport from
        the same returned grid since interior face IDs can change.
        """
        grid = copy.copy(self)
        owner = np.where(self.level[self.left] <= self.level[self.right], self.left, self.right)
        order = np.lexsort((owner, self.axis))
        grid._edges = self._edges[order]
        grid.left, grid.right, grid.axis = grid._edges.T[:3]
        grid.span = self.span[order]
        for a in (grid._edges, grid.left, grid.right, grid.axis, grid.span):
            a.setflags(write=False)
        return grid

    def restrict(self, active):
        """Compact an active footprint. Use parent_ids to gather input fields.

        The mask is in this grid's leaf order. An exposed face, including a
        hole, takes the boundary condition for its outward compass direction.
        """
        mask = np.asarray(active)
        if (mask.shape != (self.n,) or mask.dtype.kind not in "biu"
                or not np.isin(mask, (0, 1)).all() or not mask.any()):
            raise ValueError("Expected a nonempty boolean or binary mask in leaf order")
        ids = np.flatnonzero(mask)
        return LocalGrid([self._leaves[i] for i in ids], self._origin, self._unit,
                         self._scale, self.method, ticks=self._ticks, parent_ids=ids)

    @property
    def cell_areas(self):
        return self.areas

    @property
    def extent(self):
        return self._extent

    def summary(self, *, layers=1, bytes_per_cell=None):
        """Report model size and optional measured memory estimate."""
        if not isinstance(layers, (int, np.integer)) or layers <= 0:
            raise ValueError("Expected a positive layer count")
        counts = {
            "cells": layers * self.n,
            "levels": int(self.level.max()) + 1,
            "horizontal_faces": layers * len(self.left),
            "max_aspect_ratio": float(np.max(self.widths.max(axis=1) / self.widths.min(axis=1))),
        }
        if bytes_per_cell is not None:
            if not np.isfinite(bytes_per_cell) or bytes_per_cell <= 0:
                raise ValueError("Expected positive bytes per cell")
            counts["estimated_bytes"] = int(np.ceil(counts["cells"] * bytes_per_cell))
        return counts

    def cell_to_world(self, cell):
        """Return the centre coordinates of a leaf or an array of leaves."""
        ids = np.asarray(cell)
        if ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= self.n)):
            raise ValueError("Invalid leaf ID")
        return self.centres[ids, 0], self.centres[ids, 1]

    def intersect_polygon(self, polygon):
        """Return leaf IDs and positive overlap areas."""
        import shapely as sh

        tree = self._spatial_index()
        ids = np.sort(tree.query(polygon))
        areas = sh.area(sh.intersection(tree.geometries[ids], polygon))
        keep = areas > 0
        return ids[keep], areas[keep]

    def remap(self, values, *, source, extensive=False):
        """Area-average a field or redistribute cell totals by overlap."""
        return _remap_rectangles(values, source, self, extensive)

    def _spatial_index(self):
        if self._tree is None:
            import shapely as sh

            data = np.asarray(self._leaves)
            lo = self._origin + data[:, :2] * self._unit
            hi = self._origin + (data[:, :2] + data[:, 2:]) * self._unit
            self._tree = sh.STRtree(sh.box(*lo.T, *hi.T))
        return self._tree

    def world_to_cell(self, x, y):
        """Locate a point with the same east/south tie rule as structured DIS."""
        from shapely import Point

        cell = self._locate(Point(x, y))
        if cell is None:
            raise ValueError("Point outside active grid extent")
        return cell

    def _locate(self, point):
        x, y = point.x, point.y
        ids = self._spatial_index().query(point, predicate="intersects")
        if not len(ids):
            return None
        if len(ids) == 1:
            return int(ids[0])

        # At a hanging node, comparing cell centres or sizes can select
        # the wrong side. Test each candidate's actual half-open bounds.
        def priority(i):
            _, south, east, _ = self._tree.geometries[i].bounds
            return x < east, y > south

        return int(max(ids, key=priority))

    def intersect_line(self, line):
        """Ordered (leaf, start, end) chainages, counting shared edges once."""
        from shapely import LineString

        tree = self._spatial_index()
        coords = np.asarray(getattr(line, "coords", line), dtype=float)
        if coords.ndim != 2 or len(coords) < 2 or coords.shape[1] < 2 or not np.isfinite(coords).all():
            raise ValueError("Invalid polyline")
        result = []
        offset = 0.0
        for a, b in itertools.pairwise(coords):
            segment = LineString([a[:2], b[:2]])
            cuts = set()
            for i in tree.query(segment, predicate="intersects"):
                part = segment.intersection(tree.geometries[i])
                if part.length > 0:
                    cuts.update(segment.project(p) for p in part.boundary.geoms)
            cuts = sorted(cuts)
            for start, end in itertools.pairwise(cuts):
                if end - start <= segment.length * 1e-14:
                    continue
                point = segment.interpolate(0.5 * (start + end))
                i = self._locate(point)
                if i is None:
                    continue  # Chainage spans an inactive gap.
                lo, hi = offset + start, offset + end
                if (
                    result
                    and result[-1][0] == i
                    and np.isclose(result[-1][2], lo, rtol=1e-14, atol=1e-12)
                ):
                    lo = result.pop()[1]
                result.append((i, lo, hi))
            offset += segment.length
        return result

    def disv(self):
        """Return FloPy DISV keyword data with all hanging vertices included."""
        points = [{(x, y), (x + w, y), (x + w, y + w), (x, y + w)} for x, y, w in self._leaves]
        for left, right, axis, c, u, v in self._edges:
            shared = {(c, u), (c, v)} if axis == 0 else {(u, c), (v, c)}
            points[left].update(shared)
            points[right].update(shared)
        vertices = {}
        cells = []
        for i, ring in enumerate(points):
            x, y, w = self._leaves[i]
            ordered = sorted(ring, key=lambda p: -np.arctan2(p[1] - y - w / 2, p[0] - x - w / 2))
            indices = [vertices.setdefault(p, len(vertices)) for p in ordered]
            cells.append((i, *self.centres[i], len(indices), *indices))
        return {
            "ncpl": self.n,
            "nvert": len(vertices),
            "cell2d": cells,
            "vertices": [(i, *(self._origin + self._unit * p)) for p, i in vertices.items()],
        }
