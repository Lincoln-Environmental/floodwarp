# SPDX-License-Identifier: AGPL-3.0-or-later
"""Horizontal DIS geometry and grading adapted from DarcyWarp dev cbb5183.
Grid methods use north-first fields. Solvers use south-first fields.
"""

import heapq
import itertools
import warnings

import numpy as np


def spacing(value, count, name):
    """Own an axis, retaining the scalar fast path for constant spacing."""
    a = np.asarray(value, dtype=np.float64)
    if a.shape not in ((), (count,)) or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must be finite and > 0, scalar or length {count}")
    if a.ndim == 0 or np.all(a == a[0]):
        return float(a.flat[0])
    return np.frombuffer(a.tobytes(), dtype=np.float64)


def cell_area(dx, dy, shape, dtype=np.float64):
    """Scalar or (ny,nx) plan area, including grids with only one refined axis."""
    if np.ndim(dx) == np.ndim(dy) == 0:
        return dtype(dx) * dtype(dy)
    return np.broadcast_to(
        np.asarray(dy, dtype=dtype).reshape(-1, 1) * np.asarray(dx, dtype=dtype), shape[-2:]
    )


def _axis(widths, name):
    a = np.asarray(widths, dtype=float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must contain positive finite widths")
    return np.frombuffer(a.tobytes(), dtype=np.float64)


def _check_extent(source, target):
    a, b = np.asarray(source.extent), np.asarray(target.extent)
    size = np.tile(a[2:]-a[:2], 2)
    tolerance = 4.*np.spacing(np.maximum(abs(a), abs(b))) + 1.e-12*size
    if not np.all(abs(a-b) <= tolerance):
        raise ValueError("Remapping requires the same extent")


def _distances(widths):
    """Keep long rows of fractional cells aligned with their common extent."""
    if np.all(widths == widths[0]):
        return np.arange(widths.size+1, dtype=np.longdouble)*widths[0]
    edges = np.r_[0., np.cumsum(widths, dtype=np.longdouble)]
    edges[-1] = np.sum(widths, dtype=np.longdouble)
    return edges


def _unit_edges(widths):
    """Dimensionless edge positions avoid cancellation at projected map origins."""
    edges = _distances(widths)
    return np.asarray(edges/edges[-1], dtype=np.float64)


def _row_overlap(source, target, extensive):
    """Sparse fractions of the donating or receiving interval, in array order."""
    from scipy.sparse import csr_matrix

    old, new = _unit_edges(source), _unit_edges(target)
    cuts = np.union1d(old, new)
    # Classify by the left edge. A midpoint can round onto the right edge.
    rows, cols = (np.searchsorted(a[1:-1], cuts[:-1], side="right") for a in (new, old))
    divisor = np.diff(old)[cols] if extensive else np.diff(new)[rows]
    return csr_matrix((np.diff(cuts)/divisor, (rows, cols)), shape=(len(target), len(source)))


class _FeatureMapping:
    """Map point and linear stresses to structured cells or local leaves."""

    def well_entries(self, wells):
        """Map (x,y,layer,volumetric_rate) records, retaining duplicate wells."""
        entries = []
        for x, y, layer, q in wells:
            cell = tuple(map(int, np.atleast_1d(self.world_to_cell(x, y))))
            if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)) or layer < 0 or not np.isfinite(q):
                raise ValueError("Expected a nonnegative layer and a finite rate")
            entries.append(((int(layer), *cell), float(q)))
        return entries

    def line_entries(self, line, *, layer, conductance_per_length, levels):
        """Integrate boundary conductance and sample levels at each midpoint.

        levels(chainage) returns (elevation,) for DRN, (stage, bottom) for
        RIV or (external_head,) for a linear GHB. Sum coincident linear
        boundary conductances and their head-weighted rates when rasterising.
        """
        if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)) or layer < 0:
            raise ValueError("Expected a nonnegative layer")
        if not np.isfinite(conductance_per_length) or conductance_per_length < 0:
            raise ValueError("Expected finite nonnegative conductance per length")
        return [
            ((layer, *cell), (b - a) * conductance_per_length, *levels(0.5 * (a + b)))
            for *cell, a, b in self.intersect_line(line)
        ]


class RectilinearGrid(_FeatureMapping):
    """Axis-aligned MODFLOW grid in projected units, row zero at the north.

    x_origin and y_origin are the lower-left coordinates. DELR runs west
    to east and DELC runs north to south. Interior ties belong to the
    eastern/southern cell. Outer edges are included.
    """

    def __init__(self, *, delr, delc, x_origin=0.0, y_origin=0.0):
        self.delr = _axis(delr, "delr")
        self.delc = _axis(delc, "delc")
        self.nx, self.ny = len(self.delr), len(self.delc)
        self.x_edges = np.asarray(float(x_origin)+_distances(self.delr), dtype=float)
        self.y_edges = np.asarray(float(y_origin)+_distances(self.delc[::-1]), dtype=float)[::-1]
        for edges in (self.x_edges, self.y_edges[::-1]):
            if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
                raise ValueError("Unrepresentable grid coordinates")
            edges.setflags(write=False)
        self.y_edges.setflags(write=False)

    @classmethod
    def uniform(cls, *, nx, ny, dx, dy=None, **origin):
        return cls(delr=np.full(nx, dx), delc=np.full(ny, dx if dy is None else dy), **origin)

    @property
    def x_centres(self):
        return self.x_edges[:-1] + self.delr / 2

    @property
    def y_centres(self):
        return self.y_edges[:-1] - self.delc / 2

    @property
    def cell_areas(self):
        return np.outer(self.delc, self.delr)

    @property
    def extent(self):
        return self.x_edges[0], self.y_edges[-1], self.x_edges[-1], self.y_edges[0]

    @property
    def solver_kwargs(self):
        """Native south-first widths. Flip north-first fields with to_native()."""
        return {"nx": self.nx, "ny": self.ny, "dx": self.delr, "dy": self.delc[::-1]}

    def to_native(self, field):
        """Reverse a north-first (..., ny, nx) field for the solver or vice versa."""
        a = np.asarray(field)
        if a.shape[-2:] != (self.ny, self.nx):
            raise ValueError("Expected (..., ny, nx) field")
        return np.ascontiguousarray(a[..., ::-1, :])

    def native_cell(self, x, y):
        """Return south-first zero-based row and column for solver arrays."""
        row, col = self.world_to_cell(x, y)
        return self.ny - 1 - row, col

    def world_to_cell(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        west, south, east, north = self.extent
        if not np.all((west <= x) & (x <= east) & (south <= y) & (y <= north)):
            raise ValueError("Point outside grid extent")
        return (
            self.ny - 1 - np.searchsorted(self.y_edges[-2:0:-1], y, side="left"),
            np.searchsorted(self.x_edges[1:-1], x, side="right"),
        )

    def cell_to_world(self, row, col):
        row, col = np.broadcast_arrays(row, col)
        if row.dtype.kind not in "iu" or col.dtype.kind not in "iu":
            raise ValueError("Expected integer row and column indices")
        if not np.all((row >= 0) & (row < self.ny) & (col >= 0) & (col < self.nx)):
            raise ValueError("Cell outside grid extent")
        return self.x_centres[col], self.y_centres[row]

    def intersect_line(self, line):
        """Ordered (row, column, start distance, end distance) along one polyline.

        Clipping retains chainage measured from the original upstream end.
        Merge consecutive pieces only. A return visit is a separate reach.
        """
        xy = np.asarray(getattr(line, "coords", line), dtype=float)
        if xy.ndim != 2 or len(xy) < 2 or xy.shape[1] < 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite polyline coordinates")
        xy = xy[:, :2]
        pieces = []
        offset = 0.0
        x0, y0, x1, y1 = self.extent
        for a, b in itertools.pairwise(xy):
            delta = b - a
            length = np.hypot(*delta)
            if not length:
                continue
            cuts = [[0.0, 1.0]]
            for k, edges in enumerate((self.x_edges, self.y_edges[::-1])):
                if delta[k]:
                    lo, hi = sorted((a[k], b[k]))
                    crossing = edges[edges.searchsorted(lo, "right") : edges.searchsorted(hi)]
                    cuts.append((crossing - a[k]) / delta[k])
            t = np.unique(np.concatenate(cuts))
            mid = a + (0.5 * (t[:-1] + t[1:]))[:, None] * delta
            inside = (
                (mid[:, 0] >= x0)
                & (mid[:, 0] <= x1)
                & (mid[:, 1] >= y0)
                & (mid[:, 1] <= y1)
                & (np.diff(t) > 1e-14)
            )
            rows, cols = self.world_to_cell(*mid[inside].T)
            for row, col, lo, hi in zip(rows, cols, t[:-1][inside], t[1:][inside], strict=True):
                start, end = offset + lo * length, offset + hi * length
                if (
                    pieces
                    and pieces[-1][:2] == (row, col)
                    and np.isclose(pieces[-1][3], start, rtol=1e-14, atol=1e-12)
                ):
                    start = pieces.pop()[2]
                pieces.append((int(row), int(col), float(start), float(end)))
            offset += length
        return pieces

    def intersect_polygon(self, polygon):
        """Return rows, columns and intersection areas for positive-area cells."""
        import shapely as sh

        west, south, east, north = polygon.bounds
        j = np.flatnonzero((self.y_edges[1:] < north) & (self.y_edges[:-1] > south))
        i = np.flatnonzero((self.x_edges[1:] > west) & (self.x_edges[:-1] < east))
        rows, cols = (a.ravel() for a in np.meshgrid(j, i, indexing="ij"))
        cells = sh.box(
            self.x_edges[cols], self.y_edges[rows + 1], self.x_edges[cols + 1], self.y_edges[rows]
        )
        areas = sh.area(sh.intersection(cells, polygon))
        keep = areas > 0
        return rows[keep], cols[keep], areas[keep]

    def remap(self, values, *, source, extensive=False):
        """Conservative horizontal overlap map for finite grid-aligned fields.

        Average intensive values such as recharge depth. Distribute extensive
        cell totals by overlap fraction. Re-locate point/line stresses instead.
        """
        if hasattr(source, "plan") and hasattr(source.plan, "delr"):
            array = np.asarray(values)
            if array.shape[-1:] != (source.n,):
                raise ValueError("Expected flat DIS fields")
            source = source.plan
            values = array.reshape(*array.shape[:-1], source.ny, source.nx)
        if hasattr(source, "_spatial_index"):
            from .local_refinement import _remap_rectangles

            return _remap_rectangles(values, source, self, extensive)
        if not isinstance(source, RectilinearGrid):
            # Accept the same public DIS geometry from the other two packages.
            try:
                source = RectilinearGrid(delr=source.delr, delc=source.delc,
                                         x_origin=source.x_edges[0], y_origin=source.y_edges[-1])
            except AttributeError as error:
                raise TypeError("Expected a RectilinearGrid source") from error
        a = np.asarray(values, dtype=float)
        if a.shape[-2:] != (source.ny, source.nx) or not np.all(np.isfinite(a)):
            raise ValueError("Expected finite source-grid fields")
        _check_extent(source, self)
        x = _row_overlap(source.delr, self.delr, extensive)
        y = _row_overlap(source.delc, self.delc, extensive)
        out = np.empty((*a.shape[:-2], self.ny, self.nx))
        for layer, result in zip(a.reshape(-1, source.ny, source.nx), out.reshape(-1, self.ny, self.nx)):
            result[:] = (x @ (y @ layer).T).T
        return out

    def summary(self, *, layers=1, bytes_per_cell=None):
        """Count physical cells. Optional byte estimate uses a caller's measured cost."""
        if not isinstance(layers, (int, np.integer)) or layers <= 0:
            raise ValueError("Expected a positive layer count")
        n = layers * self.nx * self.ny
        result = {
            "nx": self.nx,
            "ny": self.ny,
            "cells": n,
            "max_aspect_ratio": float(
                max(self.delr.max() / self.delc.min(), self.delc.max() / self.delr.min())
            ),
        }
        if bytes_per_cell is not None:
            if not np.isfinite(bytes_per_cell) or bytes_per_cell <= 0:
                raise ValueError("Expected positive bytes per cell")
            result["estimated_bytes"] = int(np.ceil(n * bytes_per_cell))
        return result


def axis_edges(width, count):
    """Local face coordinates. Retain uniform multiplication for existing receipts."""
    if np.ndim(width) == 0:
        return np.arange(count + 1, dtype=float) * width
    return np.r_[0., np.cumsum(width)]


def _envelope(length, base, intervals, slope):
    """Piecewise-linear largest slope-limited width below all target intervals."""
    events = [(0.0, length, base)]
    for a, b, h in intervals:
        # One extra target width on each side bounds every cell touching the feature.
        events.append((max(0.0, a - h), min(length, b + h), h))
    events.sort(reverse=True)
    x = np.unique([v for a, b, _ in events for v in (a, b)])
    active = []
    limits = []
    for start in x[:-1]:
        while events and events[-1][0] <= start:
            a, b, h = events.pop()
            heapq.heappush(active, (h, b))
        while active[0][1] <= start:
            heapq.heappop(active)
        limits.append(active[0][0])

    heights = np.minimum([base, *limits], [*limits, base])
    for j, dx in enumerate(np.diff(x)):
        heights[j + 1] = min(heights[j + 1], heights[j] + slope * dx)
    for j in reversed(range(len(limits))):
        heights[j] = min(heights[j], heights[j + 1] + slope * (x[j + 1] - x[j]))

    # Between knots, two expanding cones meet each other or the local cap.
    points = [(0.0, heights[0])]
    for a, b, left, right, cap in zip(x[:-1], x[1:], heights[:-1], heights[1:], limits, strict=True):
        peak = min(cap, 0.5 * (left + right + slope * (b - a)))
        for pos in (a + (peak - left) / slope, b - (peak - right) / slope):
            if points[-1][0] + length * 1e-14 < pos < b - length * 1e-14:
                points.append((pos, peak))
        points.append((b, right))
    return np.asarray(points).T


def _axis_edges(start, stop, base, requests, growth, anchor, max_cells):
    """Equidistribute the integral of 1/target_width analytically.

    In the new coordinate u, d(log(width))/du is the physical slope.
    Bounding that slope by log(growth) bounds adjacent equal-step cells.
    """
    length = stop - start
    intervals = [(a - start, b - start, h) for a, b, h in requests]
    if growth == 1:
        base = min([base] + [h for _, _, h in intervals])
        intervals = []
    if max_cells is not None and length / base > max_cells:
        raise ValueError(f"Base axis exceeds cell limit {max_cells}")
    if not intervals:
        return np.linspace(start, stop, int(np.ceil(length / base)) + 1)

    x, h = _envelope(length, base, intervals, np.log(growth))
    slope = np.diff(h) / np.diff(x)

    def integral(dx, idx):
        result = np.asarray(dx / h[:-1][idx]).copy()
        return np.divide(np.log1p(slope[idx] * result), slope[idx], out=result, where=slope[idx] != 0)

    u = np.r_[0.0, np.cumsum(integral(np.diff(x), slice(None)))]

    if max_cells is not None and u[-1] > max_cells:
        raise ValueError(f"Refined axis exceeds cell limit {max_cells}")

    def widths(nodes):
        k = np.clip(u.searchsorted(nodes, side="right") - 1, 0, len(x) - 2)
        du = nodes - u[k]
        s = slope[k]
        coords = x[k] + h[k] * np.divide(np.expm1(s * du), s, out=du.copy(), where=s != 0)
        coords[[0, -1]] = [0.0, length]
        return coords + start

    if anchor is not None:
        # Prefer an exactly centred finest well when both end strips fit.
        p = anchor - start
        k = min(x.searchsorted(p, side="right") - 1, len(x) - 2)
        centre = u[k] + integral(p - x[k], k)
        left, right = centre - 0.5, centre + 0.5
        if left > 0 and right < u[-1]:
            trial = widths(
                np.r_[
                    np.linspace(0, left, int(np.ceil(left)) + 1),
                    np.linspace(right, u[-1], int(np.ceil(u[-1] - right)) + 1),
                ]
            )
            d = np.diff(trial)
            if np.all(np.maximum(d[1:], d[:-1]) <= growth * np.minimum(d[1:], d[:-1]) * (1 + 1e-10)):
                return trial
    return widths(np.linspace(0.0, u[-1], int(np.ceil(u[-1])) + 1))


class GridBuilder:
    """Refine projected point, line or polygon features within (xmin,ymin,xmax,ymax)."""

    def __init__(self, *, extent, base_size):
        self.extent = tuple(map(float, extent))
        west, south, east, north = self.extent
        if not np.isfinite(self.extent).all() or west >= east or south >= north:
            raise ValueError("Expected ordered finite extent")
        self.base_size = float(base_size)
        if not np.isfinite(self.base_size) or self.base_size <= 0:
            raise ValueError("Expected positive base_size")
        self.features = []
        self._anchor = None

    def _add(self, geometry, size, buffer):
        from shapely import box

        if not (
            np.isfinite(size) and 0 < size <= self.base_size and np.isfinite(buffer) and buffer >= 0
        ):
            raise ValueError("Expected 0 < cell_size <= base_size and nonnegative finite buffer")
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("Invalid or empty refinement geometry")
        target = geometry.buffer(buffer) if buffer else geometry
        target = target.intersection(box(*self.extent))
        if not target.is_empty:
            for part in getattr(target, "geoms", [target]):
                self.features.append((part, float(size)))
        return self

    def refine_points(self, points, *, cell_size, radius=0.0):
        """Well coordinates as (x,y) pairs or Shapely points."""
        from shapely import Point

        west, south, east, north = self.extent
        for p in points:
            p = p if isinstance(p, Point) else Point(p)
            self._add(p, cell_size, radius)
            if west <= p.x <= east and south <= p.y <= north:
                key = (cell_size, p.x, p.y)
                if self._anchor is None or key < self._anchor:
                    self._anchor = key
        return self

    def refine_lines(self, lines, *, cell_size, buffer=0.0):
        """Polylines as coordinate sequences or Shapely line geometries."""
        from shapely import LineString

        for line in lines:
            self._add(line if hasattr(line, "geom_type") else LineString(line), cell_size, buffer)
        return self

    def refine_polygons(self, polygons, *, cell_size):
        """Polygons as coordinate rings or Shapely geometries, including holes."""
        from shapely import Polygon

        for polygon in polygons:
            self._add(polygon if hasattr(polygon, "geom_type") else Polygon(polygon), cell_size, 0.0)
        return self

    def build(self, *, method="rectilinear", max_growth_ratio=1.5, max_cells=None, block_size=4):
        """Generate a rectilinear, block or quadtree mesh.

        max_growth_ratio controls DIS grading. Locally refined grids always
        use 2:1 balance. block_size is the tile width in base cells for blocks.
        """
        if max_cells is not None and (isinstance(max_cells, bool) or
                not isinstance(max_cells, (int, np.integer)) or max_cells < 1):
            raise ValueError("Expected positive integer max_cells")
        if method != "rectilinear":
            return self.build_local(
                method=method,
                block_size=block_size,
                max_cells=1_000_000 if max_cells is None else max_cells,
            )
        if not np.isfinite(max_growth_ratio) or max_growth_ratio < 1:
            raise ValueError("max_growth_ratio must be at least one")
        axes = []
        for k in (0, 1):
            requests = [(g.bounds[k], g.bounds[k + 2], size) for g, size in self.features]
            axes.append(
                _axis_edges(
                    self.extent[k],
                    self.extent[k + 2],
                    self.base_size,
                    requests,
                    max_growth_ratio,
                    None if self._anchor is None else self._anchor[k + 1],
                    max_cells if k == 0 or max_cells is None else max_cells // (len(axes[0]) - 1),
                )
            )
        x, y = axes
        grid = RectilinearGrid(delr=np.diff(x), delc=np.diff(y)[::-1], x_origin=x[0], y_origin=y[0])
        cells = grid.nx * grid.ny
        if max_cells is not None and cells > max_cells:
            raise ValueError(f"Refinement would produce {cells} cells per layer (limit {max_cells})")
        coarse = int(np.ceil(np.ptp(x) / self.base_size) * np.ceil(np.ptp(y) / self.base_size))
        if cells > 4 * coarse:
            warnings.warn(
                f"Full rows and columns expand {coarse} to {cells} cells per layer",
                UserWarning,
                stacklevel=2,
            )
        return grid

    def build_local(self, *, method="quadtree", block_size=4, max_cells=1_000_000):
        """Build a 2:1 balanced local grid. Cells have a shared footprint in all layers."""
        from .local_refinement import build_local_grid

        return build_local_grid(self, method=method, block_size=block_size, max_cells=max_cells)
