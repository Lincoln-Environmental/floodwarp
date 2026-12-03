"""Reuse the pinned FloodFM workflow with bounded native-grid temporaries.

Complete float bands evaluate its identical sum/count reduction without NaN
workspaces. Other reductions, extraction and recovery use the dependency APIs.
"""

from functools import partial
from types import FunctionType
from weakref import WeakValueDictionary
import numpy as np

DEFAULT_NATIVE_TEMPORARY_CELLS = 1_000_000


def aggregate_band(*, native, native_bounds, x_edges, y_edges, method):
    """Retain the exact reduction order while avoiding work on absent NaNs."""
    from floodfm_terrain.prep.terrain import aggregate_native_to_grid

    rows, columns = len(y_edges) - 1, len(x_edges) - 1
    factor = native.shape[0] // rows if rows > 0 else 0
    if (
        method == 'mean'
        and factor >= 1
        and native.shape == (rows * factor, columns * factor)
        and type(native) is np.ndarray
        and native.dtype in (np.dtype('float32'), np.dtype('float64'))
        and native.flags.c_contiguous
        and np.isfinite(native).all()
    ):
        # nanmean uses this same sum and intp-array division after copying
        # the input and replacing NaNs with zero. No replacement is needed
        # here, and each count is exactly factor**2. Keep array division to
        # preserve NumPy's dtype dispatch and rounding, including float32.
        with np.errstate(over='ignore', invalid='ignore'):
            totals = np.sum(native.reshape(rows, factor, columns, factor), axis=(1, 3))
            counts = np.full((rows, columns), factor * factor, dtype=np.intp)
            np.divide(totals, counts, out=totals, casting='unsafe')
        return np.asarray(totals, dtype=np.float32)
    return aggregate_native_to_grid(
        native=native, native_bounds=native_bounds, x_edges=x_edges, y_edges=y_edges, method=method
    )


def aggregate_bounded(
    *, native, native_bounds, x_edges, y_edges, method='mean', max_native_cells=DEFAULT_NATIVE_TEMPORARY_CELLS
):
    if max_native_cells < 1:
        raise ValueError('Aggregation temporary budget must be positive')
    rows, columns = len(y_edges) - 1, len(x_edges) - 1
    factor = native.shape[0] // rows if rows > 0 else 0
    aligned = factor >= 1 and native.shape == (rows * factor, columns * factor)
    if not aligned or native.size <= max_native_cells:
        return aggregate_band(
            native=native, native_bounds=native_bounds, x_edges=x_edges, y_edges=y_edges, method=method
        )
    band_rows = max(1, max_native_cells // (factor * native.shape[1]))
    result = np.empty((rows, columns), dtype=np.float32)
    left, bottom, right, top = native_bounds
    native_dy = (top - bottom) / native.shape[0]
    for start in range(0, rows, band_rows):
        stop = min(start + band_rows, rows)
        result[start:stop] = aggregate_band(
            native=native[start * factor : stop * factor],
            native_bounds=(left, top - stop * factor * native_dy, right, top - start * factor * native_dy),
            x_edges=x_edges,
            y_edges=y_edges[start : stop + 1],
            method=method,
        )
    return result


def read_netcdf_bounded(*, source, bounds, max_native_cells):
    """Let NetCDFStore decode bounded strips, retaining overlap order and IDs."""
    from floodfm_terrain.store import NetCDFStore, WindowRead

    if max_native_cells < 1:
        raise ValueError('Native read budget must be positive')
    if not isinstance(source, NetCDFStore):
        return source.read_window(bounds)
    left, bottom, right, top = map(float, bounds)
    rows = round((top - bottom) / source.dy)
    cols = round((right - left) / source.resolution_m)
    coordinates = np.concatenate(
        (
            np.asarray((left, right)) / source.resolution_m,
            np.asarray((bottom, top)) / source.dy,
            source.ulx / source.resolution_m,
            source.top / source.dy,
        )
    )
    if not np.allclose(coordinates, np.rint(coordinates), rtol=0.0, atol=1.0e-8):
        # Preserve the original rounding for a nonaligned request/store.
        return source.read_window(bounds)
    if rows * cols <= max_native_cells or min(rows, cols) < 1:
        return source.read_window(bounds)
    band_rows = max(1, max_native_cells // cols)
    result = np.empty((rows, cols), dtype=np.float32)
    used = set()
    for start in range(0, rows, band_rows):
        stop = min(start + band_rows, rows)
        window = source.read_window((left, top - stop * source.dy, right, top - start * source.dy))
        result[start:stop] = window.elevation
        used.update(window.source_ids)
    # Each original tile is reported iff it had any valid pixels in any band;
    # metadata supplies the original global overlap order, including duplicates
    # that lost first-valid-wins arbitration but contained valid source pixels.
    source_ids = tuple(value for value in source.overlap_source_ids(bounds) if value in used)
    return WindowRead(
        elevation=result,
        bounds=(left, bottom, right, top),
        resolution_m=source.resolution_m,
        source_ids=source_ids,
    )


class ReusedWindowStore:
    """Reuse identical live reads without retaining additional terrain arrays."""

    def __init__(self, source, check=None, max_native_cells=DEFAULT_NATIVE_TEMPORARY_CELLS):
        self.source = source
        self.windows = WeakValueDictionary()
        self.check = check
        self.max_native_cells = max_native_cells

    def __getattr__(self, name):
        return getattr(self.source, name)

    def read_window(self, bounds):
        key = tuple(float(value) for value in bounds)
        cached = self.windows.get(key)
        if cached is None:
            cached = read_netcdf_bounded(
                source=self.source, bounds=bounds, max_native_cells=self.max_native_cells
            )
            if self.check is not None:
                self.check(window=cached)
            self.windows[key] = cached
        return cached


def resolve_native_gaps_bounded(
    *, native, active_pixels, factor, bounds, config, max_native_cells=DEFAULT_NATIVE_TEMPORARY_CELLS
):
    """Run the existing gap resolver in bands, retaining its global fill floor."""
    from floodfm_terrain.prep.terrain import _resolve_native_gaps

    if max_native_cells < 1:
        raise ValueError('Native temporary budget must be positive')
    arguments = dict(native=native, active_pixels=active_pixels, factor=factor, bounds=bounds, config=config)
    if (
        native.size <= max_native_cells
        or config.fallback_nc_path is not None
        or config.fallback_lidar_root is not None
    ):
        return _resolve_native_gaps(**arguments)
    native = np.asarray(native, dtype=np.float32)
    band_rows = max(1, max_native_cells // (factor * native.shape[1])) * factor
    active_min = np.inf
    for start in range(0, native.shape[0], band_rows):
        stop = min(start + band_rows, native.shape[0])
        if np.isinf(native[start:stop]).any():
            return _resolve_native_gaps(**arguments)
        values = native[start:stop][active_pixels[start:stop]]
        if not np.isfinite(values).all():
            # Preserve the dependency's error and complete uncovered count.
            return _resolve_native_gaps(**arguments)
        if values.size:
            active_min = min(active_min, float(np.min(values)))
    if not np.isfinite(active_min) or active_min == 0.0:
        # NumPy's signed-zero minimum tie depends on reduction order. Preserve
        # that exceptional case by using the unchanged whole-array routine.
        return _resolve_native_gaps(**arguments)
    result = np.empty_like(native)
    stats = None
    left, bottom, right, top = bounds
    dy = (top - bottom) / native.shape[0]
    for start in range(0, native.shape[0], band_rows):
        stop = min(start + band_rows, native.shape[0])
        band = native[start:stop]
        rows, cols = band.shape[0] // factor, band.shape[1] // factor
        empty_cells = ~np.isfinite(band).reshape(rows, factor, cols, factor).any(axis=(1, 3))
        filled, counts, sources = _resolve_native_gaps(
            native=band,
            active_pixels=active_pixels[start:stop],
            factor=factor,
            bounds=(left, top - stop * dy, right, top - start * dy),
            config=config,
        )
        if sources:
            raise RuntimeError('Unexpected fallback in primary-only native preparation')
        # Every fully missing cell is inactive (the pass above checked active
        # coverage). Its fill is the whole-window active minimum, not the band
        # minimum. All partially covered cells keep the original local means.
        blocks = filled.reshape(rows, factor, cols, factor)
        np.copyto(blocks, np.float32(active_min), where=empty_cells[:, None, :, None])
        result[start:stop] = filled
        if stats is None:
            stats = counts.copy()
        else:
            for name, value in counts.items():
                if isinstance(value, int):
                    stats[name] += value
                elif value != stats[name]:
                    raise RuntimeError('Inconsistent native fill provenance across bands')
    return result, stats, ()


def check_primary_coverage(*, window, model_grid, max_native_cells):
    from floodfm_terrain.prep.terrain import integer_aggregation_factor, TerrainGapError

    if tuple(window.bounds) != tuple(model_grid.bounds):
        raise ValueError('Primary coverage check requires the aligned model window')
    factor = integer_aggregation_factor(window.elevation.shape, model_grid.mask.shape)
    rows = max(1, max_native_cells // (factor * window.elevation.shape[1]))
    missing = 0
    for start in range(0, model_grid.nrow, rows):
        stop = min(start + rows, model_grid.nrow)
        valid = np.isfinite(window.elevation[start * factor : stop * factor]).reshape(
            stop - start, factor, model_grid.ncol, factor
        )
        missing += int(np.count_nonzero(~valid & model_grid.mask[start:stop, None, :, None]))
    if missing:
        raise TerrainGapError(
            f'{missing} native pixels beneath active model cells have no primary terrain; '
            'native channel recovery requires complete LiDAR coverage. Fallback is disabled.'
        )


def prepare_terrain_bounded(
    *, model_grid, config, max_native_cells=DEFAULT_NATIVE_TEMPORARY_CELLS, require_primary_coverage=False
):
    """Run the original preparation function with local allocation adapters."""
    from floodfm_terrain.prep import terrain

    if max_native_cells < 1:
        raise ValueError('Native temporary budget must be positive')
    opened = []

    def open_store(config, *, fallback=False):
        check = (
            partial(check_primary_coverage, model_grid=model_grid, max_native_cells=max_native_cells)
            if require_primary_coverage and not fallback
            else None
        )
        store = ReusedWindowStore(
            terrain.open_terrain_store(config, fallback=fallback),
            check=check,
            max_native_cells=max_native_cells,
        )
        opened.append(store)
        return store

    original = terrain.prepare_terrain
    namespace = dict(original.__globals__)
    namespace['open_terrain_store'] = open_store
    namespace['aggregate_native_to_grid'] = partial(aggregate_bounded, max_native_cells=max_native_cells)
    namespace['_resolve_native_gaps'] = partial(
        resolve_native_gaps_bounded, max_native_cells=max_native_cells
    )
    function = FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
    function.__kwdefaults__ = original.__kwdefaults__
    try:
        return function(model_grid=model_grid, config=config)
    finally:
        for store in opened:
            close = getattr(store.source, 'close', None)
            if close is not None:
                close()
