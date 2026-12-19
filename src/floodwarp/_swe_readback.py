"""Independent host snapshots and bounded FP64 raster water accounting."""
import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


def snapshot(array):
    # Warp exposes CPU storage by reference. CUDA .numpy() already owns
    # independent host storage.
    values = array.numpy()
    return values.copy() if array.device.is_cpu else values


@wp.kernel
def _first(source: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = source[i][0]


@wp.kernel
def _momentum(source: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.vec2d)):
    i = wp.tid()
    out[i] = wp.vec2d(source[i][1], source[i][2])


def first_component(array):
    if array.device.is_cpu:
        return array.numpy()[:, 0].copy()
    out = wp.empty(array.size, dtype=wp.float64, device=array.device)
    wp.launch(_first, dim=array.size, device=array.device, inputs=[array, out])
    return out.numpy()


def momentum(array):
    if array.device.is_cpu:
        pair = array.numpy()[:, 1:]
        # Copy each contiguous (hu, hv) pair as one record. A strided
        # two-column NumPy copy otherwise iterates over individual scalars.
        record = np.dtype((np.void, 2*pair.itemsize))
        return pair.view(record).copy().view(pair.dtype)
    out = wp.empty(array.size, dtype=wp.vec2d, device=array.device)
    wp.launch(_momentum, dim=array.size, device=array.device, inputs=[array, out])
    return out.numpy()


@wp.kernel
def _budget(q: wp.array(dtype=wp.vec3d), rain: wp.array(dtype=wp.float64),
            soil: wp.array(dtype=wp.float64), incoming: wp.array(dtype=wp.float64),
            outgoing: wp.array(dtype=wp.float64), evaporation: wp.array(dtype=wp.float64),
            has_evaporation: int, metrics: wp.array(dtype=wp.vec3d), nx: int,
            lanes: int, partial: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    r, f, h = wp.float64(0.), wp.float64(0.), wp.float64(0.)
    a, b, e = wp.float64(0.), wp.float64(0.), wp.float64(0.)
    for j in range(i, q.shape[0], lanes*partial.shape[0]):
        area = wp.float64(1.)
        if metrics.shape[0] > 0:
            area = metrics[j % nx][0]*metrics[nx+j//nx][0]
        r += rain[j]*area
        f += soil[j]*area
        h += q[j][0]*area
        # Boundary ledgers are already volumes on either grid.
        a += incoming[j]
        b += outgoing[j]
        if has_evaporation != 0:
            e += evaporation[j]*area
    if lanes > 1:
        r = wp.tile_sum(wp.tile(r))[0]
        f = wp.tile_sum(wp.tile(f))[0]
        h = wp.tile_sum(wp.tile(h))[0]
        a = wp.tile_sum(wp.tile(a))[0]
        b = wp.tile_sum(wp.tile(b))[0]
        e = wp.tile_sum(wp.tile(e))[0]
    if i % lanes == 0:
        row = i//lanes
        partial[row, 0] = r
        partial[row, 1] = f
        partial[row, 2] = h
        partial[row, 3] = a
        partial[row, 4] = b
        partial[row, 5] = e


def raster_totals(solver):
    """One bounded readback, with deterministic block order and no atomics."""
    device = solver.device
    lanes = 128 if device.is_cuda else 1
    rows = min(1024, (solver.q.size + lanes - 1)//lanes)
    partial = wp.empty((rows, 6), dtype=wp.float64, device=device)
    f = solver._fields
    wp.launch(_budget, dim=rows*lanes, block_dim=lanes, device=device, inputs=[
        solver.q, f["rain_sum"], f["soil"], f["inflow"], f["outflow"],
        f.get("evaporation_sum", f["rain_sum"]), int(solver.surface_evaporation),
        solver._metrics, solver.nx, lanes, partial])
    # Sum contiguous host vectors so NumPy uses pairwise reduction.
    totals = np.ascontiguousarray(partial.numpy().T).sum(axis=1)
    if not solver._metrics.size:
        totals[[0, 1, 2, 5]] = totals[[0, 1, 2, 5]] * solver.dx * solver.dy
    return tuple(map(float, totals))
