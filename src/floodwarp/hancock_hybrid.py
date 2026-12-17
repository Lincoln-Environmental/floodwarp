"""Device scheduling and exact zero-momentum film fluxes for compact Hancock."""

import math

import numpy as np
import warp as wp
from floodwarp.grid_metrics import normal_spacing

from floodwarp.fv2_kernels import DIRECTIONAL_CONTROL_SIZE, face_signal
from floodwarp.hancock_tiles import (
    RUN_WIDTH, TILE_AREA, TILE_HEIGHT, TILE_WIDTH, ChannelGrid, HancockTiles,
    TileGrid, run_index, serial_launch,
)


@wp.kernel
def prepare(tiles: TileGrid, runs: ChannelGrid):
    # A full sweep also initializes any padding in the hydraulic work set.
    # A negative tile count selects direct raster indexing without a host read.
    if tiles.count[0] * TILE_AREA >= runs.dense_limit * RUN_WIDTH:
        tiles.count[0] = -1
    runs.counts[0] = 0
    runs.counts[1] = 0


@wp.func
def needs_channel(k: int, q: wp.array(dtype=wp.vec3d), nx: int, dry: wp.float64):
    # An interior face is owned by its east or north cell. A dry owner
    # touching a wet donor must use the full reconstructed face, too.
    return (
        q[k][0] > dry
        or (k % nx != 0 and q[k - 1][0] > dry)
        or (k >= nx and q[k - nx][0] > dry)
    )


@wp.func_native("""
#ifdef __CUDA_ARCH__
    const unsigned int mask = __ballot_sync(0xffffffffu, wet);
    const unsigned int offset = (threadIdx.x & 31u) / width * width;
    return ((mask >> offset) & ((1u << width) - 1u)) != 0;
#else
    return wet;
#endif
""")
def any_in_run(wet: bool, width: int) -> bool:
    """All lanes of the warp participate, including the last padded run."""


@wp.func_native("""
    int* counter = counts.data + (full ? 0 : 1);
#ifdef __CUDA_ARCH__
    // Only the valid run leaders are here. Reserve a contiguous range
    // for the participating leaders on each side of the work list.
    const unsigned int active = __activemask();
    const unsigned int channels = __ballot_sync(active, full);
    const unsigned int peers = full ? channels : active & ~channels;
    const int first = __ffs(peers) - 1;
    const int lane = threadIdx.x & 31;
    int start = 0;
    if (lane == first)
        start = wp::atomic_add(counter, __popc(peers));
    return __shfl_sync(peers, start, first) + __popc(peers & ((1u << lane) - 1u));
#else
    return wp::atomic_add(counter, 1);
#endif
""")
def reserve_run(counts: wp.array(dtype=wp.int32), full: bool) -> int:
    """Reserve one run in the channel or film queue."""


@wp.kernel(grid_stride=False)
def partition(
    q: wp.array(dtype=wp.vec3d),
    dry: wp.float64,
    tiles: TileGrid,
    runs: ChannelGrid,
):
    # The CUDA stride is a multiple of TILE_AREA, so the ballot always
    # sees a full warp. The CPU executes one complete run per iteration.
    nt = tiles.count[0]
    dense = nt < 0
    if dense:
        nt = tiles.tiles.shape[0]
    batch = wp.where(serial_launch(), RUN_WIDTH, 1)
    nx = tiles.width
    for thread in range(wp.tid() * batch, nt * TILE_AREA, tiles.stride * batch):
        slot = thread / TILE_AREA
        tile = slot
        if not dense:
            tile = tiles.tiles[slot]
        col = tile % tiles.columns * TILE_WIDTH + thread % TILE_WIDTH
        row = tile / tiles.columns * TILE_HEIGHT + thread % TILE_AREA / TILE_WIDTH
        k = row * nx + col
        wet = bool(False)
        if row < tiles.height and col < nx:
            if serial_launch():
                for i in range(k, k + wp.min(RUN_WIDTH, nx - col)):
                    if needs_channel(i, q, nx, dry):
                        wet = True
                        break
            else:
                wet = needs_channel(k, q, nx, dry)
        full = any_in_run(wet, RUN_WIDTH)
        if thread % RUN_WIDTH == 0 and row < tiles.height and col < nx:
            dest = reserve_run(runs.counts, full)
            if not full:
                dest = runs.starts.shape[0] - 1 - dest
            runs.starts[dest] = k


@wp.func
def film_contact(ha: wp.float64, hb: wp.float64, rise: wp.float64, g: wp.float64):
    # Both post-source centres are at or below dry_depth. Their slopes
    # and velocities vanish. Hydrostatic cutting can only reduce depth.
    # endpoint_hll_speeds then gives exactly (-c, c), including dry banks.
    zero = wp.float64(0.0)
    left = wp.max(zero, ha - wp.max(zero, rise))
    right = wp.max(zero, hb - wp.max(zero, -rise))
    c = wp.sqrt(g * wp.max(left, right))
    rate = zero
    normal = zero
    half_g = wp.float64(0.5) * g
    if c > zero:
        # Keep the two HLL products and the pressure corrections in their
        # original order, including the rounding of equal stationary states.
        pl = half_g * left * left
        pr = half_g * right * right
        rate = (zero + (-c) * c * (right - left)) / (c - (-c))
        normal = (c * pl - (-c) * pr) / (c - (-c))
    return wp.vec3d(rate, normal, c), half_g * wp.vec2d(left * left, right * right)


@wp.kernel(grid_stride=False)
def film_faces(
    q: wp.array(dtype=wp.vec3d),
    predicted: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    fallback: wp.array(dtype=wp.uint8),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
    fx: wp.array(dtype=wp.vec3d),
    fy: wp.array(dtype=wp.vec3d),
    px: wp.array(dtype=wp.vec2d),
    py: wp.array(dtype=wp.vec2d),
    dx: wp.float64, dy: wp.float64, g: wp.float64, cfl: wp.float64,
    metrics: wp.array(dtype=wp.vec3d),
    runs: ChannelGrid,
):
    if runs.counts[0] >= runs.dense_limit:
        return
    nx = runs.width
    for thread in range(wp.tid(), runs.counts[1] * RUN_WIDTH, runs.stride):
        slot = runs.starts.shape[0] - 1 - thread / RUN_WIDTH
        k = run_index(runs.starts[slot], thread % RUN_WIDTH, nx)
        if k < 0:
            continue
        zero = wp.float64(0.0)
        # Also clear released cells. The full kernels still see these
        # traces at channel edges and at single-sided boundary faces.
        predicted[k] = q[k]
        inverse[k] = zero
        sx[k] = wp.vec4d(zero)
        sy[k] = wp.vec4d(zero)
        fallback[k] = wp.uint8(0)
        if active[k] == 0:
            continue
        h = q[k][0]
        x = zero
        y = zero
        if k % nx != 0 and active[k - 1] != 0:
            w = k + k / nx
            if h == zero and q[k - 1][0] == zero:
                fx[w] = wp.vec3d(zero)
                px[w] = wp.vec2d(zero)
            else:
                face, pressure = film_contact(q[k - 1][0], h, bed[k] - bed[k - 1], g)
                # Contact transport preserves the sign of zero tangential flux.
                fx[w] = wp.vec3d(face[0], face[1], face[0] * zero)
                px[w] = pressure
                x = face[2]
        if k >= nx and active[k - nx] != 0:
            if h == zero and q[k - nx][0] == zero:
                fy[k] = wp.vec3d(zero)
                py[k] = wp.vec2d(zero)
            else:
                face, pressure = film_contact(q[k - nx][0], h, bed[k] - bed[k - nx], g)
                fy[k] = wp.vec3d(face[0], face[0] * zero, face[1])
                py[k] = pressure
                y = face[2]
        if x == zero and y == zero:
            continue
        if metrics.shape[0] != 0:
            # Scale each lane before the warp-wide extremum.
            face_signal(ctrl, x / normal_spacing(metrics, k-1, k, nx, 0, dx), 0, wp.float64(1.0), cfl)
            face_signal(ctrl, y / normal_spacing(metrics, k-nx, k, nx, 1, dy), 1, wp.float64(1.0), cfl)
        elif dx == dy and ctrl.shape[0] != DIRECTIONAL_CONTROL_SIZE:
            face_signal(ctrl, wp.max(x, y), 0, dx, cfl)
        else:
            face_signal(ctrl, x, 0, dx, cfl)
            face_signal(ctrl, y, 1, dy, cfl)


class HybridTiles(HancockTiles):
    """One source tile list, then disjoint horizontal channel and film runs."""

    def __init__(self, *, nx, ny, device, dense_fraction):
        super().__init__(nx=nx, ny=ny, device=device)
        self.runs = ChannelGrid()
        size = ((nx + RUN_WIDTH - 1) // RUN_WIDTH) * ny
        self.runs.starts = wp.empty(size, dtype=wp.int32, device=device)
        self.runs.counts = wp.zeros(2, dtype=wp.int32, device=device)
        self.runs.width = nx
        self.runs.stride = self.grids[0].stride
        self.runs.dense_limit = math.ceil(size * dense_fraction)

    def enqueue(self, *, solver, distributed_forcing):
        super().enqueue(solver=solver, distributed_forcing=distributed_forcing)
        solver._launch(prepare, 1, [self.grids[0], self.runs])

    def split(self, solver):
        f = solver._fields
        solver._launch(partition, self.runs.stride, [
            solver._start, solver.dry_depth, self.grids[0], self.runs,
        ])
        solver._launch(film_faces, self.runs.stride, [
            solver._start, solver._predicted, f["theta"], *solver._slopes,
            solver._predictor_fallback, f["bed"], f["active"], solver.ctrl,
            *solver._flux[0], f["pressure_x"], f["pressure_y"],
            solver._dx, solver._dy, solver.gravity, solver.cfl, solver._metrics, self.runs,
        ])

    def diagnostics(self):
        report = super().diagnostics()
        n, films = self.runs.counts.numpy().tolist()
        dense = n >= self.runs.dense_limit
        if dense:
            full_cells = self.grids[0].height * self.runs.width
        else:
            starts = self.runs.starts.numpy()[:n]
            full_cells = int(np.minimum(RUN_WIDTH, self.runs.width - starts % self.runs.width).sum())
        report.update(execution="hancock_hybrid", dense_fallback=dense,
                      dense_sources=int(self.count.numpy()[0]) < 0,
                      channel_runs=n, film_runs=films, full_cells=full_cells,
                      film_or_dry_cells=report["evaluated_cells"] - full_cells)
        report["scheduling_bytes"] += self.runs.starts.capacity + self.runs.counts.capacity
        return report
