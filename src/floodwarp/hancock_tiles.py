"""Transient Hancock trial schedule. The accepted-state ledger stays dense."""

import numpy as np
import warp as wp

# One horizontal warp per row. A tile halo covers the two-cell sensor stencil.
TILE_WIDTH = 32
TILE_HEIGHT = 4
TILE_AREA = TILE_WIDTH * TILE_HEIGHT
CPU_BATCH = 256


@wp.struct
class TileGrid:
    tiles: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    columns: int
    width: int
    height: int
    stride: int


def scheduled_kernel(function, *, ranged=False):
    """Register both work layouts before Warp preloads or captures a graph."""
    kernel = wp.kernel(function, grid_stride=not ranged)
    dense = wp.overload(kernel, {"work": wp.array(dtype=wp.int32)})
    dense.tile_kernel = wp.overload(kernel, {"work": TileGrid})
    dense.ranged = ranged
    return dense


def ranged_kernel(function):
    """Use the explicit span below in place of Warp's outer grid-stride loop."""
    return scheduled_kernel(function, ranged=True)


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return false;
#else
    return true;
#endif
""")
def serial_launch() -> bool:
    """Fold the dispatch choice at compilation, including in CUDA graphs."""


@wp.func
def scheduled_span(t: int, count: int, work: TileGrid):
    return wp.vec3i(t, work.count[0] * TILE_AREA, work.stride)


@wp.func
def scheduled_span(t: int, count: int, work: wp.array(dtype=wp.int32)):
    if serial_launch():
        size = wp.where(work.shape[0] > 0, work.shape[0], count)
        return wp.vec3i(t * CPU_BATCH, wp.min((t + 1) * CPU_BATCH, size), 1)
    return wp.vec3i(t, t + 1, 1)


@wp.func
def scheduled_index(thread: int, work: TileGrid):
    slot = thread / TILE_AREA
    if slot >= work.count[0]:
        return int(-1)
    tile = work.tiles[slot]
    x = tile % work.columns * TILE_WIDTH + thread % TILE_WIDTH
    y = tile / work.columns * TILE_HEIGHT + thread % TILE_AREA / TILE_WIDTH
    if x >= work.width or y >= work.height:
        return int(-1)
    return y * work.width + x


@wp.func
def scheduled_index(thread: int, work: wp.array(dtype=wp.int32)):  # noqa: F811 (Warp overload)
    if work.shape[0] > 0:
        return work[thread]
    return thread


@wp.func
def trial_seed(
    k: int,
    nx: int,
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    rain: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    bx: wp.array(dtype=wp.int32),
    by: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
):
    if active[k] == 0:
        return False
    if not (q[k] == wp.vec3d(wp.float64(0.0))) or rain[k] != wp.float64(0.0):
        return True
    if (ctrl[9] != wp.float64(0.0) or ctrl[11] != wp.float64(0.0)) and multiplier[k] != wp.float64(0.0):
        return True
    west = k + k / nx
    return bx[west] == 3 or bx[west + 1] == 3 or by[k] == 3 or by[k + nx] == 3


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return __syncthreads_or(selected);
#else
    return selected;
#endif
""")
def any_in_block(selected: bool) -> bool:
    """CUDA block vote. Every thread in each full tile block participates."""


@wp.kernel
def mark_trial_blocks(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    rain: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    bx: wp.array(dtype=wp.int32),
    by: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    columns: int,
    seed: wp.array(dtype=wp.int32),
):
    thread = wp.tid()
    tile = thread / TILE_AREA
    x = tile % columns * TILE_WIDTH + thread % TILE_WIDTH
    y = tile / columns * TILE_HEIGHT + thread % TILE_AREA / TILE_WIDTH
    selected = bool(False)
    if x < nx and y < ny:
        selected = trial_seed(y * nx + x, nx, q, active, rain, multiplier, bx, by, ctrl)
    needed = any_in_block(selected)
    if thread % TILE_AREA == 0:
        seed[tile] = int(needed)


@wp.kernel
def mark_trial(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    rain: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    bx: wp.array(dtype=wp.int32),
    by: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    columns: int,
    seed: wp.array(dtype=wp.int32),
):
    # A serial Warp launch can stop reading a tile at its first wet cell.
    tile = wp.tid()
    x = tile % columns * TILE_WIDTH
    y = tile / columns * TILE_HEIGHT
    for row in range(y, wp.min(y + TILE_HEIGHT, q.shape[0] / nx)):
        for col in range(x, wp.min(x + TILE_WIDTH, nx)):
            if trial_seed(row * nx + col, nx, q, active, rain, multiplier, bx, by, ctrl):
                seed[tile] = 1
                return
    seed[tile] = 0


@wp.kernel
def compact_trial(
    seed: wp.array(dtype=wp.int32),
    previous: wp.array(dtype=wp.int32),
    current: wp.array(dtype=wp.int32),
    work: TileGrid,
    rows: int,
):
    tile = wp.tid()
    x = tile % work.columns
    y = tile / work.columns
    needed = int(0)
    for j in range(wp.max(0, y - 1), wp.min(rows, y + 2)):
        for i in range(wp.max(0, x - 1), wp.min(work.columns, x + 2)):
            needed |= seed[j * work.columns + i]
    current[tile] = needed
    # Re-evaluate released tiles once, including faces, fallback flags and theta.
    if needed != 0 or previous[tile] != 0:
        slot = wp.atomic_add(work.count, 0, 1)
        work.tiles[slot] = tile


@wp.kernel
def commit_tiles(
    current: wp.array(dtype=wp.int32),
    previous: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
):
    if ctrl[2] <= ctrl[17] and ctrl[7] == wp.float64(0.0):
        previous[wp.tid()] = current[wp.tid()]


class HancockTiles:
    def __init__(self, *, nx, ny, device):
        # Include the last east/north face even for exactly tile-aligned domains.
        columns = nx // TILE_WIDTH + 1
        self.rows = ny // TILE_HEIGHT + 1
        self.size = columns * self.rows
        self.threads = self.size * TILE_AREA
        self.seed = wp.zeros(self.size, dtype=wp.int32, device=device)
        self.previous = wp.ones_like(self.seed)
        self.current = wp.zeros_like(self.seed)
        self.tiles = wp.empty_like(self.seed)
        self.count = wp.zeros(1, dtype=wp.int32, device=device)
        self.grids = []
        for width, height in ((nx, ny), (nx + 1, ny), (nx, ny + 1)):
            grid = TileGrid()
            grid.width, grid.height, grid.columns = width, height, columns
            # Eight blocks per SM cover the resident threads even on a
            # fully wet raster. The active length stays inside the graph.
            grid.stride = min(self.threads, device.sm_count * 2048) if device.is_cuda else 1
            grid.tiles, grid.count = self.tiles, self.count
            self.grids.append(grid)

    def enqueue(self, *, solver, distributed_forcing):
        self.count.zero_()
        f = solver._fields
        grid = self.grids[0]
        if distributed_forcing:
            # A validation subclass may add a residual anywhere on the grid.
            self.seed.fill_(1)
        else:
            inputs = [
                solver.q, f["active"], f["rain"], f["multiplier"], f["types_x"],
                f["types_y"], solver.ctrl, solver.nx,
            ]
            if solver.device.is_cuda:
                # One whole hydraulic tile per block, including padding.
                wp.launch(
                    kernel=mark_trial_blocks,
                    dim=self.threads,
                    inputs=[*inputs, solver.ny, grid.columns, self.seed],
                    device=solver.device,
                    block_dim=TILE_AREA,
                )
            else:
                solver._launch(
                    kernel=mark_trial,
                    count=self.size,
                    inputs=[*inputs, grid.columns, self.seed],
                )
        solver._launch(
            kernel=compact_trial,
            count=self.size,
            inputs=[self.seed, self.previous, self.current, grid, self.rows],
        )

    def diagnostics(self):
        grid = self.grids[0]
        count = int(self.count.numpy()[0])
        tiles = self.tiles.numpy()[:count]

        widths = np.minimum(TILE_WIDTH, grid.width - tiles % grid.columns * TILE_WIDTH)
        heights = np.minimum(
            TILE_HEIGHT, grid.height - tiles // grid.columns * TILE_HEIGHT
        )
        return dict(
            execution="hancock_tiles",
            storage="dense",
            work_tiles=count,
            total_tiles=self.size,
            evaluated_cells=int((widths * heights).sum()),
            scheduling_bytes=sum(
                a.capacity
                for a in (
                    self.seed,
                    self.current,
                    self.previous,
                    self.tiles,
                    self.count,
                )
            ),
        )
