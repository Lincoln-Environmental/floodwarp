"""Transient Hancock trial schedule. The accepted-state ledger stays dense."""

import numpy as np
import warp as wp

# One horizontal warp per row. Each set bit marks a tile or a shared edge.
TILE_WIDTH = 32
TILE_HEIGHT = 4
TILE_AREA = TILE_WIDTH * TILE_HEIGHT
RUN_WIDTH = 8
CPU_BATCH = 256
HERE = 1
WEST = 2
EAST = 4
SOUTH = 8
NORTH = 16
ALL_EDGES = HERE | WEST | EAST | SOUTH | NORTH


@wp.struct
class TileGrid:
    tiles: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    columns: int
    width: int
    height: int
    stride: int


@wp.struct
class ChannelGrid:
    # Channel runs grow from the front, film runs from the back. Each
    # entry is a horizontal run of up to RUN_WIDTH contiguous cells.
    starts: wp.array(dtype=wp.int32)
    counts: wp.array(dtype=wp.int32)
    width: int
    stride: int
    dense_limit: int


def scheduled_kernel(function, *, ranged=False, channel=False):
    """Register work layouts before Warp preloads or captures a graph."""
    kernel = wp.kernel(function, grid_stride=not ranged)
    dense = wp.overload(kernel, {"work": wp.array(dtype=wp.int32)})
    dense.tile_kernel = wp.overload(kernel, {"work": TileGrid})
    if channel:
        dense.channel_kernel = wp.overload(kernel, {"work": ChannelGrid})
    dense.ranged = ranged
    return dense


def ranged_kernel(function):
    """Use the explicit span below in place of Warp's outer grid-stride loop."""
    return scheduled_kernel(function, ranged=True)


def channel_kernel(function):
    """Add the post-source channel layout only to kernels that use it."""
    return scheduled_kernel(function, ranged=True, channel=True)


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
    if work.count[0] < 0:
        return wp.vec3i(t, count, work.stride)
    return wp.vec3i(t, work.count[0] * TILE_AREA, work.stride)


@wp.func
def scheduled_span(t: int, count: int, work: ChannelGrid):
    if work.counts[0] >= work.dense_limit:
        return wp.vec3i(t, count, work.stride)
    return wp.vec3i(t, work.counts[0] * RUN_WIDTH, work.stride)


@wp.func
def scheduled_span(t: int, count: int, work: wp.array(dtype=wp.int32)):
    if serial_launch():
        size = wp.where(work.shape[0] > 0, work.shape[0], count)
        return wp.vec3i(t * CPU_BATCH, wp.min((t + 1) * CPU_BATCH, size), 1)
    return wp.vec3i(t, t + 1, 1)


@wp.func
def scheduled_index(thread: int, work: TileGrid):
    if work.count[0] < 0:
        # Non-ranged kernels launch the padded tile extent even in raster order.
        if thread >= work.width * work.height:
            return int(-1)
        return thread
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
def run_index(start: int, lane: int, width: int):
    if start % width + lane >= width:
        return int(-1)
    return start + lane


@wp.func
def scheduled_index(thread: int, work: ChannelGrid):
    if work.counts[0] >= work.dense_limit:
        return thread
    return run_index(work.starts[thread / RUN_WIDTH], thread % RUN_WIDTH, work.width)


@wp.func
def scheduled_index(thread: int, work: wp.array(dtype=wp.int32)):  # noqa: F811 (Warp overload)
    if work.shape[0] > 0:
        return work[thread]
    return thread


@wp.func
def rain_potential(ctrl: wp.array(dtype=wp.float64)):
    return ctrl[9] != wp.float64(0.0) or ctrl[11] != wp.float64(0.0)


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
    if rain_potential(ctrl) and multiplier[k] != wp.float64(0.0):
        return True
    west = k + k / nx
    return bx[west] == 3 or bx[west + 1] == 3 or by[k] == 3 or by[k + nx] == 3


@wp.func_native("""
#ifdef __CUDA_ARCH__
    // Exactly four complete warps, including the padding at the grid edge.
    // Only lane zero consumes the result after the block barrier.
    __shared__ unsigned int rows[4];
    const unsigned int mask = __ballot_sync(0xffffffffu, selected);
    if ((threadIdx.x & 31) == 0)
        rows[threadIdx.x >> 5] = mask;
    __syncthreads();
    if (threadIdx.x != 0)
        return 0;
    const unsigned int columns = rows[0] | rows[1] | rows[2] | rows[3];
    return (columns != 0) | ((columns & 1u) << 1) | ((columns >> 31) << 2)
           | ((rows[0] != 0) << 3) | ((rows[3] != 0) << 4);
#else
    return selected ? 1 : 0;
#endif
""")
def block_edges(selected: bool) -> int:
    """Union of seeded cells and their west, east, south and north edges."""


@wp.func
def skip_dry_tile(
    tile: int,
    previous: wp.array(dtype=wp.int32),
    previous_rain: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
    reuse: int,
):
    # The largest accepted dt resets to zero on each public call. After the
    # first acceptance, previous covers static rain, stage faces and every
    # possible receiver of water. The multiplier is fixed within a public
    # call, so only a transition from no rain potential can seed new tiles.
    return (
        reuse != 0 and ctrl[5] > wp.float64(0.0) and previous[tile] == 0
        and (not rain_potential(ctrl) or previous_rain[0] != 0)
    )


@wp.kernel(grid_stride=False)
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
    previous: wp.array(dtype=wp.int32),
    previous_rain: wp.array(dtype=wp.int32),
    reuse: int,
    seed: wp.array(dtype=wp.int32),
):
    thread = wp.tid()
    tile = thread / TILE_AREA
    # The entire block makes the same decision before the ballot and barrier.
    if skip_dry_tile(tile, previous, previous_rain, ctrl, reuse):
        if thread % TILE_AREA == 0:
            seed[tile] = 0
        return
    x = tile % columns * TILE_WIDTH + thread % TILE_WIDTH
    y = tile / columns * TILE_HEIGHT + thread % TILE_AREA / TILE_WIDTH
    selected = bool(False)
    if x < nx and y < ny:
        selected = trial_seed(y * nx + x, nx, q, active, rain, multiplier, bx, by, ctrl)
    needed = block_edges(selected)
    if thread % TILE_AREA == 0:
        seed[tile] = needed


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
    previous: wp.array(dtype=wp.int32),
    previous_rain: wp.array(dtype=wp.int32),
    reuse: int,
    seed: wp.array(dtype=wp.int32),
):
    # On CPU collect the same five bits in one serial pass.
    tile = wp.tid()
    if skip_dry_tile(tile, previous, previous_rain, ctrl, reuse):
        seed[tile] = 0
        return
    x = tile % columns * TILE_WIDTH
    y = tile / columns * TILE_HEIGHT
    bits = int(0)
    for row in range(y, wp.min(y + TILE_HEIGHT, q.shape[0] / nx)):
        for col in range(x, wp.min(x + TILE_WIDTH, nx)):
            if trial_seed(row * nx + col, nx, q, active, rain, multiplier, bx, by, ctrl):
                bits |= HERE
                if col == x:
                    bits |= WEST
                if col == x + TILE_WIDTH - 1:
                    bits |= EAST
                if row == y:
                    bits |= SOUTH
                if row == y + TILE_HEIGHT - 1:
                    bits |= NORTH
                if bits == ALL_EDGES:
                    seed[tile] = bits
                    return
    seed[tile] = bits


@wp.func
def required(tile: int, seed: wp.array(dtype=wp.int32), work: TileGrid, rows: int):
    x = tile % work.columns
    y = tile / work.columns
    # Only a shared face can wet an unseeded cell in a Hancock step.
    # The wider shock stencil only links wet cells, already seeded here.
    needed = seed[tile] & HERE
    if x > 0:
        needed |= seed[tile - 1] & EAST
    if x + 1 < work.columns:
        needed |= seed[tile + 1] & WEST
    if y > 0:
        needed |= seed[tile - work.columns] & NORTH
    if y + 1 < rows:
        needed |= seed[tile + work.columns] & SOUTH
    return needed


@wp.kernel
def compact_cpu(
    seed: wp.array(dtype=wp.int32),
    previous: wp.array(dtype=wp.int32),
    current: wp.array(dtype=wp.int32),
    work: TileGrid,
    rows: int,
    raster_limit: int,
):
    # CPU work is serial. Pack directly, without a counter clear or atomics.
    count = int(0)
    for tile in range(seed.shape[0]):
        needed = required(tile, seed, work, rows)
        current[tile] = needed
        if needed != 0 or previous[tile] != 0:
            work.tiles[count] = tile
            count += 1
    # Preserve current/previous even when running in direct memory order.
    work.count[0] = wp.where(count >= raster_limit, -1, count)


@wp.func_native("""
#ifdef __CUDA_ARCH__
    const unsigned int peers = __activemask();
    const int first = __ffs(peers) - 1;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == first)
        base = wp::atomic_add(count.data, __popc(peers));
    return __shfl_sync(peers, base, first) + __popc(peers & ((1u << lane) - 1u));
#else
    return wp::atomic_add(count.data, 1);
#endif
""")
def reserve_tile(count: wp.array(dtype=wp.int32)) -> int:
    """Keep adjacent selected tiles together with one reservation per active warp."""


@wp.kernel
def compact_trial(
    seed: wp.array(dtype=wp.int32),
    previous: wp.array(dtype=wp.int32),
    current: wp.array(dtype=wp.int32),
    work: TileGrid,
    rows: int,
):
    tile = wp.tid()
    needed = required(tile, seed, work, rows)
    current[tile] = needed
    # Re-evaluate released tiles once, including faces, fallback flags and theta.
    if needed != 0 or previous[tile] != 0:
        slot = reserve_tile(work.count)
        work.tiles[slot] = tile


@wp.kernel
def commit_tiles(
    current: wp.array(dtype=wp.int32),
    previous: wp.array(dtype=wp.int32),
    previous_rain: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
):
    if ctrl[2] <= ctrl[17] and ctrl[7] == wp.float64(0.0):
        previous[wp.tid()] = current[wp.tid()]
        if wp.tid() == 0:
            previous_rain[0] = int(rain_potential(ctrl))


class HancockTiles:
    def __init__(self, *, nx, ny, device, cpu_raster=False):
        # Only forward tile stepping can opt into direct raster sweeps. The
        # adjoint sizes launches from a nonnegative count and hybrid makes
        # its own choice after packing. Both retain the original schedule.
        self.cpu_raster = device.is_cpu and cpu_raster
        # Include the last east/north face even for exactly tile-aligned domains.
        columns = nx // TILE_WIDTH + 1
        self.rows = ny // TILE_HEIGHT + 1
        self.size = columns * self.rows
        self.threads = self.size * TILE_AREA
        self.seed = wp.zeros(self.size, dtype=wp.int32, device=device)
        self.previous = wp.ones_like(self.seed)
        self.previous_rain = wp.zeros(1, dtype=wp.int32, device=device)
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
        if not self.cpu_raster:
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
            # Structures and pumps can discharge into a distant, dry tile.
            reuse = int(solver.compact_step and solver._structures is None and solver._pumps is None)
            schedule = [grid.columns, self.previous, self.previous_rain, reuse, self.seed]
            if solver.device.is_cuda:
                # One whole hydraulic tile per block, including padding.
                wp.launch(
                    kernel=mark_trial_blocks,
                    dim=self.threads,
                    inputs=[*inputs, solver.ny, *schedule],
                    device=solver.device,
                    block_dim=TILE_AREA,
                )
            else:
                solver._launch(
                    kernel=mark_trial,
                    count=self.size,
                    inputs=[*inputs, *schedule],
                )
        if self.cpu_raster:
            # At >=90% occupancy the CPU saves more by scanning consecutive
            # cells than by remapping each index through a packed tile.
            limit = (9 * self.size + 9) // 10
            solver._launch(
                kernel=compact_cpu, count=1,
                inputs=[self.seed, self.previous, self.current, grid, self.rows, limit],
            )
            return
        solver._launch(
            kernel=compact_trial,
            count=self.size,
            inputs=[self.seed, self.previous, self.current, grid, self.rows],
        )

    def diagnostics(self):
        grid = self.grids[0]
        count = int(self.count.numpy()[0])
        if count < 0:
            count = self.size
            tiles = np.arange(count)
        else:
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
                    self.previous_rain,
                    self.tiles,
                    self.count,
                )
            ),
        )
