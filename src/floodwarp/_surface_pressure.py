# SPDX-License-Identifier: AGPL-3.0-only
"""Device PCG for the five-point free-surface pressure equation.

Links already include the timestep and grid spacing. Each trial refreshes
the packed hierarchy on the solver device. The preconditioner is symmetric
by construction (one damped Jacobi pass on either side of each correction).
"""

import numpy as np
import warp as wp

from floodwarp._transport_core.backend.warp_vector import (
    _REDUCTION_CHUNK,
    WarpVectorOps,
    reduction_width,
    store_partial,
)
from floodwarp._transport_core.transport.warp_multigrid import (
    PackedWarpCycle,
    _Level,
)

# Small device-resident PCG state.
TOLERANCE_SQ = 0
STEP_ITERS = 1
PREVIOUS_RHO = 2
TOTAL_ITERS = 3
WORST_RATIO_SQ = 4
FAILED = 5


@wp.kernel(enable_backward=False)
def _coarse(fine: _Level, coarse: _Level, nx: int, ny: int, span: int):
    # Gather only links crossing an aggregate boundary. Count each exactly once.
    p = wp.tid()
    x = 2 * (p % coarse.width)
    i = 2 * (p / coarse.width) * fine.width + x
    col = wp.min(x + 1, fine.width - 1) - x
    row = wp.where(i + fine.width < fine.x.shape[0], fine.width, 0)
    east = fine.east[i + col]
    north = fine.north[i + row]
    west = wp.float64(0.0)
    south = wp.float64(0.0)
    if row != 0:
        east += fine.east[i + row + col]
    if col != 0:
        north += fine.north[i + row + col]
    if x != 0:
        west = fine.east[i - 1]
        if row != 0:
            west += fine.east[i + row - 1]
    if i >= fine.width:
        south = fine.north[i - fine.width]
        if col != 0:
            south += fine.north[i + col - fine.width]
    coarse.east[p] = east
    coarse.north[p] = north
    # The fine mass is the identity. Each aggregate has one unit per child,
    # including the smaller blocks on the last row or column.
    width = wp.min(span, nx - (p % coarse.width) * span)
    height = wp.min(span, ny - (p / coarse.width) * span)
    mass = wp.float64(width) * wp.float64(height)
    coarse.inverse[p] = wp.float64(1.0) / (mass + west + east + south + north)


@wp.func
def _action(i: int, level: _Level, x: wp.array(dtype=wp.float64)):
    c = x[i]
    nx = level.width
    value = c
    if i % nx != 0:
        value += level.east[i - 1] * (c - x[i - 1])
    if (i + 1) % nx != 0:
        value += level.east[i] * (c - x[i + 1])
    if i >= nx:
        value += level.north[i - nx] * (c - x[i - nx])
    if i + nx < x.shape[0]:
        value += level.north[i] * (c - x[i + nx])
    return value


@wp.kernel(enable_backward=False)
def _check(
    again: wp.array(dtype=wp.int32),
    stats: wp.array(dtype=wp.float64),
    norm2: wp.array(dtype=wp.float64),
    stage: int,
    absolute_sq: wp.float64,
):
    if stage == 0:
        stats[TOLERANCE_SQ] = wp.max(absolute_sq, wp.float64(1.0e-18) * norm2[0])
        stats[STEP_ITERS] = wp.float64(0.0)
        stats[PREVIOUS_RHO] = wp.float64(0.0)
        # With a zero initial guess the RHS is also the initial residual.
        again[0] = int(norm2[0] > stats[TOLERANCE_SQ])
    elif stage == 3:
        fraction = norm2[0] / stats[TOLERANCE_SQ]
        if not wp.isfinite(fraction) or fraction > wp.float64(1.01):
            stats[FAILED] = wp.float64(1.0)
        stats[WORST_RATIO_SQ] = wp.max(stats[WORST_RATIO_SQ], fraction)
    else:
        if stage == 2:
            stats[STEP_ITERS] = stats[STEP_ITERS] + wp.float64(1.0)
            stats[TOTAL_ITERS] = stats[TOTAL_ITERS] + wp.float64(1.0)
        again[0] = int(
            norm2[0] > stats[TOLERANCE_SQ] and stats[STEP_ITERS] < wp.float64(200.0)
        )


@wp.kernel(enable_backward=False)
def _direction(
    z: wp.array(dtype=wp.float64),
    p: wp.array(dtype=wp.float64),
    rho: wp.array(dtype=wp.float64),
    stats: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = z[i]
    if stats[STEP_ITERS] > wp.float64(0.0):
        value += (rho[0] / stats[PREVIOUS_RHO]) * p[i]
    p[i] = value


@wp.kernel(enable_backward=False)
def _dot(
    a: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    partial: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    width = reduction_width()
    begin = tid / width * _REDUCTION_CHUNK
    end = wp.min(begin + _REDUCTION_CHUNK, a.shape[0])
    total = wp.float64(0.0)
    for i in range(begin + tid % width, end, width):
        total += a[i] * b[i]
    store_partial(tid, total, partial)


@wp.kernel(enable_backward=False)
def _product(
    level: _Level,
    p: wp.array(dtype=wp.float64),
    ap: wp.array(dtype=wp.float64),
    partial: wp.array(dtype=wp.float64),
):
    # Form p.T A p while the matrix product is in registers.
    tid = wp.tid()
    width = reduction_width()
    begin = tid / width * _REDUCTION_CHUNK
    end = wp.min(begin + _REDUCTION_CHUNK, p.shape[0])
    total = wp.float64(0.0)
    for i in range(begin + tid % width, end, width):
        value = _action(i, level, p)
        ap[i] = value
        total += p[i] * value
    store_partial(tid, total, partial)


@wp.kernel(enable_backward=False)
def _correct(
    r: wp.array(dtype=wp.float64),
    p: wp.array(dtype=wp.float64),
    ap: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    rho: wp.array(dtype=wp.float64),
    denominator: wp.array(dtype=wp.float64),
    stats: wp.array(dtype=wp.float64),
    partial: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    width = reduction_width()
    begin = tid / width * _REDUCTION_CHUNK
    end = wp.min(begin + _REDUCTION_CHUNK, p.shape[0])
    alpha = rho[0] / denominator[0]
    total = wp.float64(0.0)
    for i in range(begin + tid % width, end, width):
        value = r[i] - alpha * ap[i]
        r[i] = value
        delta[i] = delta[i] + alpha * p[i]
        total += value * value
    store_partial(tid, total, partial)
    if tid == 0:
        stats[PREVIOUS_RHO] = rho[0]


@wp.kernel(enable_backward=False)
def _diagonal(level: _Level):
    i = wp.tid()
    level.x[i] = level.rhs[i] * level.inverse[i]


class PressurePCG:
    """Common device iteration for packed raster and leaf pressure operators."""

    def __init__(self, mg, device, multigrid=True):
        self.mg = mg
        self.multigrid = multigrid
        self.device = wp.get_device(device)
        self.count = mg.levels[0].x.size
        self.absolute_sq = 1.0e-24 * self.count
        self.delta = wp.zeros(self.count, dtype=wp.float64, device=device)
        self.b, self.p = wp.empty_like(self.delta), wp.empty_like(self.delta)
        self.denominator = wp.empty(1, dtype=wp.float64, device=device)
        self.rho = wp.zeros(1, dtype=wp.float64, device=device)
        self.again = wp.zeros(1, dtype=wp.int32, device=device)
        self.stats = wp.zeros(6, dtype=wp.float64, device=device)
        self.ops = WarpVectorOps(
            device=device, dtype=np.float64, size=self.count, reduction_dtype=np.float64
        )
        self.level = self.mg.levels[0]
        self.r = self.level.rhs
        # Prolongation scratch dies before A p is formed. The next cycle
        # starts after the PCG update has consumed A p.
        self.ap = self.level.work

    def launch(self, kernel, *args, dim=None):
        wp.launch(kernel, dim=dim or self.count, device=self.device, inputs=list(args))

    def reduce(self, kernel, *inputs, output):
        partial = self.ops.partials_a if self.ops.partial_size > 1 else output
        self.launch(
            kernel, *inputs, partial, dim=self.ops.partial_size * self.ops.partial_width
        )
        self.ops.reduce_partials(output)

    def check(self, stage):
        if stage != 2:
            values = self.b if stage == 0 else self.r
            self.reduce(_dot, values, values, output=self.ops.scalar)
        self.launch(
            _check,
            self.again,
            self.stats,
            self.ops.scalar,
            stage,
            self.absolute_sq,
            dim=1,
        )

    def precondition(self):
        self.mg._enqueue()

    def iteration(self):
        if self.multigrid:
            self.precondition()
        else:
            self.launch(_diagonal, self.level)
        z = self.level.x
        self.reduce(_dot, self.r, z, output=self.rho)
        self.launch(_direction, z, self.p, self.rho, self.stats)
        self.product()
        self.reduce(
            _correct,
            self.r,
            self.p,
            self.ap,
            self.delta,
            self.rho,
            self.denominator,
            self.stats,
            output=self.ops.scalar,
        )
        self.check(2)

    def solve(self):
        """Solve from the current delta, RHS b and initial residual r."""
        self.check(0)
        self.check(1)
        self.pcg()


class SurfacePressure(PressurePCG):
    """Reusable work arrays for a packed pressure solve on a rectangular raster."""

    def __init__(self, shape, device, multigrid=True, *, max_levels=None):
        self.shape = shape
        # The gravity Courant bound limits how far corrections propagate.
        # A truncated cycle ends with a damped diagonal solve. The uncapped
        # validation control coarsens down to a single unknown.
        ny, nx = shape
        shapes = [(ny, nx)]
        while (ny, nx) != (1, 1) and (max_levels is None or len(shapes) < max_levels):
            ny, nx = (ny + 1) // 2, (nx + 1) // 2
            shapes.append((ny, nx))
        mg = PackedWarpCycle(shapes, wp.ones(1, dtype=wp.float64, device=device))
        super().__init__(mg, device, multigrid)

    def product(self):
        self.reduce(_product, self.level, self.p, self.ap, output=self.denominator)

    def preload(self):
        for module in (
            __name__,
            PackedWarpCycle.__module__,
            WarpVectorOps.__module__,
        ):
            wp.load_module(
                module=module,
                device=self.device,
                block_dim=1 if self.device.is_cpu else None,
            )

    def pcg(self):
        """Refresh the hierarchy and iterate from the checked residual."""
        if self.multigrid:
            for j, coarse in enumerate(self.mg.levels[1:]):
                self.launch(
                    _coarse,
                    self.mg.levels[j],
                    coarse,
                    self.shape[1],
                    self.shape[0],
                    1 << (j + 1),
                    dim=coarse.x.size,
                )
        wp.capture_while(self.again, while_body=self.iteration)
