# SPDX-License-Identifier: AGPL-3.0-only
"""Parallel V-cycle for the stationary backward-Euler diffusion operator.

The Galerkin levels are the same as the packed plane solver. Damped Jacobi
uses independent cell updates and gather-only restriction on both devices.
FGMRES retains the original face operator and true-residual acceptance test.
"""

import numpy as np
import warp as wp

from .packed import plane_fields, plane_levels

_OMEGA = wp.constant(wp.float64(2.0 / 3.0))


@wp.struct
class _Level:
    width: int
    east: wp.array(dtype=wp.float64)
    north: wp.array(dtype=wp.float64)
    inverse: wp.array(dtype=wp.float64)
    rhs: wp.array(dtype=wp.float64)
    x: wp.array(dtype=wp.float64)
    work: wp.array(dtype=wp.float64)


@wp.func
def _neighbors(level: _Level, i: int, values: wp.array(dtype=wp.float64)):
    total = wp.float64(0.0)
    # The east link is zero at every row end, including incomplete aggregates.
    if i > 0:
        total += level.east[i - 1] * values[i - 1]
    if i + 1 < values.shape[0]:
        total += level.east[i] * values[i + 1]
    if i >= level.width:
        total += level.north[i - level.width] * values[i - level.width]
    if i + level.width < values.shape[0]:
        total += level.north[i] * values[i + level.width]
    return total


@wp.kernel(enable_backward=False)
def _shift(
    mass: wp.array(dtype=wp.float64),
    rate: wp.array(dtype=wp.float64),
    dt: wp.float64,
    inverse: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    inverse[i] = wp.float64(1.0) / (mass[i] + dt * rate[i])


@wp.kernel(enable_backward=False)
def _start(level: _Level):
    i = wp.tid()
    level.x[i] = _OMEGA * level.inverse[i] * level.rhs[i]


@wp.kernel(enable_backward=False)
def _restrict(fine: _Level, coarse: _Level, timestep: wp.array(dtype=wp.float64)):
    # One parent gathers its children in row order. The initial sweep
    # starts from zero, so b - D*x = (1-omega)*b on each fine cell.
    parent = wp.tid()
    x = 2 * (parent % coarse.width)
    y = 2 * (parent / coarse.width)
    total = wp.float64(0.0)
    for child in range(4):
        i = (y + child / 2) * fine.width + x + child % 2
        if x + child % 2 < fine.width and i < fine.rhs.shape[0]:
            total += (wp.float64(1.0) - _OMEGA) * fine.rhs[i] + timestep[0] * _neighbors(fine, i, fine.x)
    coarse.rhs[parent] = total
    weight = wp.where(coarse.rhs.shape[0] == 1, wp.float64(1.0), _OMEGA)
    coarse.x[parent] = weight * coarse.inverse[parent] * total


@wp.kernel(enable_backward=False)
def _prolong(fine: _Level, coarse: _Level):
    i = wp.tid()
    parent = (i / fine.width / 2) * coarse.width + (i % fine.width) / 2
    fine.work[i] = fine.x[i] + coarse.x[parent]


@wp.kernel(enable_backward=False)
def _smooth(level: _Level, timestep: wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = level.rhs[i] + timestep[0] * _neighbors(level, i, level.work)
    level.x[i] = (wp.float64(1.0) - _OMEGA) * level.work[i] + _OMEGA * level.inverse[i] * value


class PackedWarpCycle:
    """Packed device arrays shared by dynamic pressure and stationary diffusion."""

    def __init__(self, shapes, timestep, *, links=None):
        self.device = timestep.device
        self.timestep = timestep
        count = sum(ny * nx for ny, nx in shapes)
        self.inverse = wp.empty(count, dtype=wp.float64, device=self.device)
        if links is None:
            # Dynamic operators overwrite every link before applying a cycle.
            east, north = wp.empty_like(self.inverse), wp.empty_like(self.inverse)
        else:
            east, north = links
        rhs, x, work = (wp.empty_like(self.inverse) for _ in range(3))
        self.levels = []
        start = 0
        for ny, nx in shapes:
            stop = start + nx * ny
            level = _Level()
            level.width = nx
            level.east = east[start:stop]
            level.north = north[start:stop]
            level.inverse = self.inverse[start:stop]
            level.rhs = rhs[start:stop]
            level.x = x[start:stop]
            level.work = work[start:stop]
            self.levels.append(level)
            start = stop

    def _enqueue(self):
        wp.launch(_start, dim=self.levels[0].x.size, device=self.device, inputs=[self.levels[0]])
        for fine, coarse in zip(self.levels, self.levels[1:]):
            wp.launch(_restrict, dim=coarse.x.size, device=self.device, inputs=[fine, coarse, self.timestep])
        for depth in range(len(self.levels) - 2, -1, -1):
            fine = self.levels[depth]
            wp.launch(_prolong, dim=fine.x.size, device=self.device, inputs=[fine, self.levels[depth + 1]])
            wp.launch(_smooth, dim=fine.x.size, device=self.device, inputs=[fine, self.timestep])


class WarpDiffusionCycle(PackedWarpCycle):
    """Keep the stationary hierarchy and all iteration buffers on the solver device."""

    @classmethod
    def from_problem(cls, problem, timestep, *, use_graph):
        fields = plane_fields(problem)
        if fields is None or np.any(fields[0] <= 0.0):
            raise ValueError(
                "warp_multigrid requires a fully active, single-layer structured FP64 grid "
                "with diagonal dispersion, interior diffusion and zero face flow"
            )
        return cls(fields, timestep, use_graph=use_graph)

    def __init__(self, fields, timestep, *, use_graph):
        levels = list(plane_levels(*fields))
        self.mass, self.rate, east, north = (
            wp.array(np.concatenate(parts, axis=None), dtype=wp.float64, device=timestep.device)
            for parts in zip(*levels, strict=True)
        )
        super().__init__([mass.shape for mass, *_ in levels], timestep, links=(east, north))
        self.graph = None
        if use_graph:
            # Addresses stay fixed across columns, restarts and timestep changes.
            wp.load_module(module=__name__, device=self.device)
            try:
                with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                    self._enqueue()
                self.graph = capture.graph
            except RuntimeError:
                # CUDA runtimes without capture support can enqueue the same kernels.
                self.graph = None

    def prepare(self, dt):
        """Refresh the shifted diagonal on every level, including shorter retries."""
        wp.launch(
            _shift,
            dim=self.mass.size,
            device=self.device,
            inputs=[self.mass, self.rate, dt],
            outputs=[self.inverse],
        )

    def apply(self, values, output):
        """Apply one cycle with no host transfer of Krylov vectors or coarse solves."""
        fine = self.levels[0]
        wp.copy(fine.rhs, values)
        if self.graph is None:
            self._enqueue()
        else:
            wp.capture_launch(self.graph)
        wp.copy(output, fine.x)
