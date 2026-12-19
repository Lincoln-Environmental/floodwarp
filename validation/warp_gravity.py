# SPDX-License-Identifier: AGPL-3.0-only
"""Closed-basin experiment for a semi-implicit local-inertial gravity step.

This validation control assumes fully wet basins, uniform square cells,
no external discharges and constant roughness. It rejects drying. The
pressure operator and every coarse level are rebuilt on device each step.
CUDA execution requires conditional graph support.
"""

from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp._surface_pressure import (
    FAILED,
    TOTAL_ITERS,
    WORST_RATIO_SQ,
    SurfacePressure,
    _action,
    _Level,
)
from floodwarp.config import PRECISION_MODE
from floodwarp.local_inertial_solver import LocalInertialSolver


@wp.func
def _face(
    h: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    a: int,
    b: int,
    q: wp.float64,
    prior_mid: wp.float64,
    delta: wp.array(dtype=wp.float64),
    dt: wp.float64,
    dx: wp.float64,
    theta: wp.float64,
    n: wp.float64,
):
    left = bed[a] + h[a]
    right = bed[b] + h[b]
    # Extrapolate face depth and drag to the midpoint using the last
    # increment. The pressure gradient itself uses the current surface.
    depth = wp.max(left + theta * delta[a], right + theta * delta[b]) - wp.max(
        bed[a], bed[b]
    )
    if depth <= wp.float64(1.0e-4):
        depth = wp.max(left, right) - wp.max(bed[a], bed[b])
    q_abs = wp.abs(q + (q - prior_mid))
    g = wp.float64(9.80665)
    inv = wp.float64(1.0) / (
        wp.float64(1.0)
        + theta * dt * g * n * n * q_abs / wp.pow(depth, wp.float64(7.0 / 3.0))
    )
    grad = theta * dt * g * depth / dx
    return wp.vec2d(inv * (q - grad * (right - left)), inv * grad * theta * dt / dx)


@wp.kernel(enable_backward=False)
def _assemble(
    h: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    q: wp.array(dtype=wp.vec2d),
    base: wp.array(dtype=wp.vec2d),
    level: _Level,
    delta: wp.array(dtype=wp.float64),
    dt: wp.float64,
    dx: wp.float64,
    theta: wp.float64,
    rough: wp.float64,
):
    i = wp.tid()
    e = wp.vec2d(wp.float64(0.0))
    n = wp.vec2d(wp.float64(0.0))
    if (i + 1) % level.width != 0:
        e = _face(h, bed, i, i + 1, q[i][0], base[i][0], delta, dt, dx, theta, rough)
    if i + level.width < h.shape[0]:
        n = _face(
            h, bed, i, i + level.width, q[i][1], base[i][1], delta, dt, dx, theta, rough
        )
    base[i] = wp.vec2d(e[0], n[0])
    level.east[i] = e[1]
    level.north[i] = n[1]


@wp.func
def _divergence(i: int, nx: int, flux: wp.array(dtype=wp.vec2d)):
    value = flux[i][0] + flux[i][1]
    if i % nx != 0:
        value -= flux[i - 1][0]
    if i >= nx:
        value -= flux[i - nx][1]
    return value


@wp.kernel(enable_backward=False)
def _rhs(
    base: wp.array(dtype=wp.vec2d),
    level: _Level,
    ratio: wp.float64,
    b: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    total = wp.float64(1.0) + level.east[i] + level.north[i]
    if i % level.width != 0:
        total += level.east[i - 1]
    if i >= level.width:
        total += level.north[i - level.width]
    level.inverse[i] = wp.float64(1.0) / total
    value = -ratio * _divergence(i, level.width, base)
    b[i] = value
    level.rhs[i] = value - _action(i, level, delta)


@wp.kernel(enable_backward=False)
def _flux(
    level: _Level,
    q: wp.array(dtype=wp.vec2d),
    base: wp.array(dtype=wp.vec2d),
    delta: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    ratio: wp.float64,
    theta: wp.float64,
):
    i = wp.tid()
    value = base[i]
    if (i + 1) % level.width != 0:
        value[0] -= level.east[i] * (delta[i + 1] - delta[i]) / ratio
    if i + level.width < delta.shape[0]:
        value[1] -= level.north[i] * (delta[i + level.width] - delta[i]) / ratio
    level.rhs[i] = b[i] - _action(i, level, delta)
    base[i] = value
    q[i] = q[i] + (value - q[i]) / theta


@wp.kernel(enable_backward=False)
def _commit(
    h: wp.array(dtype=wp.float64),
    base: wp.array(dtype=wp.vec2d),
    ratio: wp.float64,
    nx: int,
    stats: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    value = h[i] - ratio * _divergence(i, nx, base)
    if not wp.isfinite(value) or value <= wp.float64(1.0e-4):
        wp.atomic_max(stats, FAILED, wp.float64(1.0))
        return
    h[i] = value


class ImplicitBasin(SurfacePressure):
    """A fixed-step wet-basin experiment with a device-controlled PCG loop."""

    def __init__(self, *, depth, bed, dx, dt, rough, device, multigrid=True):
        if (
            depth.ndim != 2
            or not depth.size
            or depth.shape != bed.shape
            or not np.isfinite(bed).all()
        ):
            raise ValueError("Use matching finite two-dimensional basin arrays")
        if not np.isfinite([dt, dx, rough]).all() or dt <= 0 or dx <= 0 or rough < 0:
            raise ValueError(
                "Use positive spacing and timestep and nonnegative roughness"
            )
        self._validate_depth(depth)
        super().__init__(depth.shape, device, multigrid)
        self.h = wp.array(depth.ravel(), device=device, dtype=wp.float64)
        self.bed = wp.array(bed.ravel(), device=device, dtype=wp.float64)
        self.q = wp.zeros(self.count, dtype=wp.vec2d, device=device)
        self.base = wp.empty_like(self.q)
        self.args = [dt, dx, 0.5, rough]
        self.ratio = dt / dx
        self.graph = None

    @staticmethod
    def _validate_depth(depth):
        if not np.isfinite(depth).all() or np.min(depth) <= 1.0e-4:
            raise ValueError("ImplicitBasin requires fully wet cells above 0.1 mm")

    def capture(self):
        with wp.ScopedDevice(self.device):
            if self.device.is_cuda and not wp.is_conditional_graph_supported():
                raise RuntimeError(
                    "The gravity experiment requires CUDA conditional graphs"
                )
        self.preload()
        with wp.ScopedCapture(device=self.device, force_module_load=False) as cap:
            self.launch(
                _assemble,
                self.h,
                self.bed,
                self.q,
                self.base,
                self.level,
                self.delta,
                *self.args,
            )
            self.launch(_rhs, self.base, self.level, self.ratio, self.b, self.delta)
            self.solve()
            self.launch(
                _flux,
                self.level,
                self.q,
                self.base,
                self.delta,
                self.b,
                self.ratio,
                0.5,
            )
            self.check(3)
            self.launch(
                _commit, self.h, self.base, self.ratio, self.shape[1], self.stats
            )
        self.graph = cap.graph

    def run(self, depth, steps, *, sample_every=0):
        """Restart from rest. A failed solve or wetness check invalidates the entire run."""
        self._validate_depth(depth)
        if (
            depth.shape != self.shape
            or steps < 1
            or sample_every < 0
            or (sample_every and steps % sample_every)
        ):
            raise ValueError(
                "Use the original shape and a sample interval that divides the step count"
            )
        if self.graph is None:
            self.capture()
        self.h.assign(np.asarray(depth, dtype=np.float64).ravel())
        self.q.zero_()
        self.base.zero_()
        self.delta.zero_()
        self.stats.zero_()
        wp.synchronize_device(self.device)
        start = perf_counter()
        samples = []
        for step in range(1, steps + 1):
            wp.capture_launch(self.graph)
            if sample_every and step % sample_every == 0:
                samples.append(self.h.numpy().reshape(self.shape).copy())
        wp.synchronize_device(self.device)
        wall = perf_counter() - start
        stats = self.stats.numpy()
        if stats[FAILED] or not np.isfinite(stats).all():
            raise ArithmeticError(
                f"Drying or failed true residual check, maximum residual / target {np.sqrt(stats[WORST_RATIO_SQ]):.5g}"
            )
        final = (
            np.stack(samples)
            if sample_every
            else self.h.numpy().copy().reshape(self.shape)
        )
        return final, wall, int(stats[TOTAL_ITERS]), np.sqrt(stats[WORST_RATIO_SQ])


def explicit(*, depth, bed, dx, rough, device, duration, cap, sample_every=0):
    ny, nx = depth.shape
    solver = LocalInertialSolver(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dx,
        bed_elevation=bed,
        manning_n=np.full_like(depth, rough),
        active_mask=np.ones_like(depth, bool),
        maximum_dt=cap,
        device=device,
    )
    solver.set_water_depth(depth)
    if sample_every:
        samples = []
        steps = 0
        seconds = 0.0
        for _ in range(round(duration / sample_every)):
            report = solver.run_device_loop(duration=sample_every)
            steps += report["steps"]
            seconds += report["loop_seconds"]
            samples.append(solver.get_water_depth().copy())
        return np.stack(samples), seconds, steps
    report = solver.run_device_loop(duration=duration)
    return solver.get_water_depth().copy(), report["loop_seconds"], report["steps"]


def compare(
    *, nx=256, ny=128, duration=64.0, device="cpu", repeats=3, dts=(1.0, 4.0, 8.0, 16.0)
):
    """Compare synchronized solver loops after warmup. Construction and capture are excluded."""
    if PRECISION_MODE != "fp64":
        raise ValueError("Use FLOODWARP_PRECISION=fp64 for the explicit reference")
    if duration <= 0 or duration % 16.0 or repeats < 1:
        raise ValueError(
            "Use positive repetitions and a duration divisible by 16 seconds"
        )
    j, i = np.indices((ny, nx))
    x = np.pi * (i + 0.5) / nx
    y = np.pi * (j + 0.5) / ny
    bed = 0.2 * np.cos(2 * x) * np.cos(y)
    depth = 1.0 + 0.04 * np.cos(x) + 0.02 * np.cos(y) - bed
    options = {"depth": depth, "bed": bed, "dx": 2.0, "rough": 0.03, "device": device}
    explicit(**options, duration=1.0, cap=60.0)
    ref, _, ref_steps = explicit(
        **options, duration=duration, cap=0.05, sample_every=16.0
    )
    print("reference steps", ref_steps, flush=True)
    print(
        "method  dt  steps  iterations  seconds  final_rmse_m  sampled_rmse_m  max_abs_m  volume_error_m3  max_residual_fraction"
    )
    for dt in (None, *dts):
        if dt is not None and (not np.isfinite(dt) or dt <= 0.0):
            raise ValueError("The implicit timesteps must be positive")
        for use_mg in (True, False) if dt else (False,):
            wall = []
            if dt:
                steps = round(duration / dt)
                if not np.isclose(steps * dt, duration) or not np.isclose(
                    round(16.0 / dt) * dt, 16.0
                ):
                    raise ValueError("Timestep must divide the test duration")
                model = ImplicitBasin(**options, dt=dt, multigrid=use_mg)
            try:
                if dt:
                    model.run(depth, 1)
                for _ in range(repeats):
                    if dt:
                        final, seconds, it, fraction = model.run(depth, steps)
                    else:
                        final, seconds, steps = explicit(
                            **options, duration=duration, cap=60.0
                        )
                        it, fraction = 0, 0.0
                    wall.append(seconds)
                if dt:
                    series, _, _, _ = model.run(
                        depth, steps, sample_every=round(16.0 / dt)
                    )
                else:
                    series, _, _ = explicit(
                        **options, duration=duration, cap=60.0, sample_every=16.0
                    )
            except ArithmeticError as error:
                print("failed", "mg" if use_mg else "diagonal", dt, error, flush=True)
                continue
            label = "mg" if use_mg else "diagonal" if dt else "explicit"
            final_rmse = np.sqrt(np.mean((final - ref[-1]) ** 2))
            sampled_rmse = np.sqrt(np.mean((series - ref) ** 2))
            max_error = np.max(np.abs(series - ref))
            volume_error = options["dx"] ** 2 * (final - depth).sum()
            print(
                label,
                dt,
                steps,
                it,
                round(median(wall), 6),
                f"{final_rmse:.5g}",
                f"{sampled_rmse:.5g}",
                f"{max_error:.5g}",
                f"{volume_error:.5g}",
                round(fraction, 3),
                flush=True,
            )


if __name__ == "__main__":
    wp.init()
    compare(device="cuda:0" if wp.is_cuda_available() else "cpu")
