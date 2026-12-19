"""Local two-dimensional Taylor predictor for the experimental MUSCL–Hancock scheme."""

from typing import Any

import warp as wp
from floodwarp.grid_metrics import cell_size
from floodwarp.hancock_tiles import channel_kernel, scheduled_span, scheduled_index, scheduled_kernel
from floodwarp.fv2_kernels import (
    DIRECTIONAL_CONTROL_SIZE, X_SIGNAL_RATE, Y_SIGNAL_RATE,
    slope, warp_cfl_extremum, wet_inverse,
)


@wp.func
def predictor_cfl(h: wp.float64, u: wp.float64, v: wp.float64, dx: wp.float64, dy: wp.float64,
                  g: wp.float64, cfl: wp.float64, ctrl: wp.array(dtype=wp.float64), metric_count: int):
    c = wp.sqrt(g * h)
    # On a uniform square grid all lanes divide by the same positive width.
    # Reduce first and keep the two original FP64 divisions in the winning lane.
    if metric_count == 0 and dx == dy and ctrl.shape[0] != DIRECTIONAL_CONTROL_SIZE:
        speed = warp_cfl_extremum(wp.max(wp.abs(u) + c, wp.abs(v) + c), True)
        if speed >= wp.float64(0.0):
            wp.atomic_min(ctrl, 17, wp.float64(0.5) * cfl / (speed / dx))
        return
    # Graded widths must be applied before the warp shuffle.
    if ctrl.shape[0] == DIRECTIONAL_CONTROL_SIZE:
        x = warp_cfl_extremum((wp.abs(u) + c) / dx, True)
        y = warp_cfl_extremum((wp.abs(v) + c) / dy, True)
        if x >= wp.float64(0.0):
            wp.atomic_max(ctrl, X_SIGNAL_RATE, x)
        if y >= wp.float64(0.0):
            wp.atomic_max(ctrl, Y_SIGNAL_RATE, y)
    else:
        rate = warp_cfl_extremum(wp.max((wp.abs(u) + c) / dx, (wp.abs(v) + c) / dy), True)
        if rate >= wp.float64(0.0):
            wp.atomic_min(ctrl, 17, wp.float64(0.5) * cfl / rate)


@wp.func
def predict_cell(
    k: int,
    x: wp.vec4d,
    y: wp.vec4d,
    q: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    active: wp.array(dtype=wp.int32),
    fallback: wp.array(dtype=wp.uint8),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mixed_predictor: int,
    metric_count: int,
):
    base = q[k]
    h = base[0]
    zero = wp.float64(0.0)
    sx[k] = x
    sy[k] = y
    fallback[k] = wp.uint8(0)
    if h <= dry or active[k] == 0:
        out[k] = base
        inverse_mid[k] = inverse[k]
        return
    u = base[1] * inverse[k]
    v = base[2] * inverse[k]

    dt = wp.float64(0.5) * ctrl[2]
    dhx = (x[0] - x[1]) / dx
    dhy = (y[0] - y[1]) / dy
    dh = -dt * (u * dhx + v * dhy + h * (x[2] / dx + y[3] / dy))
    du = wp.float64(0.0)
    dv = wp.float64(0.0)
    if mixed_predictor != 0:
        u32 = wp.float32(u)
        v32 = wp.float32(v)
        ix = wp.float32(wp.float64(1.0) / dx)
        iy = wp.float32(wp.float64(1.0) / dy)
        adv_u = u32 * (wp.float32(x[2]) * ix) + v32 * (wp.float32(y[2]) * iy)
        adv_v = u32 * (wp.float32(x[3]) * ix) + v32 * (wp.float32(y[3]) * iy)
        if ix > wp.float32(0.0) and iy > wp.float32(0.0) and wp.isfinite(adv_u) and wp.isfinite(adv_v):
            du = -dt * (wp.float64(adv_u) + g * x[0] / dx)
            dv = -dt * (wp.float64(adv_v) + g * y[0] / dy)
        else:
            mixed_predictor = 0
    if mixed_predictor == 0:
        du = -dt * (u * x[2] / dx + v * y[2] / dy + g * x[0] / dx)
        dv = -dt * (u * x[3] / dx + v * y[3] / dy + g * y[0] / dy)
    candidate = base + wp.vec3d(dh, u * dh + h * du, v * dh + h * dv)
    # Nonconservative midpoint is a trace predictor only. All accepted
    # transport is the single, shared conservative face flux.
    excursion = wp.float64(0.5) * wp.max(wp.abs(x[0] - x[1]), wp.abs(y[0] - y[1]))
    # Store a single midpoint and reciprocal for each cell. In the
    # fallback branch the unchanged centre replaces the rejected trace.
    valid = wp.isfinite(candidate)
    if not valid or candidate[0] <= dry + excursion:
        out[k] = base
        inverse_mid[k] = inverse[k]
        if not valid:
            wp.atomic_min(ctrl, 7, wp.float64(-1.0))
        else:
            fallback[k] = wp.uint8(1)
            sx[k] = wp.vec4d(zero)
            sy[k] = wp.vec4d(zero)
    else:
        out[k] = candidate
        inverse_mid[k] = wet_inverse(candidate[0], dry)
    # A pressure trial supplies its own advective and acoustic bounds.
    if cfl > zero:
        predictor_cfl(h, u, v, dx, dy, g, cfl, ctrl, metric_count)


@scheduled_kernel
def predict(
    q: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    active: wp.array(dtype=wp.int32),
    fallback: wp.array(dtype=wp.uint8),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mixed_predictor: int,
    nx: int, metrics: wp.array(dtype=wp.vec3d), work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    size = cell_size(metrics, k, nx, dx, dy)
    predict_cell(
        k, sx[k], sy[k], q, out, inverse, inverse_mid, sx, sy, active, fallback, ctrl,
        size[0], size[1], g, dry, cfl, mixed_predictor, metrics.shape[0],
    )


@scheduled_kernel
def slopes_predict(
    q: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    active: wp.array(dtype=wp.int32),
    fallback: wp.array(dtype=wp.uint8),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mixed_predictor: int,
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    mc: int,
    types_x: wp.array(dtype=wp.int32),
    types_y: wp.array(dtype=wp.int32),
    free_slope: int,
    metrics: wp.array(dtype=wp.vec3d), work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    size = cell_size(metrics, k, nx, dx, dy)
    x = slope(k, 0, q, inverse, flags, bed, active, types_x, nx, ny, dry, mc, free_slope, mixed_predictor, metrics)
    y = slope(k, 1, q, inverse, flags, bed, active, types_y, nx, ny, dry, mc, free_slope, mixed_predictor, metrics)
    predict_cell(k, x, y, q, out, inverse, inverse_mid, sx, sy, active, fallback, ctrl,
                 size[0], size[1], g, dry, cfl, mixed_predictor, metrics.shape[0])


@channel_kernel
def adaptive_predict(
    q: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    active: wp.array(dtype=wp.int32),
    fallback: wp.array(dtype=wp.uint8),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    types_x: wp.array(dtype=wp.int32),
    types_y: wp.array(dtype=wp.int32),
    metrics: wp.array(dtype=wp.vec3d), work: Any,
):
    span = scheduled_span(wp.tid(), q.shape[0], work)
    for thread in range(span[0], span[1], span[2]):
        k = scheduled_index(thread, work)
        if k < 0:
            continue
        # A dry centre has two zero slopes and no CFL contribution. Keep its
        # real depth so a positive film can still feed the face solver.
        if q[k][0] <= dry or active[k] == 0:
            out[k] = q[k]
            inverse_mid[k] = wp.float64(0.0)
            sx[k] = wp.vec4d(wp.float64(0.0))
            sy[k] = wp.vec4d(wp.float64(0.0))
            fallback[k] = wp.uint8(0)
            continue
        # Compile the default FP64 predictor without the mixed-advection branches.
        size = cell_size(metrics, k, nx, dx, dy)
        x = slope(k, 0, q, inverse, flags, bed, active, types_x, nx, ny, dry, 2, 1, 0, metrics)
        y = slope(k, 1, q, inverse, flags, bed, active, types_y, nx, ny, dry, 2, 1, 0, metrics)
        # Zero reconstruction makes the Taylor increment exactly zero. Uniform
        # wet cells still constrain both characteristic speeds, even at rest.
        if x == wp.vec4d(wp.float64(0.0)) and y == wp.vec4d(wp.float64(0.0)):
            v = q[k]
            inv = inverse[k]
            out[k] = v
            inverse_mid[k] = inv
            sx[k] = x
            sy[k] = y
            fallback[k] = wp.uint8(0)
            predictor_cfl(v[0], v[1] * inv, v[2] * inv, size[0], size[1], g, cfl, ctrl, metrics.shape[0])
            continue
        predict_cell(k, x, y, q, out, inverse, inverse_mid, sx, sy, active, fallback, ctrl,
                     size[0], size[1], g, dry, cfl, 0, metrics.shape[0])
