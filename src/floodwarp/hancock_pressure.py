# SPDX-License-Identifier: AGPL-3.0-only
"""Semi-implicit full-SWE step for the native uniform Hancock raster.

The trial starts and ends in the existing source and accounting kernels.
Only gravity is implicit. Interior mass fluxes include the advective
momentum predictor. The corrected shared mass flux transports both
components of velocity. Explicit HLL faces enter the same continuity RHS.
"""

import warp as wp

from floodwarp import fv2_kernels as fv
from floodwarp._surface_pressure import (
    FAILED,
    TOTAL_ITERS,
    WORST_RATIO_SQ,
    SurfacePressure,
    _action,
    _diagonal,
    _Level,
)
from floodwarp.fv1_plus_kernels import predict_cell, predictor_cfl
from floodwarp.hancock_tiles import CPU_BATCH, serial_launch

ITERATIONS = 18
MAX_RESIDUAL_SQ = 19
LINEAR_RETRIES = 20
PRESSURE_STEPS = 21
CHEBYSHEV_SWEEPS = 22
CONTROL_SIZE = 23
LOCAL_STEPS = 23
LOCAL_CELLS = 24
LOCAL_PEAK = 25
LOCAL_CONTROL_SIZE = 26

# For D = diag(A), the absolute row sums of I - inv(D) A are 1 - 1/D.
# If max(D) <= 5/3 these are <= 0.4. Fourteen Chebyshev steps bound
# ||r||/||b|| by sqrt(5/3)/T_14(1/0.4) < 7.7e-10 for a zero start.
_RADIUS = 0.4
_DEGREE = 14
# Most accepted gravity steps have max(D) near 4.6. The same bound for
# max(D) <= 1/(1-0.79) gives sqrt(1/0.21)/T_32(1/0.79) < 5.3e-10.
_WIDE_RADIUS = 0.79
_WIDE_DEGREE = 32

# Screen for at least a fourfold timestep gain. At gravity Courant 2,
# half C^2 times a surface second difference estimates the directional
# change in depth. Limit this indicator to 0.1% of peak depth.
_GAIN_SQ = 16.0
_MAX_CURVATURE = 5.0e-4


@wp.func
def in_band(i: int, mask: wp.array(dtype=wp.uint8)):
    if mask.shape[0] != 0 and i >= 0:
        return mask[i] != wp.uint8(0)
    return False


@wp.func
def interior_slope(
    i: int,
    offset: int,
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    dry: wp.float64,
):
    # Active interior on a uniform grid. Source splitting clears the
    # compression flags. The speed gates keep them clear during substeps.
    a = i - offset
    b = i + offset
    v = q[i]
    zero = wp.vec4d(wp.float64(0.0))
    if wp.min(q[a][0], q[b][0]) <= dry:
        return zero
    if q[a] == v and q[b] == v and bed[a] == bed[i] and bed[b] == bed[i]:
        return zero
    geometry = fv.surface_bed_slopes(
        bed[i] - bed[a], bed[b] - bed[i], v[0] - q[a][0], q[b][0] - v[0], 1
    )
    if wp.abs(geometry[0] - geometry[1]) >= wp.float64(2.0) * v[0]:
        return zero
    u = v[1] * inverse[i]
    w = v[2] * inverse[i]
    return wp.vec4d(
        geometry[0],
        geometry[1],
        fv.limited(u - q[a][1] * inverse[a], q[b][1] * inverse[b] - u, 1),
        fv.limited(w - q[a][2] * inverse[a], q[b][2] * inverse[b] - w, 1),
    )


@wp.func
def predict_uniform(
    i: int,
    q: wp.array(dtype=wp.vec3d),
    predicted: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    fallback: wp.array(dtype=wp.uint8),
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    tx: wp.array(dtype=wp.int32),
    ty: wp.array(dtype=wp.int32),
    metrics: wp.array(dtype=wp.vec3d),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    dx: wp.float64,
    dry: wp.float64,
    gravity: wp.float64,
    cfl: wp.float64,
):
    zero = wp.float64(0.0)
    x = wp.vec4d(zero)
    y = wp.vec4d(zero)
    wet = active[i] != 0 and q[i][0] > dry
    if wet:
        if (
            i % nx > 0
            and i % nx < nx - 1
            and i >= nx
            and i + nx < q.shape[0]
            and active[i - 1] != 0
            and active[i + 1] != 0
            and active[i - nx] != 0
            and active[i + nx] != 0
        ):
            x = interior_slope(i, 1, q, inverse, bed, dry)
            y = interior_slope(i, nx, q, inverse, bed, dry)
        else:
            # Preserve one-sided open boundary reconstruction, including holes.
            x = fv.slope(
                i, 0, q, inverse, flags, bed, active, tx, nx, ny, dry, 1, 1, 0, metrics
            )
            y = fv.slope(
                i, 1, q, inverse, flags, bed, active, ty, nx, ny, dry, 1, 1, 0, metrics
            )
    if x == wp.vec4d(zero) and y == wp.vec4d(zero):
        predicted[i] = q[i]
        inverse_mid[i] = inverse[i]
        sx[i] = x
        sy[i] = y
        fallback[i] = wp.uint8(0)
        if wet and cfl > zero:
            predictor_cfl(
                q[i][0],
                q[i][1] * inverse[i],
                q[i][2] * inverse[i],
                dx,
                dx,
                gravity,
                cfl,
                ctrl,
                0,
            )
        return
    predict_cell(
        i,
        x,
        y,
        q,
        predicted,
        inverse,
        inverse_mid,
        sx,
        sy,
        active,
        fallback,
        ctrl,
        dx,
        dx,
        gravity,
        dry,
        cfl,
        0,
        0,
    )


@wp.kernel(enable_backward=False)
def predict_advection(
    q: wp.array(dtype=wp.vec3d),
    predicted: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    fallback: wp.array(dtype=wp.uint8),
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    tx: wp.array(dtype=wp.int32),
    ty: wp.array(dtype=wp.int32),
    metrics: wp.array(dtype=wp.vec3d),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    dx: wp.float64,
    dry: wp.float64,
    gravity: wp.float64,
    cfl: wp.float64,
    mask: wp.array(dtype=wp.uint8),
    signals: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i == 0:
        # The screen already visits every wet cell, including the band.
        # The largest speed and largest depth can occur in different cells.
        rate = wp.max(signals[4] / cfl, wp.sqrt(gravity * signals[0]) / wp.float64(2.0))
        ctrl[17] = wp.min(ctrl[17], dx / rate)
    if in_band(i, mask):
        # Each substep has its own reconstruction and explicit CFL test.
        return
    predict_uniform(
        i,
        q,
        predicted,
        inverse,
        inverse_mid,
        fallback,
        flags,
        bed,
        active,
        sx,
        sy,
        tx,
        ty,
        metrics,
        ctrl,
        nx,
        ny,
        dx,
        dry,
        gravity,
        wp.float64(0.0),
    )


@wp.func
def surface_jump(
    a: int, b: int, q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64)
):
    return (q[b][0] - q[a][0]) + (bed[b] - bed[a])


@wp.func
def smooth_pair(
    ha: wp.float64, hb: wp.float64, jump: wp.float64, dz: wp.float64, dry: wp.float64
):
    minimum = wp.min(ha, hb)
    return (
        minimum > dry
        and wp.abs(jump) < wp.float64(0.05) * minimum
        and wp.abs(dz) < minimum
    )


@wp.func
def screen_depth(
    a: int,
    b: int,
    previous: int,
    q: wp.array(dtype=wp.vec3d),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    dry: wp.float64,
):
    ha = q[a][0]
    hb = q[b][0]
    dz = bed[b] - bed[a]
    jump = hb - ha + dz
    if smooth_pair(ha, hb, jump, dz, dry):
        # Even a small jump can hide a poorly resolved front. Fold the
        # curvature test into the existing max reduction. For deep stencils
        # the comparison below is exactly |second difference| <= tol*h_max.
        # Shallow stencils below h_max/gain^2 do not set the global step.
        if previous >= 0 and active[previous] != 0 and q[previous][0] > dry:
            curvature = wp.abs(jump - surface_jump(previous, a, q, bed))
            depth = wp.min(q[previous][0], wp.min(ha, hb))
            return wp.min(
                depth, curvature * wp.float64(1.0 / (_MAX_CURVATURE * _GAIN_SQ))
            )
        return wp.float64(0.0)
    # Only water above the shared sill can impose a front CFL.
    return wp.max(ha - wp.max(dz, wp.float64(0.0)), hb + wp.min(dz, wp.float64(0.0)))


@wp.kernel(enable_backward=False)
def screen(
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    tx: wp.array(dtype=wp.int32),
    ty: wp.array(dtype=wp.int32),
    nx: int,
    dry: wp.float64,
    g: wp.float64,
    signals: wp.array(dtype=wp.float64),
    exposure: wp.array(dtype=wp.float64),
    mask: wp.array(dtype=wp.uint8),
):
    # Estimate whether removing the gravity restriction can amortize PCG.
    # These estimates select the method only. Both paths still evaluate
    # their own trial fluxes and enforce their actual stability bounds.
    i = wp.tid()
    if mask.shape[0] != 0:
        mask[i] = wp.uint8(0)
    if active[i] == 0:
        if exposure.shape[0] != 0:
            exposure[i] = wp.float64(0.0)
        return
    h = q[i][0]
    w = i + i / nx
    exposed = wp.float64(0.0)
    if tx[w] >= 2 or tx[w + 1] >= 2 or ty[i] >= 2 or ty[i + nx] >= 2:
        exposed = h
    if (i + 1) % nx != 0 and active[i + 1] != 0:
        west = wp.where(i % nx != 0, i - 1, -1)
        exposed = wp.max(exposed, screen_depth(i, i + 1, west, q, bed, active, dry))
    if i + nx < q.shape[0] and active[i + nx] != 0:
        exposed = wp.max(exposed, screen_depth(i, i + nx, i - nx, q, bed, active, dry))
    if exposure.shape[0] != 0:
        exposure[i] = exposed
    speed = (wp.abs(q[i][1]) + wp.abs(q[i][2])) * inverse[i]
    if h > dry and speed > wp.float64(0.0):
        fv.cfl_atomic_max(signals, 4, speed)
    if speed * speed > wp.float64(0.25) * g * h:
        # Keep the explicit shock-capturing step at high local Froude number.
        wp.atomic_max(signals, 2, wp.float64(1.0))
    fv.cfl_atomic_max(signals, 0, h)
    fv.cfl_atomic_max(signals, 1, wp.max(g * exposed, wp.float64(0.25) * speed * speed))


@wp.kernel(enable_backward=False)
def select_step(
    maximum_dt: wp.float64,
    signals: wp.array(dtype=wp.float64),
    condition: wp.array(dtype=wp.int32),
    g: wp.float64,
    dx: wp.float64,
    cfl: wp.float64,
    dry: wp.float64,
    candidate: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    enabled: wp.array(dtype=wp.int32),
):
    # Require a potential fourfold timestep increase over the gravity CFL.
    # A short reporting interval alone does not change the integrator.
    cap = wp.float64(0.5) * cfl * dx / maximum_dt
    condition[0] = int(
        signals[2] == wp.float64(0.0)
        and signals[0] > dry
        and g * signals[0] >= wp.float64(_GAIN_SQ) * wp.max(cap * cap, signals[1])
    )
    if candidate.shape[0] != 0:
        counts[0] = 0
        counts[1] = 0
        enabled[0] = 0
        candidate[0] = int(
            condition[0] == 0
            and signals[2] == wp.float64(0.0)
            and signals[0] > dry
            and g * signals[0] >= wp.float64(_GAIN_SQ) * cap * cap
        )


@wp.kernel(enable_backward=False)
def assemble_faces(
    q: wp.array(dtype=wp.vec3d),
    predicted: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    slope: wp.array(dtype=wp.vec4d),
    types: wp.array(dtype=wp.int32),
    stages: wp.array(dtype=wp.float64),
    series: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.vec3d),
    pressure: wp.array(dtype=wp.vec2d),
    links: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    axis: int,
    dx: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mode: int,
    metrics: wp.array(dtype=wp.vec3d),
    mask: wp.array(dtype=wp.uint8),
):
    face = wp.tid()
    pair = fv.indices(face, axis, nx, ny)
    a = pair[0]
    b = pair[1]
    left = a >= 0 and active[wp.max(a, 0)] != 0
    right = b >= 0 and active[wp.max(b, 0)] != 0
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    if a >= 0:
        links[a] = zero
    if in_band(a, mask) or in_band(b, mask):
        # The band owns this integral, including its pressure references.
        return
    if left and right:
        jump = surface_jump(a, b, q, bed)
        # Resolve fronts, large surface jumps and exposed bed steps with
        # hydrostatic contact-HLL under its original gravity-wave CFL.
        if (
            smooth_pair(q[a][0], q[b][0], jump, bed[b] - bed[a], dry)
            and wp.min(predicted[a][0], predicted[b][0]) > dry
        ):
            tau = half * ctrl[2] / dx
            depth = half * (predicted[a][0] + predicted[b][0])
            scale = tau * g * depth
            # Remove the predictor's explicit pressure kick. Apply it
            # once at the shared face using the solved surface instead.
            momentum = half * (predicted[a][axis + 1] + predicted[b][axis + 1])
            momentum += half * tau * g * (q[a][0] * slope[a][0] + q[b][0] * slope[b][0])
            # Upwind the unresolved part of the free-surface jump. A flat
            # surface at rest has zero mass flux even on a sloping bed.
            residual = jump - half * (slope[a][0] + slope[b][0])
            value = momentum - half * wp.abs(momentum / depth) * residual - scale * jump
            links[a] = scale * tau
            flux[face] = wp.vec3d(value, zero, zero)
            return
    elif types[face] <= 1:
        # Wall pressure is filled from the corrected midpoint below.
        flux[face] = wp.vec3d(zero)
        pressure[face] = wp.vec2d(zero)
        return
    fv.solve_face(
        face,
        predicted,
        inverse,
        bed,
        active,
        slope,
        types,
        stages,
        series,
        ctrl,
        flux,
        pressure,
        nx,
        ny,
        axis,
        dx,
        g,
        dry,
        cfl,
        mode,
        1,
        1,
        0,
        metrics,
    )


@wp.kernel(enable_backward=False)
def assemble_system(
    level: _Level,
    fx: wp.array(dtype=wp.vec3d),
    fy: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    b: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    valid: wp.array(dtype=wp.int32),
    signals: wp.array(dtype=wp.float64),
    mask: wp.array(dtype=wp.uint8),
):
    i = wp.tid()
    nx = level.width
    total = wp.float64(1.0) + level.east[i] + level.north[i]
    if i % nx != 0:
        total += level.east[i - 1]
    if i >= nx:
        total += level.north[i - nx]
    level.inverse[i] = wp.float64(1.0) / total
    fv.cfl_atomic_max(signals, 3, total)
    value = wp.float64(0.0)
    accept = ctrl[2] <= ctrl[17] and ctrl[7] == wp.float64(0.0)
    if i == 0:
        valid[0] = int(accept)
    if active[i] != 0 and accept and not in_band(i, mask):
        w = i + i / nx
        value = (ctrl[2] / dx) * (
            (fx[w][0] - fx[w + 1][0]) + (fy[i][0] - fy[i + nx][0])
        )
    # Zero start makes trial rejection, graph replay and restarts independent
    # of the previous scratch contents. Uncoupled rows are identity rows.
    delta[i] = wp.float64(0.0)
    b[i] = value
    level.rhs[i] = value


@wp.kernel(enable_backward=False)
def select_chebyshev(
    signals: wp.array(dtype=wp.float64),
    again: wp.array(dtype=wp.int32),
    selected: wp.array(dtype=wp.int32),
    wide: wp.array(dtype=wp.int32),
):
    n = 0
    if again[0] != 0:
        if signals[3] <= wp.float64(1.0) / (wp.float64(1.0) - wp.float64(_RADIUS)):
            n = _DEGREE
        elif wide.shape[0] != 0 and signals[3] <= wp.float64(1.0) / (
            wp.float64(1.0) - wp.float64(_WIDE_RADIUS)
        ):
            n = _WIDE_DEGREE
    selected[0] = n
    if wide.shape[0] != 0:
        wide[0] = int(n == _WIDE_DEGREE)


# Contiguous, disjoint buffers. Expose the unit strides to both compilers.
# As in multigrid._neighbors, row-end east links are identically zero.
@wp.func_native("""
    const double* __restrict__ e = east.data;
    const double* __restrict__ n = north.data;
    const double* __restrict__ d = inverse.data;
    const double* __restrict__ b = rhs.data;
    const double* __restrict__ x = current.data;
    double* __restrict__ y = previous.data;
    const int count = current.shape.dims[0];
    for (int i = first; i < last; ++i) {
        double sum = 0.0;
        if (i > 0) sum += e[i-1] * x[i-1];
        if (i+1 < count) sum += e[i] * x[i+1];
        if (i >= width) sum += n[i-width] * x[i-width];
        if (i < count-width) sum += n[i] * x[i+width];
        const double update = d[i] * (b[i] + sum);
        y[i] = update + (weight-1.0) * (update-y[i]);
    }
""")
def _sweep(
    first: int,
    last: int,
    east: wp.array(dtype=wp.float64),
    north: wp.array(dtype=wp.float64),
    inverse: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    width: int,
    current: wp.array(dtype=wp.float64),
    previous: wp.array(dtype=wp.float64),
    weight: wp.float64,
): ...


@wp.kernel(enable_backward=False, grid_stride=False)
def chebyshev(
    level: _Level,
    x: wp.array(dtype=wp.float64),
    previous: wp.array(dtype=wp.float64),
    weight: wp.float64,
):
    size = wp.where(serial_launch(), CPU_BATCH, 1)
    first = wp.tid() * size
    _sweep(
        first,
        first + wp.min(size, x.shape[0] - first),
        level.east,
        level.north,
        level.inverse,
        level.rhs,
        level.width,
        x,
        previous,
        weight,
    )


@wp.func
def half_force(
    a: int,
    b: int,
    link: wp.float64,
    q: wp.array(dtype=wp.vec3d),
    bed: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
):
    if link > wp.float64(0.0):
        return link * (
            surface_jump(a, b, q, bed) + wp.float64(0.5) * (delta[b] - delta[a])
        )
    return wp.float64(0.0)


@wp.kernel(enable_backward=False)
def midpoint(
    q: wp.array(dtype=wp.vec3d),
    predicted: wp.array(dtype=wp.vec3d),
    bed: wp.array(dtype=wp.float64),
    level: _Level,
    delta: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    g: wp.float64,
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    valid: wp.array(dtype=wp.int32),
    mask: wp.array(dtype=wp.uint8),
):
    # The predictor can be far outside its CFL on the initial attempt.
    # It must not tighten the retry bound using a rejected midpoint.
    if valid[0] == 0:
        return
    i = wp.tid()
    level.rhs[i] = b[i] - _action(i, level, delta)
    if in_band(i, mask):
        return
    nx = level.width
    # An isolated row (including every dry cell) has the exact solution
    # b[i]. Do not interpret iterative roundoff there as a negative film.
    change = wp.where(level.inverse[i] == wp.float64(1.0), b[i], delta[i])
    h = q[i][0] + wp.float64(0.5) * change
    u = wp.float64(0.0)
    v = wp.float64(0.0)
    if q[i][0] > dry and h > dry:
        x = half_force(i, i + 1, level.east[i], q, bed, delta)
        y = half_force(i, i + nx, level.north[i], q, bed, delta)
        if i % nx != 0:
            x += half_force(i - 1, i, level.east[i - 1], q, bed, delta)
        if i >= nx:
            y += half_force(i - nx, i, level.north[i - nx], q, bed, delta)
        kick = wp.float64(0.5) * ctrl[2] * g * q[i][0] / dx
        u = (predicted[i][1] + kick * sx[i][0] - x * dx / ctrl[2]) / h
        v = (predicted[i][2] + kick * sy[i][0] - y * dx / ctrl[2]) / h
        speed = wp.abs(u) + wp.abs(v)
        if speed > wp.float64(0.0):
            fv.cfl_atomic_min(ctrl, 17, dx * cfl / speed)
    if h < wp.float64(0.0) or not wp.isfinite(h + u + v):
        fv.cfl_atomic_min(ctrl, 17, ctrl[2] * wp.float64(0.5))
    # The Euler bed term uses Hancock's original predicted centre depth.
    predicted[i] = wp.vec3d(predicted[i][0], u, v)


@wp.kernel(enable_backward=False)
def check_pressure(
    ctrl: wp.array(dtype=wp.float64),
    stats: wp.array(dtype=wp.float64),
    polynomial: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
):
    ctrl[ITERATIONS] += stats[TOTAL_ITERS]
    ctrl[CHEBYSHEV_SWEEPS] += wp.float64(polynomial[0])
    if stats[FAILED] != wp.float64(0.0):
        ctrl[LINEAR_RETRIES] += wp.float64(1.0)
        ctrl[17] = wp.min(ctrl[17], wp.float64(0.5) * ctrl[2])
    elif ctrl[2] <= ctrl[17] and ctrl[7] == wp.float64(0.0):
        ctrl[PRESSURE_STEPS] += wp.float64(1.0)
        ctrl[MAX_RESIDUAL_SQ] = wp.max(ctrl[MAX_RESIDUAL_SQ], stats[WORST_RATIO_SQ])
        if counts.shape[0] != 0 and counts[0] > 0:
            ctrl[LOCAL_STEPS] += wp.float64(1.0)
            ctrl[LOCAL_CELLS] += wp.float64(counts[0])
            ctrl[LOCAL_PEAK] = wp.max(ctrl[LOCAL_PEAK], wp.float64(counts[0]))


@wp.kernel(enable_backward=False)
def correct_faces(
    q: wp.array(dtype=wp.vec3d),
    mid: wp.array(dtype=wp.vec3d),
    bed: wp.array(dtype=wp.float64),
    slope: wp.array(dtype=wp.vec4d),
    flux: wp.array(dtype=wp.vec3d),
    pressure: wp.array(dtype=wp.vec2d),
    links: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    types: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    axis: int,
    dx: wp.float64,
    g: wp.float64,
    mask: wp.array(dtype=wp.uint8),
):
    face = wp.tid()
    if ctrl[2] > ctrl[17] or ctrl[7] != wp.float64(0.0):
        return
    pair = fv.indices(face, axis, nx, ny)
    a = pair[0]
    b = pair[1]
    half = wp.float64(0.5)
    if a < 0 or links[wp.max(0, a)] == wp.float64(0.0):
        if in_band(a, mask) or in_band(b, mask):
            return
        left_active = a >= 0 and active[wp.max(0, a)] != 0
        right_active = b >= 0 and active[wp.max(0, b)] != 0
        if left_active != right_active and types[face] <= 1:
            cell = wp.where(left_active, a, b)
            wall_h = q[cell][0] + half * delta[cell]
            wall = wp.vec3d(wp.float64(0.0))
            wall[axis + 1] = half * g * wall_h * wall_h
            flux[face] = wall
            pressure[face] = wp.vec2d(half * g * mid[cell][0] * mid[cell][0])
        return
    increment = delta[b] - delta[a]
    water = flux[face][0] - links[a] * (dx / ctrl[2]) * increment
    donor = wp.where(water >= wp.float64(0.0), a, b)
    side = wp.where(donor == a, half, -half)
    u = mid[donor][1] + side * slope[donor][2]
    v = mid[donor][2] + side * slope[donor][3]
    left = q[a][0] + half * delta[a]
    right = q[b][0] + half * delta[b]
    p = wp.float64(0.25) * g * (left * left + right * right)
    # The common Euler update subtracts g*h_pred*slope_eta at the cell
    # centre. These two references exactly cancel it between opposing
    # implicit faces, leaving the centred pressure flux plus bed force.
    ha = mid[a][0] + half * slope[a][0]
    hb = mid[b][0] - half * slope[b][0]
    # Evaluate the net surface force directly so exactly level water
    # produces two copies of p even with unequal depths. Factored square
    # differences also keep a zero correction exact under CUDA FMA.
    jump = surface_jump(a, b, q, bed) + half * increment
    force = wp.float64(0.25) * g * (left + right) * jump
    f = wp.vec3d(water, water * u, water * v)
    f[axis + 1] += p
    flux[face] = f
    pressure[face] = wp.vec2d(
        p - force + half * g * (ha - left) * (ha + left),
        p + force + half * g * (hb - right) * (hb + right),
    )


class HancockPressure(SurfacePressure):
    """Pressure hierarchy with stable addresses across retries and graph launches."""

    def __init__(self, solver, *, local_switching=False):
        super().__init__(solver._shape, solver.device, max_levels=4)
        self.signals = wp.zeros(5, dtype=wp.float64, device=self.device)
        self.selected = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.valid = wp.empty_like(self.selected)
        self.polynomial = wp.empty_like(self.selected)
        self.wide = wp.empty_like(self.selected) if local_switching else None
        self._commands = {}
        self.sweep_threads = self.count
        if self.device.is_cpu:
            self.sweep_threads = (self.count + CPU_BATCH - 1) // CPU_BATCH
        self.local = None
        if local_switching:
            from floodwarp.hancock_local import LocalHancock

            self.local = LocalHancock(solver, self)

    def launch(self, kernel, *args, dim=None):
        # A host-driven step reuses the same arrays and scalar parameters
        # across sweeps, substeps and trials. Keep their Warp launch commands
        # per model. A replaced forcing array or changed scalar is a new key.
        dim = self.count if dim is None else dim
        if not dim:
            return
        if self.device.is_capturing:
            wp.launch(kernel, dim=dim, inputs=args, device=self.device)
            return
        key = (kernel, dim, *args)
        command = self._commands.get(key)
        if command is None:
            if len(self._commands) >= 128:
                self._commands.clear()
            command = wp.launch(
                kernel, dim=dim, inputs=args, device=self.device, record_cmd=True
            )
            self._commands[key] = command
        command.launch()

    def preload(self):
        super().preload()
        if self.local is not None:
            wp.load_module(
                module=type(self.local).__module__,
                device=self.device,
                block_dim=1 if self.device.is_cpu else None,
            )
        wp.load_module(
            module=__name__,
            device=self.device,
            block_dim=1 if self.device.is_cpu else None,
        )

    def solve(self):
        # The zero initial guess lets both solvers reuse the RHS norm.
        self.check(0)
        self.launch(
            select_chebyshev,
            self.signals,
            self.again,
            self.polynomial,
            self.wide,
            dim=1,
        )
        # Avoid hierarchy refresh on zero RHS and rejected trials.
        wp.capture_if(
            self.polynomial,
            on_true=self._chebyshev,
            on_false=lambda: wp.capture_if(self.again, on_true=self.pcg),
        )

    def _chebyshev(self):
        # A fixed sequence avoids all per-iteration reductions. The first
        # iterate is D^-1 b, and each even iterate lands back in delta.
        self.launch(_diagonal, self.level)
        if self.wide is None:
            self._sweeps(_RADIUS, _DEGREE)
        else:
            wp.capture_if(
                self.wide,
                on_true=lambda: self._sweeps(_WIDE_RADIUS, _WIDE_DEGREE),
                on_false=lambda: self._sweeps(_RADIUS, _DEGREE),
            )

    def _sweeps(self, radius, degree):
        x, previous = self.level.x, self.delta
        weight = 1.0 / (1.0 - 0.5 * radius**2)
        for _ in range(1, degree):
            self.launch(
                chebyshev, self.level, x, previous, weight, dim=self.sweep_threads
            )
            x, previous = previous, x
            weight = 1.0 / (1.0 - 0.25 * radius**2 * weight)

    def enqueue(self, solver):
        f = solver._fields
        self.signals.zero_()
        self.launch(
            screen,
            solver._start,
            solver._inverse,
            f["bed"],
            f["active"],
            f["types_x"],
            f["types_y"],
            solver.nx,
            solver.dry_depth,
            solver.gravity,
            self.signals,
            self.ap if self.local is not None else None,
            self.local.band.mask if self.local is not None else None,
        )
        self.launch(
            select_step,
            solver.maximum_dt,
            self.signals,
            self.selected,
            solver.gravity,
            solver._dx,
            solver.cfl,
            solver.dry_depth,
            self.local.candidate if self.local is not None else None,
            self.local.band.counts if self.local is not None else None,
            self.local.enabled if self.local is not None else None,
            dim=1,
        )
        if self.local is not None:
            self.local.select(solver, self, _GAIN_SQ)
        wp.capture_if(
            self.selected,
            on_true=lambda: self._project(solver),
            on_false=lambda: solver._explicit_faces(solver._start, 0, True),
        )

    def _project(self, solver):
        f = solver._fields
        ctrl = solver.ctrl
        q = solver._start
        mid = solver._predicted
        nx, ny, dx = solver.nx, solver.ny, solver._dx
        g, dry, cfl = solver.gravity, solver.dry_depth, solver.cfl
        self.stats.zero_()
        mask = counts = None
        if self.local is not None:
            mask, counts = self.local.band.mask, self.local.band.counts
        self.launch(
            predict_advection,
            q,
            mid,
            solver._inverse,
            f["theta"],
            solver._predictor_fallback,
            solver._shock_flags,
            f["bed"],
            f["active"],
            *solver._slopes,
            f["types_x"],
            f["types_y"],
            solver._metrics,
            ctrl,
            nx,
            ny,
            dx,
            dry,
            g,
            cfl,
            mask,
            self.signals,
        )
        directions = (("x", self.level.east), ("y", self.level.north))
        if self.local is not None:
            wp.capture_if(
                self.local.enabled, on_true=lambda: self.local.enqueue(solver, self)
            )
        for axis, (name, links) in enumerate(directions):
            flux = solver._flux[0][axis]
            self.launch(
                assemble_faces,
                q,
                mid,
                f["theta"],
                f["bed"],
                f["active"],
                solver._slopes[axis],
                f["types_" + name],
                f["stages_" + name],
                solver._samples[axis],
                ctrl,
                flux,
                f["pressure_" + name],
                links,
                nx,
                ny,
                axis,
                dx,
                g,
                dry,
                cfl,
                solver._stage_momentum_mode,
                solver._metrics,
                mask,
                dim=flux.size,
            )
        self.launch(
            assemble_system,
            self.level,
            *solver._flux[0],
            f["active"],
            self.b,
            self.delta,
            ctrl,
            dx,
            self.valid,
            self.signals,
            mask,
        )
        self.solve()
        self.launch(
            midpoint,
            q,
            mid,
            f["bed"],
            self.level,
            self.delta,
            self.b,
            ctrl,
            dx,
            dry,
            cfl,
            g,
            *solver._slopes,
            self.valid,
            mask,
        )
        self.check(3)
        self.launch(check_pressure, ctrl, self.stats, self.polynomial, counts, dim=1)
        for axis, (name, links) in enumerate(directions):
            self.launch(
                correct_faces,
                q,
                mid,
                f["bed"],
                solver._slopes[axis],
                solver._flux[0][axis],
                f["pressure_" + name],
                links,
                self.delta,
                ctrl,
                f["types_" + name],
                f["active"],
                nx,
                ny,
                axis,
                dx,
                g,
                mask,
                dim=solver._flux[0][axis].size,
            )

    def report(self, ctrl):
        report = {
            "pressure_steps": int(ctrl[PRESSURE_STEPS]),
            "pressure_iterations": int(ctrl[ITERATIONS]),
            "pressure_chebyshev_sweeps": int(ctrl[CHEBYSHEV_SWEEPS]),
            "pressure_residual_fraction": float(ctrl[MAX_RESIDUAL_SQ]) ** 0.5,
            "pressure_retries": int(ctrl[LINEAR_RETRIES]),
        }
        if self.local is not None:
            from floodwarp.hancock_local import SUBSTEPS

            report.update(
                local_steps=int(ctrl[LOCAL_STEPS]),
                local_substeps=SUBSTEPS * int(ctrl[LOCAL_STEPS]),
                local_cell_steps=int(ctrl[LOCAL_CELLS]),
                local_peak_cells=int(ctrl[LOCAL_PEAK]),
            )
        return report
