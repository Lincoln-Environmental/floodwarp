"""Source-aware endpoint CFL depth envelope for limited-linear FV1."""

import warp as wp

from floodwarp.full_swe_kernels import fv1_minmod
from floodwarp.fv2_kernels import warp_cfl_extremum


@wp.kernel
def source_depth_intervals(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    rain: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    infiltration: wp.array(dtype=wp.float64),
    f0: wp.array(dtype=wp.float64),
    fd: wp.array(dtype=wp.float64),
    conductivity: wp.array(dtype=wp.float64),
    soil: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    depths: wp.array(dtype=wp.vec2d),
):
    """Bound the source-adjusted cell depth for every admissible step.

    :param q: Conservative state before the water-source update.
    :param active: Hydraulic mask in flattened cell order.
    :param rain: Background rainfall rate in each cell.
    :param multiplier: Spatial multiplier for the common hyetograph.
    :param infiltration: Constant infiltration capacity.
    :param f0: Initial exponential infiltration capacity.
    :param fd: Exponential infiltration decay depth.
    :param conductivity: Asymptotic exponential infiltration capacity.
    :param soil: Cumulative infiltration before the step.
    :param ctrl: FV1 control with the immutable maximum step and maximum
        rain rate on the current forcing interval.
    :param depths: Lower and upper post-source depth for each cell.
    """
    k = wp.tid()
    zero = wp.float64(0.0)
    depths[k] = wp.vec2d(zero)
    if active[k] == 0:
        return
    h = q[k][0]
    cap = ctrl[8]
    maximum_rain = rain[k] + multiplier[k] * ctrl[12]
    if h == zero and maximum_rain == zero:
        return
    capacity = infiltration[k] + conductivity[k]
    if f0[k] != conductivity[k]:
        capacity += (f0[k] - conductivity[k]) * wp.exp(-soil[k] / fd[k])
    # The FV1 source freezes capacity at the start of the step. The rain
    # average lies between the background rate and the knot-wise maximum.
    lower = wp.min(zero, rain[k] - capacity) * cap
    upper = wp.max(zero, maximum_rain - capacity) * cap
    # Allow for rounding when bounding the original add-then-subtract order.
    pad = wp.float64(1.7763568394002505e-15) * (h + cap * (maximum_rain + capacity))
    depths[k] = wp.vec2d(wp.max(zero, h + lower - pad), h + upper + pad)


@wp.func
def trace_depth_limit(
    k: int, depths: wp.array(dtype=wp.vec2d), bed: wp.array(dtype=wp.float64),
    types: wp.array(dtype=wp.int32), nx: int, ny: int, axis: int, dry: wp.float64,
):
    """Bound both positivity-limited traces before the hydrostatic cut.

    :param k: Flattened centre-cell index.
    :param depths: Post-source depth intervals. Inactive cells have zero depth.
    :param bed: Cell-centred terrain elevations.
    :param types: Boundary types on the same axis as the reconstruction.
    :param nx: Number of columns.
    :param ny: Number of rows.
    :param axis: Trace orientation, zero for x and one for y.
    :param dry: Threshold below which the depth trace is constant.
    """
    centre = depths[k]
    high = centre[1]
    if high <= dry:
        return high
    stride = wp.where(axis == 0, 1, nx)
    position = wp.where(axis == 0, k % nx, k / nx)
    length = wp.where(axis == 0, nx, ny)
    face = wp.where(axis == 0, k + k / nx, k)
    left = k - stride
    right = k + stride
    wet_left = position > 0 and depths[left][1] > dry
    wet_right = position + 1 < length and depths[right][1] > dry
    excursion = wp.float64(0.0)
    if wet_left and wet_right:
        dl = bed[k] - bed[left]
        dr = bed[right] - bed[k]
        dz = fv1_minmod(dl, dr)
        # Minmod is monotone in each argument. Bound the surface increment
        # with the endpoint differences, preserving the original grouping.
        lower = fv1_minmod((centre[0] - depths[left][1]) + dl,
                           (depths[right][0] - high) + dr)
        upper = fv1_minmod((high - depths[left][0]) + dl,
                           (depths[right][1] - centre[0]) + dr)
        excursion = wp.max(wp.abs(lower - dz), wp.abs(upper - dz))
    elif wet_left and types[face + stride] == 2:
        dz = bed[k] - bed[left]
        excursion = wp.max(wp.abs(((centre[0] - depths[left][1]) + dz) - dz),
                           wp.abs(((high - depths[left][0]) + dz) - dz))
    elif wet_right and types[face] == 2:
        dz = bed[right] - bed[k]
        excursion = wp.max(wp.abs(((depths[right][0] - high) + dz) - dz),
                           wp.abs(((depths[right][1] - centre[0]) + dz) - dz))
    # A rejected slope falls back to the centre depth. A retained slope
    # stays above the existing dry threshold at the shallower trace.
    return high + wp.min(wp.float64(0.5) * excursion, high - dry)


@wp.func
def stage_signal(
    stage: wp.float64, bed: wp.float64, momentum: wp.float64, velocity: wp.float64,
    gravity: wp.float64, dry: wp.float64, momentum_mode: int,
):
    """Bound a prescribed-stage endpoint for the two extrapolation closures.

    :param stage: Prescribed water-surface elevation.
    :param bed: Elevation of the interior cell at the prescribed-stage face.
    :param momentum: Pre-source interior normal unit discharge.
    :param velocity: Magnitude of the pre-source interior normal velocity.
    :param gravity: Gravitational acceleration.
    :param dry: Threshold below which ghost momentum is zero.
    :param momentum_mode: Index of the stage ghost closure.
    """
    depth = wp.max(wp.float64(0.0), stage - bed)
    speed = wp.float64(0.0)
    if depth > dry:
        speed = velocity
        if momentum_mode == 0:
            speed = wp.abs(momentum) / depth
    return speed + wp.sqrt(gravity * depth)


@wp.kernel
def reduce_trace_cfl(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    depths: wp.array(dtype=wp.vec2d),
    bed: wp.array(dtype=wp.float64),
    bx: wp.array(dtype=wp.int32),
    by: wp.array(dtype=wp.int32),
    sx: wp.array(dtype=wp.float64),
    sy: wp.array(dtype=wp.float64),
    nx: int, ny: int,
    ctrl: wp.array(dtype=wp.float64),
    dx: wp.float64, dy: wp.float64, gravity: wp.float64,
    dry: wp.float64, cfl: wp.float64, momentum_mode: int,
):
    """Reduce FP64 endpoint spectral bounds for the FV1 CFL rule.

    :param depths: Post-source bounds calculated for the current trial.
    :param bx: Boundary codes at x-normal faces.
    :param by: Boundary codes at y-normal faces.
    :param sx: Prescribed stages at x-normal faces.
    :param sy: Prescribed stages at y-normal faces.
    :param ctrl: FV1 control containing the proposed and stable timesteps.
    :param cfl: Global dimensionless CFL coefficient.
    :param momentum_mode: Index of the stage ghost closure.
    """
    k = wp.tid()
    if active[k] == 0:
        return
    zero = wp.float64(0.0)
    qk = q[k]
    u = zero
    v = zero
    if qk[0] > dry:
        # Infiltration removes momentum proportionally. Rain can only
        # dilute velocity. Hydrostatic and terrain traces preserve it.
        u = wp.abs(qk[1]) / qk[0]
        v = wp.abs(qk[2]) / qk[0]
    hx = trace_depth_limit(k, depths, bed, bx, nx, ny, 0, dry)
    hy = trace_depth_limit(k, depths, bed, by, nx, ny, 1, dry)
    ax = u + wp.sqrt(gravity * hx)
    ay = v + wp.sqrt(gravity * hy)
    west = k + k / nx
    # FV1 applies the separate characteristic safeguard for mode 2.
    for offset in range(2):
        fx = west + offset
        fy = k + offset * nx
        if bx[fx] == 3:
            ax = wp.max(ax, stage_signal(sx[fx], bed[k], qk[1], u, gravity, dry, momentum_mode))
        if by[fy] == 3:
            ay = wp.max(ay, stage_signal(sy[fy], bed[k], qk[2], v, gravity, dry, momentum_mode))
    rate = ax / dx + ay / dy
    if rate > zero:
        bound = warp_cfl_extremum(cfl / rate, False)
        if bound >= zero:
            wp.atomic_min(ctrl, 2, bound)
            wp.atomic_min(ctrl, 14, bound)
