"""Source-aware CFL bounds for limited-linear FV1."""

import warp as wp
from floodwarp.grid_metrics import cell_size, increments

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
def trace_depth_interval(
    k: int, depths: wp.array(dtype=wp.vec2d), bed: wp.array(dtype=wp.float64),
    types: wp.array(dtype=wp.int32), nx: int, ny: int, axis: int, dry: wp.float64, metrics: wp.array(dtype=wp.vec3d)):
    """Enclose both positivity-limited traces before the hydrostatic cut.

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
        return centre
    stride = wp.where(axis == 0, 1, nx)
    position = wp.where(axis == 0, k % nx, k / nx)
    length = wp.where(axis == 0, nx, ny)
    face = wp.where(axis == 0, k + k / nx, k)
    left = k - stride
    right = k + stride
    wet_left = position > 0 and depths[left][1] > dry
    wet_right = position + 1 < length and depths[right][1] > dry
    factors = increments(metrics, k, nx, axis)
    excursion = wp.float64(0.0)
    if wet_left and wet_right:
        dl = bed[k] - bed[left]
        dr = bed[right] - bed[k]
        dz = fv1_minmod(dl * factors[0], dr * factors[1])
        # Minmod is monotone in each argument. Bound the surface increment
        # with the endpoint differences, preserving the original grouping.
        lower = fv1_minmod(((centre[0] - depths[left][1]) + dl) * factors[0], ((depths[right][0] - high) + dr) * factors[1])
        upper = fv1_minmod(((high - depths[left][0]) + dl) * factors[0], ((depths[right][1] - centre[0]) + dr) * factors[1])
        excursion = wp.max(wp.abs(lower - dz), wp.abs(upper - dz))
    elif wet_left and types[face + stride] == 2:
        dz = bed[k] - bed[left]
        excursion = wp.max(wp.abs(((centre[0] - depths[left][1]) + dz) - dz),
                           wp.abs(((high - depths[left][0]) + dz) - dz))
        excursion *= factors[0]
    elif wet_right and types[face] == 2:
        dz = bed[right] - bed[k]
        excursion = wp.max(wp.abs(((depths[right][0] - high) + dz) - dz),
                           wp.abs(((depths[right][1] - centre[0]) + dz) - dz))
        excursion *= factors[1]
    # A rejected slope falls back to the centre depth. A retained slope
    # stays above the existing dry threshold at the shallower trace.
    excursion *= wp.float64(0.5)
    lower = wp.max(wp.min(centre[0], dry), centre[0] - excursion)
    return wp.vec2d(lower, high + wp.min(excursion, high - dry))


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


@wp.func
def fan_signal(
    k: int, velocity: wp.float64, wave: wp.float64, axis: int,
    active: wp.array(dtype=wp.int32), depths: wp.array(dtype=wp.vec2d),
    bed: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32),
    stages: wp.array(dtype=wp.float64), nx: int, ny: int, dry: wp.float64,
    gravity: wp.float64, momentum: wp.float64, momentum_mode: int, metrics: wp.array(dtype=wp.vec3d)):
    """Bound the two incident HLL fans owned by this endpoint.

    :param velocity: Signed pre-source velocity in this axis.
    :param wave: Upper gravity wave speed before the hydrostatic cut.
    :param momentum: Pre-source unit discharge in this axis.
    :param momentum_mode: Prescribed-stage ghost momentum closure.
    """
    zero = wp.float64(0.0)
    two = wp.float64(2.0)
    stride = wp.where(axis == 0, 1, nx)
    position = wp.where(axis == 0, k % nx, k / nx)
    length = wp.where(axis == 0, nx, ny)
    first_face = wp.where(axis == 0, k + k / nx, k)
    signal = wp.abs(velocity) + wave
    for offset in range(2):
        side = 2 * offset - 1
        adjacent = k + side * stride
        face = first_face + offset * stride
        outward = wp.float64(side)
        if 0 <= position + side and position + side < length and active[adjacent] != 0:
            # The limited bed traces move towards one another by at most
            # half the centre difference each. The neighbour cannot lose
            # more depth in the hydrostatic cut than this centre step.
            bed_step = bed[k] - bed[adjacent]
            drop = wp.max(zero, bed_step)
            lower = depths[adjacent][0]
            if drop > zero and lower > dry + drop:
                lower = trace_depth_interval(adjacent, depths, bed, types, nx, ny, axis, dry, metrics)[0]
            # Do not certify a wet trace at a rounded threshold.
            wet_threshold = (dry + drop) * wp.float64(1.0000000000000018)
            if lower <= wet_threshold:
                front_wave = wave
                front_velocity = wp.max(zero, outward * velocity)
                if bed_step < zero and depths[adjacent][1] <= dry:
                    # The dry neighbour turns off both bed slopes on this face.
                    # An unsubmerged uphill sill cannot carry this rarefaction.
                    cut_depth = wp.max(zero, depths[k][1] + bed_step)
                    front_wave = wp.sqrt(gravity * cut_depth)
                    if cut_depth <= dry:
                        front_velocity = zero
                signal = wp.max(signal, front_velocity + two * front_wave)
        elif types[face] == 3:
            depth = wp.max(zero, stages[face] - bed[k])
            if momentum_mode != 2:
                stage_wave = wp.sqrt(gravity * depth)
                exterior = stage_signal(stages[face], bed[k], momentum, wp.abs(velocity),
                                        gravity, dry, momentum_mode)
                signal = wp.max(signal, exterior)
                if depth <= dry:
                    signal = wp.max(signal, wp.max(zero, outward * velocity) + two * wave)
                if depths[k][0] <= dry:
                    # A discharge-extrapolation ghost can retain momentum
                    # even when the post-source interior falls below dry.
                    incoming = wp.max(zero, -outward * velocity)
                    if momentum_mode == 0 and depth > dry:
                        incoming = wp.max(zero, -outward * momentum / depth)
                    signal = wp.max(signal, incoming + two * stage_wave)
            elif depth <= dry and depths[k][0] <= wp.float64(9.0) * dry:
                # An admissible wet characteristic ghost has c_b >= c_i/3.
                signal = wp.max(signal, wp.max(zero, outward * velocity) + two * wave)
    return signal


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
    dry: wp.float64, cfl: wp.float64, momentum_mode: int, fan_revision: int, metrics: wp.array(dtype=wp.vec3d)):
    """Reduce FP64 wave bounds for the FV1 CFL rule.

    :param depths: Post-source bounds calculated for the current trial.
    :param bx: Boundary codes at x-normal faces.
    :param by: Boundary codes at y-normal faces.
    :param sx: Prescribed stages at x-normal faces.
    :param sy: Prescribed stages at y-normal faces.
    :param ctrl: FV1 control containing the proposed and stable timesteps.
    :param cfl: Global dimensionless CFL coefficient.
    :param momentum_mode: Index of the stage ghost closure.
    :param fan_revision: 1 for historical endpoint replay, 2 for dry fans.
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
        u = qk[1] / qk[0]
        v = qk[2] / qk[0]
    hx = trace_depth_interval(k, depths, bed, bx, nx, ny, 0, dry, metrics)[1]
    hy = trace_depth_interval(k, depths, bed, by, nx, ny, 1, dry, metrics)[1]
    cx = wp.sqrt(gravity * hx)
    cy = wp.sqrt(gravity * hy)
    ax = wp.abs(u) + cx
    ay = wp.abs(v) + cy
    if fan_revision == 2:
        ax = fan_signal(k, u, cx, 0, active, depths, bed, bx, sx, nx, ny, dry,
                        gravity, qk[1], momentum_mode, metrics)
        ay = fan_signal(k, v, cy, 1, active, depths, bed, by, sy, nx, ny, dry,
                        gravity, qk[2], momentum_mode, metrics)
    else:
        west = k + k / nx
        for offset in range(2):
            fx = west + offset
            fy = k + offset * nx
            if bx[fx] == 3:
                ax = wp.max(ax, stage_signal(sx[fx], bed[k], qk[1], wp.abs(u), gravity, dry, momentum_mode))
            if by[fy] == 3:
                ay = wp.max(ay, stage_signal(sy[fy], bed[k], qk[2], wp.abs(v), gravity, dry, momentum_mode))
    size = cell_size(metrics, k, nx, dx, dy)
    rate = ax / size[0] + ay / size[1]
    if rate > zero:
        bound = warp_cfl_extremum(cfl / rate, False)
        if bound >= zero:
            wp.atomic_min(ctrl, 2, bound)
            wp.atomic_min(ctrl, 14, bound)
