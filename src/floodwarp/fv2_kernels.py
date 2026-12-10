"""FP64 MUSCL, hydrostatic balance and transactional SSP-RK2 stage kernels."""

from typing import Any

import warp as wp

from floodwarp.fv1_accumulation import DEPTH, FACE_X, INFILTRATION, INFLOW, OUTFLOW, RAIN, add_water, withdraw_depth
from floodwarp.hancock_tiles import scheduled_index, scheduled_kernel
from floodwarp.full_swe_kernels import endpoint_hll_speeds, hll_speeds, stage_boundary_state, low_froude_pressure


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // IEEE binary64 preserves integer order for these positive signals.
    // Complement the key for maxima so both reductions use the same operation.
    const unsigned long long bits = __double_as_longlong(value);
    const unsigned long long key = maximum ? ~bits : bits;
    const unsigned int mask = __activemask();
    const unsigned int high = static_cast<unsigned int>(key >> 32);
    const unsigned int high_min = __reduce_min_sync(mask, high);
    const unsigned int low = high == high_min ? static_cast<unsigned int>(key) : 0xffffffffu;
    const unsigned int low_min = __reduce_min_sync(mask, low);
    if ((threadIdx.x & 31) != __ffs(mask) - 1)
        return -1.0;
    const unsigned long long reduced = (static_cast<unsigned long long>(high_min) << 32) | low_min;
    return __longlong_as_double(maximum ? ~reduced : reduced);
#else
    return value;
#endif
""")
def warp_cfl_extremum(value: wp.float64, maximum: bool) -> wp.float64:
    """Return the original FP64 extremum in one active CUDA lane."""


@wp.func
def cfl_atomic_min(ctrl: wp.array(dtype=wp.float64), index: int, value: wp.float64):
    extremum = warp_cfl_extremum(value, False)
    if extremum >= wp.float64(0.0):
        wp.atomic_min(ctrl, index, extremum)


@wp.func
def cfl_atomic_max(ctrl: wp.array(dtype=wp.float64), index: int, value: wp.float64):
    extremum = warp_cfl_extremum(value, True)
    if extremum >= wp.float64(0.0):
        wp.atomic_max(ctrl, index, extremum)


# Legacy trial control has 18 slots. Optional Hancock directional bounds
# append the largest x and y signal rates (inverse seconds) for the trial.
LEGACY_CONTROL_SIZE = 18
X_SIGNAL_RATE = 18
Y_SIGNAL_RATE = 19
DIRECTIONAL_CONTROL_SIZE = 20
MANNING_POWER32_MIN_DEPTH = wp.constant(wp.float64(2.0**-50))
MANNING_POWER32_MAX_DEPTH = wp.constant(wp.float64(2.0**50))
FLOAT32_MIN_NORMAL = wp.constant(wp.float32(2.0**-126))
FLOAT32_WAVE_PAD = wp.constant(wp.float64(2.0**-20))


# FV2-only HLL flux reusing the wave bounds already needed for the CFL.
# Preserve the exact arithmetic of full_swe_kernels.hll; test parity on wet and dry faces.
@wp.func
def hll_fv2_precomputed(
    left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64, flux_mode: int, speeds: wp.vec2d
):
    ul = wp.vec2d(wp.float64(0.0))
    ur = wp.vec2d(wp.float64(0.0))
    if left[0] > dry:
        ul = wp.vec2d(left[1], left[2]) / left[0]
    if right[0] > dry:
        ur = wp.vec2d(right[1], right[2]) / right[0]
    sl = speeds[0]
    sr = speeds[1]
    fl = wp.vec3d(left[1], left[1] * ul[0] + wp.float64(0.5) * g * left[0] * left[0], left[1] * ul[1])
    fr = wp.vec3d(right[1], right[1] * ur[0] + wp.float64(0.5) * g * right[0] * right[0], right[1] * ur[1])
    result = wp.vec3d(wp.float64(0.0))
    if sl >= wp.float64(0.0):
        result = fl
    elif sr <= wp.float64(0.0):
        result = fr
    elif sr > sl:
        result = (sr * fl - sl * fr + sl * sr * (right - left)) / (sr - sl)
        if flux_mode == 1 or flux_mode == 3 or flux_mode == -1:
            # Algebraically equivalent to the contact speed estimate; its
            # denominator is positive for a nondegenerate wet HLL star state.
            dl = left[0] * (ul[0] - sl)
            dr = right[0] * (sr - ur[0])
            denominator = dl + dr
            if denominator > wp.float64(0.0):
                contact = (sr * dl + sl * dr) / denominator
                tangent = ur[1]
                if contact >= wp.float64(0.0):
                    tangent = ul[1]
                result[2] = result[0] * tangent
            # Degenerate star states retain the finite conservative HLL value.
        if flux_mode == -1 and left[0] > dry and right[0] > dry:
            result[1] += low_froude_pressure(left[0],right[0],ul[0],ur[0],wp.sqrt(g*left[0]),wp.sqrt(g*right[0]),sl,sr)
    return result


@wp.func
def limited(a: wp.float64, b: wp.float64, mc: int):
    zero = wp.float64(0.0)
    if a * b <= zero:
        return zero
    mag = wp.min(wp.abs(a), wp.abs(b))
    if mc != 0:
        mag = wp.min(wp.float64(2.0) * mag, wp.abs(a + b) * wp.float64(0.5))
    return wp.sign(a) * mag


@wp.func
def surface_bed_slopes(
    dz_back: wp.float64,
    dz_ahead: wp.float64,
    dh_back: wp.float64,
    dh_ahead: wp.float64,
    mc: int,
):
    bed = limited(dz_back, dz_ahead, mc)
    surface = limited(dh_back + dz_back, dh_ahead + dz_ahead, mc)
    # Neither neighbour's bed trace may cross the midpoint between their
    # centres. Otherwise a monotone descent can acquire an uphill face step.
    bound = wp.min(wp.abs(dz_back), wp.abs(dz_ahead))
    if wp.abs(bed) > bound:
        surface = surface * (bound / wp.abs(bed))
        bed = wp.sign(bed) * bound
    return wp.vec2d(surface, bed)


@wp.func
def neighbor(k: int, axis: int, side: int, nx: int, ny: int):
    if axis == 0:
        if k % nx + side >= 0 and k % nx + side < nx:
            return k + side
    elif k / nx + side >= 0 and k / nx + side < ny:
        return k + side * nx
    return int(-1)


@wp.func
def indices(face: int, axis: int, nx: int, ny: int):
    if axis == 0:
        i = face % (nx + 1)
        k = face - face / (nx + 1)
        return wp.vec2i(wp.where(i > 0, k - 1, -1), wp.where(i < nx, k, -1))
    return wp.vec2i(wp.where(face >= nx, face - nx, -1), wp.where(face < nx * ny, face, -1))


@wp.func
def manning_power(h: wp.float64, mixed_manning: int):
    power = wp.float64(0.0)
    # This exponent range keeps both the argument and its 7/3 power normal
    # in binary32. The bound concerns arithmetic range, independent of dry.
    if mixed_manning != 0 and MANNING_POWER32_MIN_DEPTH <= h and h <= MANNING_POWER32_MAX_DEPTH:
        power = wp.float64(wp.pow(wp.float32(h), wp.float32(7.0) / wp.float32(3.0)))
    else:
        power = wp.pow(h, wp.float64(7.0) / wp.float64(3.0))
    return power


@wp.func
def drag(
    q: wp.vec3d, n: wp.float64, dt: wp.float64, g: wp.float64, dry: wp.float64,
    mixed_manning: int = 0,
):
    if q[0] <= dry:
        return wp.vec3d(q[0], wp.float64(0.0), wp.float64(0.0))
    if n == wp.float64(0.0) or (q[1] == wp.float64(0.0) and q[2] == wp.float64(0.0)):
        return q
    h = q[0]
    power = manning_power(h, mixed_manning)
    beta = dt * g * n * n * wp.length(wp.vec2d(q[1], q[2])) / power
    return wp.vec3d(q[0], q[1] / (wp.float64(1.0) + beta), q[2] / (wp.float64(1.0) + beta))


@wp.func
def decay(x: wp.float64):
    # Taylor remainder <= (1/256)^6 / 6! < 5e-18 on the polynomial branch.
    if x >= wp.float64(0.0) and x < wp.float64(1.0 / 256.0):
        return wp.float64(1.0) - x * (
            wp.float64(1.0)
            - x
            * (
                wp.float64(0.5)
                - x * (wp.float64(1.0 / 6.0) - x * (wp.float64(1.0 / 24.0) - x * wp.float64(1.0 / 120.0)))
            )
        )
    return wp.exp(-x)


@wp.func
def water_exchange(
    q: wp.vec3d,
    soil: wp.float64,
    rain: wp.float64,
    dt: wp.float64,
    infil: wp.float64,
    f0: wp.float64,
    fd: wp.float64,
    cond: wp.float64,
):
    # Explicit midpoint for cumulative infiltration, with a finite supply.
    added = rain * dt
    if f0 == cond and infil == wp.float64(0.0) and cond == wp.float64(0.0):
        factor = wp.where(q[0] > wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
        return wp.vec4d(q[0] + added, factor, added, wp.float64(0.0))
    base = infil + cond
    removed = wp.min(q[0] + added, dt * base)
    if f0 != cond:
        initial = (f0 - cond) * wp.exp(-soil / fd)
        mid = wp.float64(0.5) * wp.min(q[0] + added, dt * (base + initial))
        removed = wp.min(q[0] + added, dt * (base + initial * decay(mid / fd)))
    h = (q[0] + added) - removed
    factor = wp.float64(0.0)
    if h > wp.float64(0.0) and q[0] > wp.float64(0.0):
        # Integrate dm/dt=-I*m/h for constant interval-mean rain and loss.
        delta = added - removed
        inverse = wp.float64(2.0) / (q[0] + h)
        if wp.abs(delta) > wp.float64(1.0e-5) * q[0]:
            r = delta / (q[0] + h)
            if wp.abs(r) < wp.float64(0.01):
                # log(h/h0)/delta = 2*atanh(r)/(r*(h+h0)).
                # Relative tail beyond r^6 is below 1.2e-17.
                rr = r * r
                inverse *= wp.float64(1.0) + rr * (
                    wp.float64(1.0 / 3.0) + rr * (wp.float64(1.0 / 5.0) + rr * wp.float64(1.0 / 7.0))
                )
            else:
                inverse = wp.log(h / q[0]) / delta
        factor = decay(removed * inverse)
    return wp.vec4d(h, factor, added, removed)


@wp.func
def routed_sink_rate(rate: wp.float64, duration: wp.float64, first_taken: wp.float64,
                     f0: wp.float64, cond: wp.float64, carry: int):
    # Incoming face water can fund contact demand that the first source
    # half-step could not take. Keep the full-step request and positivity.
    if carry != 0 and f0 == wp.float64(0.0) and cond == wp.float64(0.0):
        return rate + wp.max(rate - first_taken/duration, wp.float64(0.0))
    return rate


@wp.func
def wet_inverse(h: wp.float64, dry: wp.float64):
    if h > dry:
        return wp.float64(1.0) / h
    return wp.float64(0.0)


@wp.func
def commit_hancock_water(k: int, initial: wp.float64, first: wp.vec2d, last: wp.vec4d,
                         soil: wp.array(dtype=wp.float64), rain_sum: wp.array(dtype=wp.float64),
                         remainder: wp.array2d(dtype=wp.float64), fx: wp.array(dtype=wp.vec3d),
                         fy: wp.array(dtype=wp.vec3d), inflow: wp.array(dtype=wp.float64),
                         outflow: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
                         nx: int, ny: int, dx: wp.float64, dy: wp.float64, dt: wp.float64):
    """Accumulate both accepted half sources and the limited Hancock face transfers."""
    x = k % nx
    y = k / nx
    west = k + y
    h = add_water(initial, first[0], remainder, DEPTH, k)
    a = withdraw_depth(h, wp.min(h, first[1]), soil[k], remainder, INFILTRATION, k)
    h = add_water(a[0], (dt/dx)*(fx[west][0]-fx[west+1][0]), remainder, DEPTH, k)
    h = add_water(h, (dt/dy)*(fy[k][0]-fy[k+nx][0]), remainder, DEPTH, k)
    h = add_water(h, last[2], remainder, DEPTH, k)
    b = withdraw_depth(wp.max(h, wp.float64(0.0)), wp.min(wp.max(h,wp.float64(0.0)), last[3]),
                       a[1], remainder, INFILTRATION, k)
    soil[k] = b[1]
    rain_sum[k] = add_water(add_water(rain_sum[k], first[0], remainder, RAIN, k), last[2], remainder, RAIN, k)
    # Gather the boundary transfers once per cell, including corners.
    amounts = wp.vec4d(wp.float64(0.0))
    if x == 0 or active[k-1] == 0:
        amounts[0] = -fx[west][0]*dy*dt
    if x+1 == nx or active[k+1] == 0:
        amounts[1] = fx[west+1][0]*dy*dt
    if y == 0 or active[k-nx] == 0:
        amounts[2] = -fy[k][0]*dx*dt
    if y+1 == ny or active[k+nx] == 0:
        amounts[3] = fy[k+nx][0]*dx*dt
    incoming = wp.float64(0.0)
    outgoing = wp.float64(0.0)
    for side in range(4):
        incoming -= wp.min(amounts[side], wp.float64(0.0))
        outgoing += wp.max(amounts[side], wp.float64(0.0))
    inflow[k] = add_water(inflow[k], incoming, remainder, INFLOW, k)
    outflow[k] = add_water(outflow[k], outgoing, remainder, OUTFLOW, k)
    return b[0]


@scheduled_kernel
def split_sources(
    q: wp.array(dtype=wp.vec3d),
    start: wp.array(dtype=wp.vec3d),
    end: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    n: wp.array(dtype=wp.float64),
    soil: wp.array(dtype=wp.float64),
    rain: wp.array(dtype=wp.float64),
    mult: wp.array(dtype=wp.float64),
    infil: wp.array(dtype=wp.float64),
    f0: wp.array(dtype=wp.float64),
    fd: wp.array(dtype=wp.float64),
    cond: wp.array(dtype=wp.float64),
    amounts: wp.array(dtype=wp.vec2d),
    rain_sum: wp.array(dtype=wp.float64),
    maximum: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    g: wp.float64,
    dry: wp.float64,
    mixed_manning: int,
    remainder: wp.array2d(dtype=wp.float64),
    fx: wp.array(dtype=wp.vec3d), fy: wp.array(dtype=wp.vec3d),
    inflow: wp.array(dtype=wp.float64), outflow: wp.array(dtype=wp.float64),
    nx: int, ny: int, dx: wp.float64, dy: wp.float64,
    stage: int,
    carry_contact_sink: int,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    if active[k] == 0:
        return
    dt = ctrl[2] * wp.float64(0.5)
    state = q[k]
    rate = rain[k] + mult[k] * (ctrl[9] + (wp.float64(0.5) + wp.float64(wp.min(stage, 1))) * dt * ctrl[11])
    history = soil[k]
    if stage != 0:
        if ctrl[2] > ctrl[17] or ctrl[7] != wp.float64(0.0):
            return
        state = end[k]
        if stage == 1:
            state = wp.float64(0.5) * (start[k] + end[k])
        state = drag(state, n[k], dt, g, dry, mixed_manning)
        history += amounts[k][1]
    sink = infil[k]
    if stage == 2:
        sink = routed_sink_rate(sink, dt, amounts[k][1], f0[k], cond[k], carry_contact_sink)
    change = water_exchange(state, history, rate, dt, sink, f0[k], fd[k], cond[k])
    state = wp.vec3d(change[0], state[1] * change[1], state[2] * change[1])
    if stage == 0:
        start[k] = drag(state, n[k], dt, g, dry, mixed_manning)
        inverse[k] = wet_inverse(state[0], dry)
        if flags.shape[0] > 0:
            flags[k] = 0
        amounts[k] = wp.vec2d(change[2], change[3])
    else:
        if stage == 2 and remainder.shape[0] > 0:
            state[0] = commit_hancock_water(k, q[k][0], amounts[k], change, soil, rain_sum, remainder,
                                           fx, fy, inflow, outflow, active, nx, ny, dx, dy, ctrl[2])
        else:
            soil[k] += amounts[k][1] + change[3]
            rain_sum[k] += amounts[k][0] + change[2]
        if state[0] <= dry:
            state[1] = wp.float64(0.0)
            state[2] = wp.float64(0.0)
        q[k] = state
        maximum[k] = wp.max(maximum[k], state[0])


@wp.func
def compression_rule(left: wp.vec3d, right: wp.vec3d, axis: int, gravity: wp.float64):
    # Signed acoustic bracket with hysteresis to cover the smeared jump.
    hl = left[0]
    hr = right[0]
    ml = left[axis + 1]
    mr = right[axis + 1]
    if ml * hr > mr * hl and wp.abs(hl - hr) > wp.float64(0.04) * wp.min(hl, hr):
        fl = gravity * hl * hl * hl
        fr = gravity * hr * hr * hr
        if hr > hl and ml > wp.float64(0.0) and ml * ml > wp.float64(0.64) * fl:
            if mr <= wp.float64(0.0) or mr * mr < wp.float64(1.5625) * fr:
                return 0
        if hl > hr and mr < wp.float64(0.0) and mr * mr > wp.float64(0.64) * fr:
            if ml >= wp.float64(0.0) or ml * ml < wp.float64(1.5625) * fl:
                return 0
    return 1


@wp.func
def stencil_rule(
    k: int,
    a: int,
    b: int,
    axis: int,
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    dry: wp.float64,
    gravity: wp.float64,
):
    if compression_rule(q[a], q[b], axis, gravity) == 0:
        return 0
    left = neighbor(a, axis, -1, nx, ny)
    if left >= 0 and active[left] != 0 and q[left][0] > dry:
        if compression_rule(q[left], q[k], axis, gravity) == 0:
            return 0
    right = neighbor(b, axis, 1, nx, ny)
    if right >= 0 and active[right] != 0 and q[right][0] > dry:
        if compression_rule(q[k], q[right], axis, gravity) == 0:
            return 0
    return 1


@scheduled_kernel
def mark_compressive_stencils(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    flags: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    dry: wp.float64,
    gravity: wp.float64,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    h = q[k][0]
    if active[k] == 0 or h <= dry:
        return
    threshold = wp.float64(0.64) * (gravity * h * h * h)
    for axis in range(2):
        m = q[k][axis + 1]
        if m * m > threshold:
            direction = wp.where(m > wp.float64(0.0), 1, -1)
            mid = neighbor(k, axis, direction, nx, ny)
            if mid >= 0 and active[mid] != 0 and q[mid][0] > dry:
                far = neighbor(mid, axis, direction, nx, ny)
                if far >= 0 and active[far] != 0 and q[far][0] > dry:
                    a = wp.where(direction > 0, k, far)
                    b = wp.where(direction > 0, far, k)
                    if compression_rule(q[a], q[b], axis, gravity) == 0:
                        bit = 1 << axis
                        wp.atomic_or(flags, k, bit)
                        wp.atomic_or(flags, mid, bit)
                        wp.atomic_or(flags, far, bit)


@scheduled_kernel
def inverse_depth(
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    dry: wp.float64,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    value = wp.float64(0.0)
    if q[k][0] > dry:
        value = wp.float64(1.0) / q[k][0]
    inverse[k] = value


@wp.func
def limited_velocity32(a: wp.float32, b: wp.float32, mc: int):
    """Limit FP32 velocity differences without multiplying their signs."""
    zero = wp.float32(0.0)
    if a == zero or b == zero or (a < zero) != (b < zero):
        return zero
    magnitude = wp.min(wp.abs(a), wp.abs(b))
    if mc != 0:
        magnitude = wp.min(wp.float32(2.0) * magnitude, wp.float32(0.5) * wp.abs(a + b))
    return wp.sign(a) * magnitude


@wp.func
def reconstruction_weight(h: wp.float64, dry: wp.float64):
    """Use the hydraulic dry depth as a reserve for a continuous wet-stencil transition."""
    return wp.clamp((h - dry) / dry, wp.float64(0.0), wp.float64(1.0))


@wp.func
def positive_trace_scale(depth: wp.float64, excursion: wp.float64, dry: wp.float64):
    if excursion > wp.float64(0.0):
        return wp.clamp((depth - dry) / excursion, wp.float64(0.0), wp.float64(1.0))
    return wp.float64(1.0)


@wp.func
def slope(
    k: int,
    axis: int,
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    types: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    dry: wp.float64,
    mc: int,
    free_slope: int,
    mixed_predictor: int = 0,
    continuous: int = 0,
):
    a = neighbor(k, axis, -1, nx, ny)
    b = neighbor(k, axis, 1, nx, ny)
    zero = wp.float64(0.0)
    if active[k] == 0 or q[k][0] <= dry:
        return wp.vec4d(zero)
    left = a >= 0 and active[wp.max(0, a)] != 0
    right = b >= 0 and active[wp.max(0, b)] != 0
    if not left or not right:
        if free_slope == 0 or left == right:
            return wp.vec4d(zero)
        # Only the explicitly open normal face receives an extrapolated slope.
        # The other axis independently follows its own boundary condition.
        face = k
        if axis == 0:
            face += k / nx + int(left)
        elif left:
            face += nx
        near = wp.where(left, a, b)
        if types[face] != 2 or q[near][0] <= dry:
            return wp.vec4d(zero)
        side = wp.where(left, 1, -1)
        dz = wp.float64(side) * (bed[k] - bed[near])
        dh = wp.float64(side) * (q[k][0] - q[near][0])
        geometry = wp.vec2d(dh + dz, dz)
        far = neighbor(near, axis, -side, nx, ny)
        if far >= 0 and active[wp.max(0, far)] != 0 and q[wp.max(0, far)][0] > dry:
            rule = mc
            if mc == 2:
                rule = wp.where((flags[k] & (1 << axis)) != 0, 0, 1)
            limited_geometry = surface_bed_slopes(
                dz, wp.float64(side) * (bed[near] - bed[far]),
                dh, wp.float64(side) * (q[near][0] - q[far][0]), rule,
            )
            if continuous != 0:
                geometry += reconstruction_weight(q[far][0], dry) * (limited_geometry - geometry)
            else:
                geometry = limited_geometry
        if continuous != 0:
            reserve = positive_trace_scale(q[k][0], wp.float64(0.5) * wp.abs(geometry[0] - geometry[1]), dry)
            return wp.vec4d(geometry[0], geometry[1], zero, zero) * (
                reserve * reconstruction_weight(wp.min(q[k][0], q[near][0]), dry)
            )
        if wp.abs(geometry[0] - geometry[1]) >= wp.float64(2.0) * q[k][0]:
            return wp.vec4d(zero)
        return wp.vec4d(geometry[0], geometry[1], zero, zero)
    if wp.min(q[a][0], q[b][0]) <= dry:
        return wp.vec4d(zero)
    h = q[k][0]
    if q[a] == q[k] and q[b] == q[k] and bed[a] == bed[k] and bed[b] == bed[k]:
        return wp.vec4d(zero)
    da = bed[k] - bed[a]
    db = bed[b] - bed[k]
    rule = mc
    if mc == 2:
        rule = wp.where((flags[k] & (1 << axis)) != 0, 0, 1)
    geometry = surface_bed_slopes(da, db, h - q[a][0], q[b][0] - h, rule)
    se = geometry[0]
    sz = geometry[1]
    weight = wp.float64(1.0)
    if continuous != 0:
        weight = reconstruction_weight(wp.min(h, wp.min(q[a][0], q[b][0])), dry)
        weight = wp.min(weight, positive_trace_scale(h, wp.float64(0.5) * wp.abs(se - sz), dry))
    elif wp.abs(se - sz) >= wp.float64(2.0) * h:
        return wp.vec4d(zero)
    if mixed_predictor != 0:
        centre = wp.vec2f(wp.float32(q[k][1]), wp.float32(q[k][2])) * wp.float32(inverse[k])
        left_velocity = wp.vec2f(wp.float32(q[a][1]), wp.float32(q[a][2])) * wp.float32(inverse[a])
        right_velocity = wp.vec2f(wp.float32(q[b][1]), wp.float32(q[b][2])) * wp.float32(inverse[b])
        limit = wp.float32(1.0e18)
        if (wp.length_sq(centre) < limit and wp.length_sq(left_velocity) < limit
            and wp.length_sq(right_velocity) < limit):
            backward = centre - left_velocity
            forward = right_velocity - centre
            return wp.vec4d(
                se, sz,
                wp.float64(limited_velocity32(backward[0], forward[0], rule)),
                wp.float64(limited_velocity32(backward[1], forward[1], rule)),
            ) * weight
    velocities = wp.vec2d(q[k][1], q[k][2]) * inverse[k]
    va = wp.vec2d(q[a][1], q[a][2]) * inverse[a]
    vb = wp.vec2d(q[b][1], q[b][2]) * inverse[b]
    s = wp.vec4d(
        se,
        sz,
        limited(velocities[0] - va[0], vb[0] - velocities[0], rule),
        limited(velocities[1] - va[1], vb[1] - velocities[1], rule),
    )
    return s * weight


@scheduled_kernel
def slopes(
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    nx: int,
    ny: int,
    dry: wp.float64,
    mc: int,
    types_x: wp.array(dtype=wp.int32),
    types_y: wp.array(dtype=wp.int32),
    free_slope: int,
    mixed_predictor: int,
    continuous: int,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    sx[k] = slope(k, 0, q, inverse, flags, bed, active, types_x, nx, ny, dry, mc, free_slope, mixed_predictor, continuous)
    sy[k] = slope(k, 1, q, inverse, flags, bed, active, types_y, nx, ny, dry, mc, free_slope, mixed_predictor, continuous)


@wp.func
def trace(q: wp.vec3d, s: wp.vec4d, side: wp.float64, dry: wp.float64, axis: int, continuous: int = 0):
    half = wp.float64(0.5) * side
    delta = half * (s[0] - s[1])
    h = q[0] + delta
    v = wp.vec2d(wp.float64(0.0))
    if q[0] > dry and (
        q[1] != wp.float64(0.0)
        or q[2] != wp.float64(0.0)
        or s[2] != wp.float64(0.0)
        or s[3] != wp.float64(0.0)
    ):
        v = (wp.vec2d(q[1], q[2]) + half * (q[0] - delta) * wp.vec2d(s[2], s[3])) / q[0]
    if continuous != 0:
        v *= reconstruction_weight(q[0], dry)
    if axis == 1:
        v = wp.vec2d(v[1], v[0])
    return wp.vec3d(h, h * v[0], h * v[1])


@wp.func
def cut_trace(
    q: wp.vec3d,
    inverse: wp.float64,
    s: wp.vec4d,
    side: wp.float64,
    rise: wp.float64,
    axis: int,
    dry: wp.float64,
    continuous: int = 0,
):
    # Return the hydrostatic depth and the two velocities that multiply it.
    # A trace already below the dry threshold carries no post-cut momentum.
    half = wp.float64(0.5) * side
    delta = half * (s[0] - s[1])
    original = q[0] + delta
    depth = wp.max(wp.float64(0.0), original - wp.max(rise, wp.float64(0.0)))
    velocity = wp.vec2d(wp.float64(0.0))
    if q[0] > dry and (continuous != 0 or original > dry):
        velocity = (wp.vec2d(q[1], q[2]) + half * (q[0] - delta) * wp.vec2d(s[2], s[3])) * inverse
    if continuous != 0:
        velocity *= reconstruction_weight(q[0], dry)
    if axis == 1:
        velocity = wp.vec2d(velocity[1], velocity[0])
    return wp.vec3d(depth, velocity[0], velocity[1])


@wp.func
def continuous_contact_speeds(hl: wp.float64, hr: wp.float64, ul: wp.float64, ur: wp.float64,
                              cl: wp.float64, cr: wp.float64, dry: wp.float64):
    """Retain both wet endpoints and extend to the dry-bed fan continuously.

    Outward extensions preserve the endpoint bounds used in the HLL depth
    update. At zero opposing depth the extension is the vacuum wave bound.
    """
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    dry_l = one - wp.min(one, hl / dry)
    dry_r = one - wp.min(one, hr / dry)
    sl = wp.min(ul - cl, ur - cr)
    sr = wp.max(ul + cl, ur + cr)
    return wp.vec2d(
        sl + dry_l * wp.min(wp.float64(0.0), ur - two * cr - sl),
        sr + dry_r * wp.max(wp.float64(0.0), ul + two * cl - sr),
    )


@wp.func
def primitive_contact(left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64,
                      flux_mode: int = 1, continuous: int = 0):
    zero = wp.float64(0.0)
    l = wp.vec3d(left[0], left[0] * left[1], left[0] * left[2])
    r = wp.vec3d(right[0], right[0] * right[1], right[0] * right[2])
    ul = left[1]
    ur = right[1]
    vl = left[2]
    vr = right[2]
    if continuous != 0:
        wl = wp.min(left[0]/dry, wp.float64(1.0))
        wr = wp.min(right[0]/dry, wp.float64(1.0))
        ul *= wl
        vl *= wl
        ur *= wr
        vr *= wr
        l = wp.vec3d(left[0], left[0]*ul, left[0]*vl)
        r = wp.vec3d(right[0], right[0]*ur, right[0]*vr)
    if continuous == 0 and l[0] <= dry:
        ul = zero
        vl = zero
    if continuous == 0 and r[0] <= dry:
        ur = zero
        vr = zero
    cl = wp.sqrt(g * l[0])
    cr = wp.sqrt(g * r[0])
    if continuous != 0 and l[0] == zero and r[0] == zero:
        return wp.vec4d(zero)
    speeds = wp.vec2d(zero)
    if continuous != 0:
        speeds = continuous_contact_speeds(l[0], r[0], ul, ur, cl, cr, dry)
    else:
        speeds = endpoint_hll_speeds(l[0], r[0], ul, ur, cl, cr, dry)
    sl, sr = speeds[0], speeds[1]
    fl = wp.vec3d(l[1], l[1] * ul + wp.float64(0.5) * g * l[0] * l[0], l[1] * vl)
    fr = wp.vec3d(r[1], r[1] * ur + wp.float64(0.5) * g * r[0] * r[0], r[1] * vr)
    result = fl
    if sl < zero:
        result = fr
        if sr > zero:
            result = (sr * fl - sl * fr + sl * sr * (r - l)) / (sr - sl)
            dl = l[0] * (ul - sl)
            dr = r[0] * (sr - ur)
            if dl + dr > zero:
                result[2] = result[0] * wp.where(sr * dl + sl * dr >= zero, vl, vr)
            if flux_mode == -1 and l[0] > dry and r[0] > dry:
                result[1] += low_froude_pressure(l[0],r[0],ul,ur,cl,cr,sl,sr)
    return wp.vec4d(result[0], result[1], result[2], wp.max(wp.abs(sl), wp.abs(sr)))


@wp.func
def primitive_contact32(left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64):
    """Evaluate a wet contact-HLL face with FP64 hydrostatic pressure.

    :param left: Hydrostatic depth and normal/transverse velocity on the left.
    :param right: Hydrostatic depth and normal/transverse velocity on the right.
    :param g: Gravitational acceleration.
    :param dry: Dry depth for selecting the original wet/dry Riemann fan.
    :returns: Oriented flux and a conservatively rounded signal magnitude.
    """
    if wp.min(left[0], right[0]) <= dry:
        return primitive_contact(left, right, g, dry)
    hl = wp.float32(left[0])
    hr = wp.float32(right[0])
    gravity_depth_l = wp.float32(g * left[0])
    gravity_depth_r = wp.float32(g * right[0])
    if wp.min(wp.min(hl, hr), wp.min(gravity_depth_l, gravity_depth_r)) < FLOAT32_MIN_NORMAL:
        return primitive_contact(left, right, g, dry)
    ul = wp.float32(left[1])
    ur = wp.float32(right[1])
    vl = wp.float32(left[2])
    vr = wp.float32(right[2])
    cl = wp.sqrt(gravity_depth_l)
    cr = wp.sqrt(gravity_depth_r)
    sl = wp.min(ul - cl, ur - cr)
    sr = wp.max(ul + cl, ur + cr)
    ql = hl * ul
    qr = hr * ur
    pressure_scale = wp.float64(0.5) * g
    pressure = pressure_scale * (left[0] * left[0])
    flux = wp.vec3f(ql, ql * ul, ql * vl)
    if sr <= wp.float32(0.0):
        flux = wp.vec3f(qr, qr * ur, qr * vr)
        pressure = pressure_scale * (right[0] * right[0])
    elif sl < wp.float32(0.0):
        inv = wp.float32(1.0) / (sr - sl)
        weight = -sl * inv
        diffusion = sl * sr * inv
        mass = ql + weight * (qr - ql) + diffusion * wp.float32(right[0] - left[0])
        normal = ql * ul + weight * (qr * ur - ql * ul) + diffusion * (qr - ql)
        dl = hl * (ul - sl)
        dr = hr * (sr - ur)
        tangent = wp.where(sr * dl + sl * dr >= wp.float32(0.0), vl, vr)
        flux = wp.vec3f(mass, normal, mass * tangent)
        # Form pressure and its perturbation from FP64 depths. At rest on a
        # lake the perturbation vanishes and the flux equals the face pressure.
        pressure += wp.float64(weight) * pressure_scale * (right[0] - left[0]) * (right[0] + left[0])
    # Eight binary32 epsilons of the sum of operands cover the depth cast,
    # sqrt, velocity cast, and all endpoint additions even near cancellation.
    envelope = wp.max(wp.abs(ul) + cl, wp.abs(ur) + cr)
    speed = wp.float64(wp.max(wp.abs(sl), wp.abs(sr))) + FLOAT32_WAVE_PAD * wp.float64(envelope)
    if not wp.isfinite(flux) or not wp.isfinite(speed):
        return primitive_contact(left, right, g, dry)
    return wp.vec4d(wp.float64(flux[0]), wp.float64(flux[1]) + pressure, wp.float64(flux[2]), speed)


# Compact contiguous runs of face indices. The list is rebuilt from each
# post-source RK stage. Every excluded face has exactly zero incident depth.
TILE_FACES = 32


@wp.kernel
def reset_tiles(x: wp.array(dtype=wp.int32), y: wp.array(dtype=wp.int32)):
    x[0] = 0
    y[0] = 0


@wp.kernel
def schedule_faces(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32),
    types: wp.array(dtype=wp.int32),
    flux: wp.array(dtype=wp.vec3d),
    pressure: wp.array(dtype=wp.vec2d),
    tiles: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    axis: int,
):
    tile = wp.tid()
    first = tile * TILE_FACES
    end = wp.min(first + TILE_FACES, flux.shape[0])
    live = bool(False)
    for k in range(first, end):
        ab = indices(k, axis, nx, ny)
        if types[k] == 3:
            live = True
            break
        for side in range(2):
            cell = ab[side]
            if cell >= 0 and active[cell] != 0 and q[cell][0] != wp.float64(0.0):
                live = True
        if live:
            break
    if live:
        slot = wp.atomic_add(tiles, 0, 1)
        tiles[1 + slot] = tile
    else:
        for k in range(first, end):
            flux[k] = wp.vec3d(wp.float64(0.0))
            pressure[k] = wp.vec2d(wp.float64(0.0))


@scheduled_kernel
def faces(
    q: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    s: wp.array(dtype=wp.vec4d),
    types: wp.array(dtype=wp.int32),
    stages: wp.array(dtype=wp.float64),
    stage_series: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    flux: wp.array(dtype=wp.vec3d),
    pressure: wp.array(dtype=wp.vec2d),
    nx: int,
    ny: int,
    axis: int,
    spacing: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mode: int,
    flux_mode: int,
    sparse: int,
    mixed_flux: int,
    continuous: int,
    tiles: wp.array(dtype=wp.int32),
    work: Any,
):
    thread = wp.tid()
    k = thread
    if tiles.shape[0] > 0:
        slot = thread / TILE_FACES
        if slot >= tiles[0]:
            return
        k = tiles[slot + 1] * TILE_FACES + thread % TILE_FACES
        if k >= flux.shape[0]:
            return
    else:
        k = scheduled_index(thread, work)
        if k < 0:
            return
    pair = indices(k, axis, nx, ny)
    a = pair[0]
    b = pair[1]
    al = a >= 0 and active[wp.max(a, 0)] != 0
    ar = b >= 0 and active[wp.max(b, 0)] != 0
    zero = wp.float64(0.0)
    if (not al and not ar) or (
        sparse != 0 and types[k] != 3 and q[wp.max(a, 0)][0] == zero and q[wp.max(b, 0)][0] == zero
    ):
        flux[k] = wp.vec3d(zero)
        pressure[k] = wp.vec2d(zero)
        return
    l = wp.vec3d(zero)
    r = wp.vec3d(zero)
    speed = zero
    f = wp.vec3d(zero)
    if al and ar:
        rise = (bed[b] - bed[a]) - wp.float64(0.5) * (s[a][1] + s[b][1])
        l = cut_trace(q[a], inverse[a], s[a], wp.float64(1.0), rise, axis, dry, continuous)
        r = cut_trace(q[b], inverse[b], s[b], wp.float64(-1.0), -rise, axis, dry, continuous)
        result = wp.vec4d(zero)
        if mixed_flux != 0:
            result = primitive_contact32(l, r, g, dry)
        else:
            result = primitive_contact(l, r, g, dry, flux_mode, continuous)
        f = wp.vec3d(result[0], result[1], result[2])
        speed = result[3]
    else:
        if al:
            l = trace(q[a], s[a], wp.float64(1.0), dry, axis, continuous)
        if ar:
            r = trace(q[b], s[b], wp.float64(-1.0), dry, axis, continuous)
        inside = r
        cell = b
        outward = wp.float64(-1.0)
        if al:
            inside = l
            cell = a
            outward = wp.float64(1.0)
        ghost = inside
        if types[k] <= 1:
            ghost[1] = -inside[1]
        elif types[k] == 3:
            level = stages[k]
            if stage_series[0] > zero:
                level = stage_series[1]
            hg = wp.max(zero, (level - bed[cell]) - outward * wp.float64(0.5) * s[cell][1])
            stage_dry = wp.where(continuous != 0, zero, dry)
            ghost = stage_boundary_state(inside, hg, stage_dry, mode, g, outward)
            if continuous != 0 and mode == 0:
                scale = wp.min(wp.float64(1.0), hg / dry)
                ghost[1] *= scale
                ghost[2] *= scale
            if ghost[0] < zero:
                flux[k] = wp.vec3d(zero)
                pressure[k] = wp.vec2d(zero)
                wp.atomic_min(ctrl, 7, wp.float64(-1.0))
                return
        if al:
            r = ghost
        else:
            l = ghost
        if continuous != 0:
            left = l
            right = r
            if l[0] > zero:
                left = wp.vec3d(l[0], l[1] / l[0], l[2] / l[0])
            if r[0] > zero:
                right = wp.vec3d(r[0], r[1] / r[0], r[2] / r[0])
            result = primitive_contact(left, right, g, dry, flux_mode, continuous)
            f = wp.vec3d(result[0], result[1], result[2])
            speed = result[3]
        else:
            speeds = hll_speeds(l, r, g, dry, 1)
            f = hll_fv2_precomputed(l, r, g, dry, flux_mode, speeds)
            speed = wp.max(wp.abs(speeds[0]), wp.abs(speeds[1]))
    if speed > zero:
        if ctrl.shape[0] == DIRECTIONAL_CONTROL_SIZE:
            cfl_atomic_max(ctrl, X_SIGNAL_RATE + axis, speed / spacing)
        else:
            cfl_atomic_min(ctrl, 17, wp.float64(0.5) * spacing * cfl / speed)
    if al != ar and types[k] <= 1:
        f = wp.vec3d(zero, f[1], zero)
    if al != ar and types[k] == 2 and ((al and f[0] < zero) or (ar and f[0] > zero)):
        inside_h = wp.where(al, l[0], r[0])
        f = wp.vec3d(zero, wp.float64(0.5) * g * inside_h * inside_h, zero)
    if axis == 1:
        f = wp.vec3d(f[0], f[2], f[1])
    flux[k] = f
    pressure[k] = wp.float64(0.5) * g * wp.vec2d(l[0] * l[0], r[0] * r[0])


@scheduled_kernel
def donor_budget(
    q: wp.array(dtype=wp.vec3d),
    theta: wp.array(dtype=wp.float64),
    fx: wp.array(dtype=wp.vec3d),
    fy: wp.array(dtype=wp.vec3d),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    dx: wp.float64,
    dy: wp.float64,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    zero = wp.float64(0.0)
    dt = ctrl[2]
    w = k + k / nx
    out = (wp.max(zero, fx[w + 1][0]) - wp.min(zero, fx[w][0])) / dx
    out += (wp.max(zero, fy[k + nx][0]) - wp.min(zero, fy[k][0])) / dy
    factor = wp.float64(1.0)
    if out * dt > zero:
        budget = q[k][0]
        if out * dt >= budget:
            factor = (wp.float64(1.0) - wp.float64(2.0e-15)) * budget / (out * dt)
    theta[k] = factor


@scheduled_kernel
def limit_faces(
    f: wp.array(dtype=wp.vec3d),
    theta: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    axis: int,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    pair = indices(k, axis, nx, ny)
    donor = wp.where(f[k][0] >= wp.float64(0.0), pair[0], pair[1])
    if donor >= 0 and active[donor] != 0:
        f[k] *= theta[donor]


@wp.func
def spatial_update(v: wp.vec3d, h: wp.float64, dt: wp.float64, dx: wp.float64, dy: wp.float64,
                   g: wp.float64, slope_x: wp.float64, slope_y: wp.float64,
                   west: wp.vec3d, east: wp.vec3d, south: wp.vec3d, north: wp.vec3d,
                   pw: wp.float64, pe: wp.float64, ps: wp.float64, pn: wp.float64):
    """One conservative spatial update, including the two hydrostatic pressure corrections."""
    west[1] -= pw
    east[1] -= pe
    south[2] -= ps
    north[2] -= pn
    v += (dt / dx) * (west - east) + (dt / dy) * (south - north)
    v[1] -= dt / dx * g * h * slope_x
    v[2] -= dt / dy * g * h * slope_y
    return v


@scheduled_kernel
def euler(
    q: wp.array(dtype=wp.vec3d),
    source_state: wp.array(dtype=wp.vec3d),
    dest: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    stage: int,
    active: wp.array(dtype=wp.int32),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    fx: wp.array(dtype=wp.vec3d),
    fy: wp.array(dtype=wp.vec3d),
    px: wp.array(dtype=wp.vec2d),
    py: wp.array(dtype=wp.vec2d),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    work: Any,
):
    k = scheduled_index(wp.tid(), work)
    if k < 0:
        return
    if stage == 0 and flags.shape[0] > 0:
        flags[k] = 0
    if active[k] == 0 or ctrl[2] > ctrl[17] or ctrl[7] != wp.float64(0.0):
        dest[k] = q[k]
        if stage == 0:
            inverse[k] = wet_inverse(q[k][0], dry)
        return
    w = k + k / nx
    h = source_state[k][0]
    dt = ctrl[2]
    v = q[k]
    v = spatial_update(v, h, dt, dx, dy, g, sx[k][0], sy[k][0],
                       fx[w], fx[w + 1], fy[k], fy[k + nx],
                       px[w][1], px[w + 1][0], py[k][1], py[k + nx][0])
    if v[0] < wp.float64(0.0) or not wp.isfinite(v):
        wp.atomic_add(ctrl, 7, wp.float64(1.0))
    if v[0] <= dry:
        v[1] = wp.float64(0.0)
        v[2] = wp.float64(0.0)
    dest[k] = v
    if stage == 0:
        inverse[k] = wet_inverse(v[0], dry)


@scheduled_kernel
def accept_faces(
    first: wp.array(dtype=wp.vec3d),
    second: wp.array(dtype=wp.vec3d),
    flux: wp.array(dtype=wp.vec3d),
    volume: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64),
    outflow: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    nx: int,
    ny: int,
    axis: int,
    width: wp.float64,
    remainder: wp.array2d(dtype=wp.float64),
    work: Any,
):
    if ctrl[2] <= ctrl[17] and ctrl[7] == wp.float64(0.0):
        k = scheduled_index(wp.tid(), work)
        if k < 0:
            return
        mean = wp.float64(0.5) * (first[k] + second[k])
        flux[k] = mean
        if first[k][0] == wp.float64(0.0) and second[k][0] == wp.float64(0.0):
            return
        if remainder.shape[0] > 0:
            volume[k] = add_water(volume[k], ctrl[2]*width*mean[0], remainder, FACE_X+axis, k)
            return
        volume[k] += ctrl[2] * width * mean[0]
        pair = indices(k, axis, nx, ny)
        a = pair[0] >= 0 and active[wp.max(pair[0], 0)] != 0
        b = pair[1] >= 0 and active[wp.max(pair[1], 0)] != 0
        if a != b:
            sign = wp.where(a, wp.float64(1.0), wp.float64(-1.0))
            cell = wp.where(a, pair[0], pair[1])
            scale = wp.float64(0.5) * ctrl[2] * width
            p = sign * first[k][0]
            r = sign * second[k][0]
            wp.atomic_add(outflow, cell, scale * (wp.max(p, wp.float64(0.0)) + wp.max(r, wp.float64(0.0))))
            wp.atomic_add(inflow, cell, -scale * (wp.min(p, wp.float64(0.0)) + wp.min(r, wp.float64(0.0))))


@wp.kernel
def predictor(ctrl: wp.array(dtype=wp.float64), previous: wp.array(dtype=wp.float64)):
    if previous[0] > wp.float64(0.0):
        ctrl[2] = wp.min(ctrl[2], previous[0])
    ctrl[17] = wp.float64(1.0e100)
    if ctrl.shape[0] == DIRECTIONAL_CONTROL_SIZE:
        ctrl[X_SIGNAL_RATE] = wp.float64(0.0)
        ctrl[Y_SIGNAL_RATE] = wp.float64(0.0)


@wp.kernel
def directional_bound(ctrl: wp.array(dtype=wp.float64), cfl: wp.float64):
    rate = ctrl[X_SIGNAL_RATE] + ctrl[Y_SIGNAL_RATE]
    if rate > wp.float64(0.0):
        ctrl[17] = cfl / rate


@wp.kernel
def forcing_time(
    times: wp.array(dtype=wp.float64),
    levels: wp.array(dtype=wp.float64),
    sample: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    stage: int,
):
    if times.shape[0] == 1:
        sample[0] = wp.float64(0.0)
        return
    t = ctrl[0]
    i = int(0)
    while i < times.shape[0] - 2 and t >= times[i + 1]:
        i += 1
    if t < times[0] or t >= times[times.shape[0] - 1]:
        wp.atomic_add(ctrl, 7, wp.float64(1.0))
        return
    if stage == 0:
        ctrl[2] = wp.min(ctrl[2], times[i + 1] - t)
    sample[0] = wp.float64(1.0)
    fraction = wp.where(stage == 2, wp.float64(0.5), wp.float64(stage))
    sample[1] = levels[i] + ((t - times[i]) + fraction * ctrl[2]) / (times[i + 1] - times[i]) * (
        levels[i + 1] - levels[i]
    )


@wp.kernel
def finish(
    ctrl: wp.array(dtype=wp.float64),
    previous: wp.array(dtype=wp.float64),
    condition: wp.array(dtype=wp.int32),
    histogram: wp.array(dtype=wp.int64),
):
    dt = ctrl[2]
    bound = ctrl[17]
    previous[0] = wp.float64(0.95) * bound
    if ctrl[7] != wp.float64(0.0):
        condition[0] = 0
        return
    if dt > bound:
        ctrl[16] += wp.float64(1.0)
        condition[0] = 1
        return
    ctrl[0] += dt
    ctrl[3] += wp.float64(1.0)
    ctrl[4] = wp.min(ctrl[4], dt)
    ctrl[5] = wp.max(ctrl[5], dt)
    ctrl[6] += dt * dt
    ctrl[14] = wp.min(ctrl[14], bound)
    bucket = wp.clamp(int(wp.floor(wp.log(dt) / wp.log(wp.float64(2.0)))) + 32, 0, 63)
    histogram[bucket] += wp.int64(1)
    condition[0] = int(ctrl[0] < ctrl[1] and ctrl[3] < ctrl[13])


@wp.kernel
def validate_trial(ctrl: wp.array(dtype=wp.float64), minimum: wp.float64):
    if ctrl[7] == wp.float64(0.0) and (
        ctrl[17] < minimum or ctrl[2] <= wp.float64(0.0) or ctrl[0] + ctrl[2] == ctrl[0]
    ):
        ctrl[14] = wp.min(ctrl[14], ctrl[17])
        ctrl[7] += wp.float64(1.0)
