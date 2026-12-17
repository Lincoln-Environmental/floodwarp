"""Independent FP64 finite-volume SWE kernels. No local-inertial operators."""

import warp as wp
from floodwarp.grid_metrics import cell_size, face_span, increments


@wp.func
def stage_ghost(inside: wp.vec3d, depth: wp.float64, dry: wp.float64, momentum_mode: int):
    """Prescribed depth with explicit discharge/velocity extrapolation semantics."""
    ghost=wp.vec3d(depth,wp.float64(0.0),wp.float64(0.0))
    if depth>dry:
        if momentum_mode==1:
            if inside[0]>dry:
                ghost[1]=(inside[1]/inside[0])*depth
                ghost[2]=(inside[2]/inside[0])*depth
        else:
            ghost[1]=inside[1]
            ghost[2]=inside[2]
    return ghost


@wp.func
def stage_boundary_state(inside: wp.vec3d, depth: wp.float64, dry: wp.float64,
                         momentum_mode: int, g: wp.float64, outward: wp.float64):
    """Normal/tangent state at the local hydraulic sill; negative h rejects.

    Incoming transverse velocity is zero (external flow normal to the face).
    A stage below critical depth gives a critical free discharge, not an
    imposed supercritical downstream state. Dry-land inundation and incoming
    supercritical states require additional external momentum data.
    """
    if momentum_mode != 2:
        return stage_ghost(inside, depth, dry, momentum_mode)
    zero = wp.float64(0.0)
    invalid = wp.vec3d(wp.float64(-1.0), zero, zero)
    if inside[0] <= dry:
        if depth > dry:
            return invalid
        return wp.vec3d(zero)
    un = outward * inside[1] / inside[0]
    ci = wp.sqrt(g * inside[0])
    if un >= ci:
        return inside
    if un <= -ci:
        return invalid
    invariant = un + wp.float64(2.0) * ci
    cb = wp.sqrt(g * depth)
    # The rarefaction becomes sonic at the fixed outlet face.
    cb = wp.max(cb, invariant / wp.float64(3.0))
    hb = cb * cb / g
    ub = invariant - wp.float64(2.0) * cb
    if ub <= -cb:
        return invalid
    if hb <= dry:
        return wp.vec3d(hb, zero, zero)
    tangent = zero
    if ub >= zero:
        tangent = inside[2] / inside[0]
    return wp.vec3d(hb, outward * ub * hb, tangent * hb)


@wp.func
def source_state(inside: wp.vec3d, added: wp.float64, removed: wp.float64):
    available = inside[0] + added
    remaining = wp.max(wp.float64(0.0), available - removed)
    scale = wp.float64(0.0)
    if available > wp.float64(0.0):
        scale = remaining / available
    return wp.vec3d(remaining, inside[1] * scale, inside[2] * scale)


@wp.func
def endpoint_hll_speeds(hl: wp.float64, hr: wp.float64, ul: wp.float64, ur: wp.float64,
                        cl: wp.float64, cr: wp.float64, dry: wp.float64):
    if hr <= dry:
        if hl > dry:
            return wp.vec2d(ul - cl, ul + wp.float64(2.0) * cl)
        # Both traces may hold water. Symmetric gravity-wave bounds retain
        # film transport and hydrostatic pressure when the face is reflected.
        film_signal = wp.max(cl, cr)
        return wp.vec2d(-film_signal, film_signal)
    if hl <= dry:
        return wp.vec2d(ur - wp.float64(2.0) * cr, ur + cr)
    return wp.vec2d(wp.min(ul - cl, ur - cr), wp.max(ul + cl, ur + cr))


@wp.func
def hll_speeds(left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64, flux_mode: int):
    ul = wp.vec2d(wp.float64(0.0))
    ur = wp.vec2d(wp.float64(0.0))
    if left[0] > dry:
        ul = wp.vec2d(left[1], left[2]) / left[0]
    if right[0] > dry:
        ur = wp.vec2d(right[1], right[2]) / right[0]
    cl = wp.sqrt(g * left[0])
    cr = wp.sqrt(g * right[0])
    if flux_mode >= 2 and left[0] > dry and right[0] > dry:
        predictor = wp.float64(0.5)*(cl+cr)+wp.float64(0.25)*(ul[0]-ur[0])
        # A negative two-rarefaction predictor denotes vacuum. Squaring it
        # would create an unphysical positive star depth; use endpoint bounds.
        if predictor > wp.float64(0.0):
            us = wp.float64(0.5)*(ul[0]+ur[0])+cl-cr
            return wp.vec2d(wp.min(ul[0]-cl,us-predictor), wp.max(ur[0]+cr,us+predictor))
    return endpoint_hll_speeds(left[0], right[0], ul[0], ur[0], cl, cr, dry)


@wp.func
def low_froude_pressure(hl: wp.float64, hr: wp.float64, ul: wp.float64, ur: wp.float64,
                        cl: wp.float64, cr: wp.float64, sl: wp.float64, sr: wp.float64):
    # Straddling wet fan. Reduce only the normal velocity-jump contribution.
    theta = wp.min(wp.float64(1.0), wp.max(wp.abs(ul) / cl, wp.abs(ur) / cr))
    penalty = -sl * sr / (sr - sl) * wp.float64(0.5) * (hl + hr)
    return (wp.float64(1.0) - theta) * penalty * (ur - ul)


@wp.func
def hll(left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64, flux_mode: int = 0):
    ul = wp.vec2d(wp.float64(0.0))
    ur = wp.vec2d(wp.float64(0.0))
    if left[0] > dry:
        ul = wp.vec2d(left[1],left[2])/left[0]
    if right[0] > dry:
        ur = wp.vec2d(right[1],right[2])/right[0]
    speeds = hll_speeds(left,right,g,dry,flux_mode)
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
            dl = left[0]*(ul[0]-sl)
            dr = right[0]*(sr-ur[0])
            denominator = dl+dr
            if denominator > wp.float64(0.0):
                contact = (sr*dl+sl*dr)/denominator
                tangent = ur[1]
                if contact >= wp.float64(0.0):
                    tangent = ul[1]
                result[2] = result[0]*tangent
            # Degenerate star states retain the finite conservative HLL value.
        if flux_mode == -1 and left[0] > dry and right[0] > dry:
            # Scale only the normal velocity-jump part of HLL dissipation.
            # Leave gravity-wave speeds, mass flux and contact upwinding intact.
            cl = wp.sqrt(g*left[0])
            cr = wp.sqrt(g*right[0])
            result[1] += low_froude_pressure(left[0],right[0],ul[0],ur[0],cl,cr,sl,sr)
    return result


@wp.func
def entropy_wave(speed: wp.float64, low: wp.float64, high: wp.float64):
    # Negative-going fluctuation of a Harten–Hyman split gravity wave.
    if low < wp.float64(0.0) and high > wp.float64(0.0) and low <= speed and speed <= high:
        return low * (high - speed) / (high - low)
    return wp.min(speed, wp.float64(0.0))


@wp.func
def research_flux(left: wp.vec3d, right: wp.vec3d, g: wp.float64, dry: wp.float64, mode: int):
    # Fourth component encodes the face outcome: 0 usual, 1 shallow HLL,
    # 2 inadmissible HLL, 3 entropy-corrected Roe.
    zero = wp.float64(0.0)
    hl = left[0]
    hr = right[0]
    if hl == zero and hr == zero:
        return wp.vec4d(zero)
    ul = wp.vec2d(zero)
    ur = wp.vec2d(zero)
    if hl > zero:
        ul = wp.vec2d(left[1], left[2]) / hl
    if hr > zero:
        ur = wp.vec2d(right[1], right[2]) / hr
    cl = wp.sqrt(g * hl)
    cr = wp.sqrt(g * hr)
    sl = wp.min(ul[0] - cl, ur[0] - cr)
    sr = wp.max(ul[0] + cl, ur[0] + cr)
    # Enclose endpoint characteristics and the positive two-rarefaction fan.
    # At a dry interface also enclose the Ritter front speed.
    predicted = wp.float64(0.5) * (cl + cr) + wp.float64(0.25) * (ul[0] - ur[0])
    if hl > dry and hr > dry and predicted > zero:
        middle = wp.float64(0.5) * (ul[0] + ur[0]) + cl - cr
        sl = wp.min(sl, middle - predicted)
        sr = wp.max(sr, middle + predicted)
    if hl <= dry:
        sl = wp.min(sl, ur[0] - wp.float64(2.0) * cr)
    if hr <= dry:
        sr = wp.max(sr, ul[0] + wp.float64(2.0) * cl)
    fl = wp.vec3d(left[1], left[1] * ul[0] + wp.float64(0.5) * g * hl * hl, left[1] * ul[1])
    fr = wp.vec3d(right[1], right[1] * ur[0] + wp.float64(0.5) * g * hr * hr, right[1] * ur[1])
    fallback = fl
    if sr <= zero:
        fallback = fr
    elif sl < zero:
        fallback = (sr * fl - sl * fr + sl * sr * (right - left)) / (sr - sl)
    if hl <= dry or hr <= dry:
        return wp.vec4d(fallback[0], fallback[1], fallback[2], wp.float64(1.0))
    if mode == 5:
        # The middle shear wave splits transverse momentum of the HLL state.
        # Retain both longitudinal components of the conservative HLL state.
        if sl >= zero or sr <= zero:
            return wp.vec4d(fallback[0], fallback[1], fallback[2], zero)
        dl = hl * (ul[0] - sl)
        dr = hr * (sr - ur[0])
        denominator = dl + dr
        if denominator > zero:
            contact = (sr * dl + sl * dr) / denominator
            tangent = ur[1]
            if contact >= zero:
                tangent = ul[1]
            return wp.vec4d(fallback[0], fallback[1], fallback[0] * tangent, zero)
        return wp.vec4d(fallback[0], fallback[1], fallback[2], wp.float64(2.0))

    sqrt_l = wp.sqrt(hl)
    sqrt_r = wp.sqrt(hr)
    u = (sqrt_l * ul + sqrt_r * ur) / (sqrt_l + sqrt_r)
    c = wp.sqrt(wp.float64(0.5) * g * (hl + hr))
    lm = u[0] - c
    lp = u[0] + c
    jump = right - left
    alpha_m = wp.float64(0.5) * (jump[0] - (jump[1] - u[0] * jump[0]) / c)
    alpha_p = jump[0] - alpha_m
    hmiddle = hl + alpha_m
    if hmiddle <= dry or not wp.isfinite(hmiddle) or lm < sl or lp > sr:
        return wp.vec4d(fallback[0], fallback[1], fallback[2], wp.float64(2.0))
    rm = wp.vec3d(wp.float64(1.0), lm, u[1])
    rp = wp.vec3d(wp.float64(1.0), lp, u[1])
    umiddle = (left[1] + alpha_m * lm) / hmiddle
    cmiddle = wp.sqrt(g * hmiddle)
    low_m = ul[0] - cl
    high_m = umiddle - cmiddle
    low_p = umiddle + cmiddle
    high_p = ur[0] + cr
    if (low_m < zero and high_m > zero and high_m > sr) or (low_p < zero and high_p > zero and low_p < sl):
        return wp.vec4d(fallback[0], fallback[1], fallback[2], wp.float64(2.0))
    nm = entropy_wave(low=low_m, high=high_m, speed=lm)
    np = entropy_wave(low=low_p, high=high_p, speed=lp)
    # If a transonic interval does not bracket the Roe speed, the split is
    # inadmissible. Use the entropy-satisfying HLL flux for that face.
    if (low_m < zero and high_m > zero and (lm < low_m or lm > high_m)) or (low_p < zero and high_p > zero and (lp < low_p or lp > high_p)):
        return wp.vec4d(fallback[0], fallback[1], fallback[2], wp.float64(2.0))
    flux = fl + (nm * alpha_m) * rm + (np * alpha_p) * rp
    flux[2] += wp.min(u[0], zero) * (jump[2] - u[1] * jump[0])
    outcome = zero
    if nm != wp.min(lm, zero) or np != wp.min(lp, zero):
        outcome = wp.float64(3.0)
    return wp.vec4d(flux[0], flux[1], flux[2], outcome)


@wp.func
def forcing_clock(ctrl: wp.array(dtype=wp.float64), times: wp.array(dtype=wp.float64),
               rates: wp.array(dtype=wp.float64), count: int):
    # A hyetograph has finite support.  The final node terminates the storm,
    # including when its rate is nonzero; recession must add no more rain.
    # Steps before that node are still capped there for exact quadrature.
    if ctrl[0] >= times[count - 1]:
        ctrl[9] = wp.float64(0.0)
        ctrl[11] = wp.float64(0.0)
        ctrl[12] = wp.float64(0.0)
        ctrl[2] = wp.max(wp.float64(0.0), wp.min(ctrl[8], ctrl[1] - ctrl[0]))
        return
    index = int(ctrl[10])
    while index < count - 2 and ctrl[0] >= times[index + 1]:
        index += 1
    ctrl[10] = wp.float64(index)
    slope = (rates[index + 1] - rates[index]) / (times[index + 1] - times[index])
    rate = rates[index] + slope * (ctrl[0] - times[index])
    ctrl[9] = rate
    ctrl[11] = slope
    ctrl[2] = wp.max(wp.float64(0.0), wp.min(ctrl[8], wp.min(ctrl[1] - ctrl[0], times[index + 1] - ctrl[0])))
    ctrl[12] = wp.max(rate, rate + slope * ctrl[2])


@wp.kernel
def begin_step(ctrl: wp.array(dtype=wp.float64), times: wp.array(dtype=wp.float64),
               rates: wp.array(dtype=wp.float64), count: int):
    forcing_clock(ctrl, times, rates, count)


@wp.kernel
def cfl_reduce(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
               rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
               bed: wp.array(dtype=wp.float64), bx: wp.array(dtype=wp.int32),
               by: wp.array(dtype=wp.int32), sx: wp.array(dtype=wp.float64),
               sy: wp.array(dtype=wp.float64), nx: int,
               ctrl: wp.array(dtype=wp.float64), dx: wp.float64, dy: wp.float64,
               g: wp.float64, dry: wp.float64, cfl: wp.float64, stage_momentum_mode: int,
               linear_bed: int, metrics: wp.array(dtype=wp.vec3d)):
    k = wp.tid()
    size = cell_size(metrics, k, nx, dx, dy)
    if active[k] != 0:
        u = wp.float64(0.0)
        v = wp.float64(0.0)
        if q[k][0] > dry:
            u = q[k][1] / q[k][0]
            v = q[k][2] / q[k][0]
        # Use the immutable cap, not the concurrently reduced dt.
        depth = q[k][0] + ctrl[8] * (rain[k] + multiplier[k] * ctrl[12])
        if linear_bed != 0:
            # The positivity-limited face depth is bounded by twice the cell
            # depth, and the trace retains the cell velocity.
            depth *= wp.float64(2.0)
        wave = wp.sqrt(g * depth)
        ax = wp.abs(u) + wave
        ay = wp.abs(v) + wave
        j = k / nx
        i = k % nx
        west = j * (nx + 1) + i
        # A wet stage ghost can be deeper than initially dry land, or have a
        # greater velocity when extrapolated momentum meets a shallower stage.
        # Its incoming characteristics must participate in the stability bound.
        for offset in range(2):
            if bx[west + offset] == 3:
                hghost = wp.max(wp.float64(0.0), sx[west + offset] - bed[k])
                outward = wp.float64(2 * offset - 1)
                ghost = stage_boundary_state(q[k],hghost,dry,stage_momentum_mode,g,outward)
                velocity = wp.float64(0.0)
                if ghost[0] > dry:
                    velocity = wp.abs(ghost[1]) / ghost[0]
                ax = wp.max(ax, velocity + wp.sqrt(g * wp.max(ghost[0],wp.float64(0.0))))
            face_y = k + offset * nx
            if by[face_y] == 3:
                hghost = wp.max(wp.float64(0.0), sy[face_y] - bed[k])
                outward = wp.float64(2 * offset - 1)
                normal = wp.vec3d(q[k][0],q[k][2],q[k][1])
                ghost = stage_boundary_state(normal,hghost,dry,stage_momentum_mode,g,outward)
                velocity = wp.float64(0.0)
                if ghost[0] > dry:
                    velocity = wp.abs(ghost[1]) / ghost[0]
                ay = wp.max(ay, velocity + wp.sqrt(g * wp.max(ghost[0],wp.float64(0.0))))
        rate = ax / size[0] + ay / size[1]
        if rate > wp.float64(0.0):
            wp.atomic_min(ctrl, 2, cfl / rate)
            wp.atomic_min(ctrl, 14, cfl / rate)


@wp.func
def source_wave_bounds(k: int, q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
        rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
        infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64), fd: wp.array(dtype=wp.float64),
        conductivity: wp.array(dtype=wp.float64), soil: wp.array(dtype=wp.float64),
        ctrl: wp.array(dtype=wp.float64)):
    h = q[k][0]
    high = h + ctrl[8]*(rain[k]+multiplier[k]*ctrl[12])
    capacity = infil[k] + conductivity[k]
    if f0[k] != conductivity[k]:
        capacity += (f0[k]-conductivity[k])*wp.exp(-soil[k]/fd[k])
    low = wp.max(wp.float64(0.0), h-ctrl[8]*capacity)
    return wp.vec3d(high, low+bed[k], high+bed[k])


@wp.func
def cell_wave_interval(state: wp.vec3d, bounds: wp.vec3d, axis: int,
                       top: wp.float64, g: wp.float64, dry: wp.float64):
    zero = wp.float64(0.0)
    u0 = zero
    u1 = zero
    if state[0] > dry:
        u0 = state[axis+1]/state[0]
        u1 = state[axis+1]/bounds[0]
    umin = wp.min(u0,u1)
    umax = wp.max(u0,u1)
    hl = wp.max(zero,bounds[1]-top)
    hh = wp.max(zero,bounds[2]-top)
    if hl <= dry:
        umin = wp.min(umin,zero)
        umax = wp.max(umax,zero)
    return wp.vec4d(umin,umax,wp.sqrt(g*hl),wp.sqrt(g*hh))


@wp.func
def wave_interval_bound(left: wp.vec4d, right: wp.vec4d, g: wp.float64, dry: wp.float64):
    """Envelope of endpoints, valid star predictors and dry rarefactions.

    With positive predictor, star speeds are affine in u_L,u_R,c_L,c_R.
    Bounding those affine forms over source intervals is conservative without
    estimating a timestep from an inconsistent pre-source Riemann state.
    """
    sl = wp.min(left[0]-left[3],right[0]-right[3])
    sr = wp.max(left[1]+left[3],right[1]+right[3])
    sl = wp.min(sl,wp.float64(.75)*left[0]+wp.float64(.25)*right[0]+wp.float64(.5)*left[2]-wp.float64(1.5)*right[3])
    sr = wp.max(sr,wp.float64(.25)*left[1]+wp.float64(.75)*right[1]+wp.float64(1.5)*left[3]-wp.float64(.5)*right[2])
    if left[2]*left[2] <= g*dry:
        sl = wp.min(sl,right[0]-wp.float64(2.0)*right[3])
    if right[2]*right[2] <= g*dry:
        sr = wp.max(sr,left[1]+wp.float64(2.0)*left[3])
    return wp.max(wp.abs(sl),wp.abs(sr))


@wp.kernel
def star_cfl_reduce(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
        bed: wp.array(dtype=wp.float64), rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
        infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64), fd: wp.array(dtype=wp.float64),
        conductivity: wp.array(dtype=wp.float64), soil: wp.array(dtype=wp.float64),
        bx: wp.array(dtype=wp.int32), by: wp.array(dtype=wp.int32),
        sx: wp.array(dtype=wp.float64), sy: wp.array(dtype=wp.float64),
        nx: int, ny: int, ctrl: wp.array(dtype=wp.float64), dx: wp.float64, dy: wp.float64,
        g: wp.float64, dry: wp.float64, cfl: wp.float64, stage_mode: int, metrics: wp.array(dtype=wp.vec3d)):
    k = wp.tid()
    size = cell_size(metrics, k, nx, dx, dy)
    if active[k] == 0:
        return
    j = k/nx
    i = k%nx
    local_bounds = source_wave_bounds(k,q,bed,rain,multiplier,infil,f0,fd,conductivity,soil,ctrl)
    rates = wp.vec2d(wp.float64(0.0))
    for axis in range(2):
        for side in range(2):
            neighbor = int(-1)
            kind = int(0)
            stage = wp.float64(0.0)
            if axis == 0:
                face = j*(nx+1)+i+side
                kind = bx[face]
                stage = sx[face]
                if i+side > 0 and i+side < nx:
                    neighbor = k+2*side-1
            else:
                face = k+side*nx
                kind = by[face]
                stage = sy[face]
                if j+side > 0 and j+side < ny:
                    neighbor = k+(2*side-1)*nx
            interior = bool(False)
            if neighbor >= 0:
                interior = active[neighbor] != 0
            top = bed[k]
            if interior:
                top = wp.max(top,bed[neighbor])
            inside = cell_wave_interval(q[k],local_bounds,axis,top,g,dry)
            outside = inside
            if interior:
                neighbor_bounds = source_wave_bounds(neighbor,q,bed,rain,multiplier,infil,f0,fd,conductivity,soil,ctrl)
                outside = cell_wave_interval(q[neighbor],neighbor_bounds,axis,top,g,dry)
            elif kind <= 1:
                outside = wp.vec4d(-inside[1],-inside[0],inside[2],inside[3])
            elif kind == 3:
                hghost = wp.max(wp.float64(0.0),stage-bed[k])
                cb = wp.sqrt(g*hghost)
                outside = wp.vec4d(wp.float64(0.0),wp.float64(0.0),cb,cb)
                sources = rain[k]+multiplier[k]*ctrl[12]+infil[k]+f0[k] > wp.float64(0.0)
                if stage_mode == 2:
                    if sources:
                        maximum = wp.max(wp.abs(inside[0]),wp.abs(inside[1]))+wp.float64(2.0)*(inside[3]+cb)
                        outside = wp.vec4d(-maximum,maximum,wp.float64(0.0),wp.max(inside[3],cb))
                    else:
                        normal = q[k]
                        if axis == 1:
                            normal = wp.vec3d(q[k][0],q[k][2],q[k][1])
                        ghost = stage_boundary_state(normal,hghost,dry,stage_mode,g,wp.float64(2*side-1))
                        if ghost[0] > dry:
                            ug = ghost[1]/ghost[0]
                            cg = wp.sqrt(g*ghost[0])
                            outside = wp.vec4d(ug,ug,cg,cg)
                elif hghost > dry:
                    if stage_mode == 1:
                        outside = wp.vec4d(inside[0],inside[1],cb,cb)
                    else:
                        ug = q[k][axis+1]/hghost
                        outside = wp.vec4d(ug,ug,cb,cb)
                        if sources:
                            outside = wp.vec4d(wp.min(ug,wp.float64(0.0)),wp.max(ug,wp.float64(0.0)),cb,cb)
            if side == 0:
                speed = wave_interval_bound(outside,inside,g,dry)
            else:
                speed = wave_interval_bound(inside,outside,g,dry)
            rates[axis] = wp.max(rates[axis],speed)
    rate = rates[0]/size[0]+rates[1]/size[1]
    if rate > wp.float64(0.0):
        wp.atomic_min(ctrl,2,cfl/rate)
        wp.atomic_min(ctrl,14,cfl/rate)


@wp.kernel
def characteristic_source_bound(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
               rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
               infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
               bx: wp.array(dtype=wp.int32), by: wp.array(dtype=wp.int32),
               sx: wp.array(dtype=wp.float64), sy: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
               nx: int, ctrl: wp.array(dtype=wp.float64), dx: wp.float64, dy: wp.float64,
               g: wp.float64, dry: wp.float64, cfl: wp.float64, metrics: wp.array(dtype=wp.vec3d)):
    """Conservative envelope for every source-updated characteristic ghost.

    Rain dilutes velocity and withdrawal preserves it until the dry threshold.
    Thus |u_post| <= |u_old| and c_post <= sqrt(g*(h+cap*rain_max)).
    The characteristic state has |ub| <= |u_old|+2*c_max+2*c_external;
    critical and supercritical-outflow states satisfy the same envelope.
    Only cells with actual sources need this additional (loose) bound.
    """
    k = wp.tid()
    size = cell_size(metrics, k, nx, dx, dy)
    if active[k] != 0 and rain[k] + multiplier[k]*ctrl[12] + infil[k] + f0[k] > wp.float64(0.0):
        u = wp.float64(0.0)
        v = wp.float64(0.0)
        if q[k][0] > dry:
            u = wp.abs(q[k][1]/q[k][0])
            v = wp.abs(q[k][2]/q[k][0])
        ci = wp.sqrt(g*(q[k][0]+ctrl[8]*(rain[k]+multiplier[k]*ctrl[12])))
        ax = u+ci
        ay = v+ci
        j = k/nx
        i = k%nx
        for offset in range(2):
            face_x = j*(nx+1)+i+offset
            if bx[face_x] == 3:
                cb = wp.sqrt(g*wp.max(wp.float64(0.0),sx[face_x]-bed[k]))
                ax = wp.max(ax,u+wp.float64(2.0)*ci+wp.float64(2.0)*cb+wp.max(ci,cb))
            face_y = k+offset*nx
            if by[face_y] == 3:
                cb = wp.sqrt(g*wp.max(wp.float64(0.0),sy[face_y]-bed[k]))
                ay = wp.max(ay,v+wp.float64(2.0)*ci+wp.float64(2.0)*cb+wp.max(ci,cb))
        rate = ax/size[0]+ay/size[1]
        if rate > wp.float64(0.0):
            wp.atomic_min(ctrl,2,cfl/rate)
            wp.atomic_min(ctrl,14,cfl/rate)


@wp.kernel
def validate_characteristic(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
               rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
               infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
               fd: wp.array(dtype=wp.float64), conductivity: wp.array(dtype=wp.float64), soil: wp.array(dtype=wp.float64),
               bed: wp.array(dtype=wp.float64), bx: wp.array(dtype=wp.int32), by: wp.array(dtype=wp.int32),
               sx: wp.array(dtype=wp.float64), sy: wp.array(dtype=wp.float64), nx: int,
               ctrl: wp.array(dtype=wp.float64), g: wp.float64, dry: wp.float64):
    """Reject unsupported *post-source* states before any state/budget mutation."""
    k = wp.tid()
    if active[k] != 0:
        dt = ctrl[2]
        added = dt*(rain[k]+multiplier[k]*(ctrl[9]+wp.float64(0.5)*ctrl[11]*dt))
        capacity = infil[k]+conductivity[k]+(f0[k]-conductivity[k])*wp.exp(-soil[k]/fd[k])
        inside = source_state(q[k],added,wp.min(q[k][0]+added,dt*capacity))
        j = k/nx
        i = k%nx
        for offset in range(2):
            outward = wp.float64(2*offset-1)
            face_x = j*(nx+1)+i+offset
            if bx[face_x] == 3:
                ghost = stage_boundary_state(inside,wp.max(wp.float64(0.0),sx[face_x]-bed[k]),dry,2,g,outward)
                if ghost[0] < wp.float64(0.0):
                    wp.atomic_min(ctrl,7,wp.float64(-1.0))
            face_y = k+offset*nx
            if by[face_y] == 3:
                normal = wp.vec3d(inside[0],inside[2],inside[1])
                ghost = stage_boundary_state(normal,wp.max(wp.float64(0.0),sy[face_y]-bed[k]),dry,2,g,outward)
                if ghost[0] < wp.float64(0.0):
                    wp.atomic_min(ctrl,7,wp.float64(-1.0))


@wp.func
def apply_sources_at(k: int, q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
                  rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
                  infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
                  fd: wp.array(dtype=wp.float64), conductivity: wp.array(dtype=wp.float64),
                  soil: wp.array(dtype=wp.float64), rain_sum: wp.array(dtype=wp.float64),
                  ctrl: wp.array(dtype=wp.float64)):
    added = wp.float64(0.0)
    removed = wp.float64(0.0)
    if active[k] != 0 and ctrl[7] >= wp.float64(0.0):
        dt = ctrl[2]
        added = dt * (rain[k] + multiplier[k] * (ctrl[9] + wp.float64(0.5) * ctrl[11] * dt))
        available = q[k][0] + added
        capacity = infil[k] + conductivity[k] + (f0[k] - conductivity[k]) * wp.exp(-soil[k] / fd[k])
        removed = wp.min(available, dt * capacity)
        scale = wp.float64(0.0)
        if available > wp.float64(0.0):
            scale = (available - removed) / available
        q[k] = wp.vec3d(available - removed, q[k][1] * scale, q[k][2] * scale)
        soil[k] += removed
        rain_sum[k] += added
    return wp.vec2d(added, removed)


@wp.kernel
def apply_sources(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
                  rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
                  infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
                  fd: wp.array(dtype=wp.float64), conductivity: wp.array(dtype=wp.float64),
                  soil: wp.array(dtype=wp.float64), rain_sum: wp.array(dtype=wp.float64),
                  ctrl: wp.array(dtype=wp.float64)):
    apply_sources_at(wp.tid(), q, active, rain, multiplier, infil, f0, fd, conductivity, soil, rain_sum, ctrl)


@wp.kernel
def apply_sources_recorded(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
                  rain: wp.array(dtype=wp.float64), multiplier: wp.array(dtype=wp.float64),
                  infil: wp.array(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
                  fd: wp.array(dtype=wp.float64), conductivity: wp.array(dtype=wp.float64),
                  soil: wp.array(dtype=wp.float64), rain_sum: wp.array(dtype=wp.float64),
                  ctrl: wp.array(dtype=wp.float64), amounts: wp.array(dtype=wp.vec2d),
                  after_sources: wp.array(dtype=wp.vec3d)):
    k = wp.tid()
    amounts[k] = apply_sources_at(k, q, active, rain, multiplier, infil, f0, fd,
                                 conductivity, soil, rain_sum, ctrl)
    after_sources[k] = q[k]


@wp.func
def reconstruct(q: wp.vec3d, z: wp.float64, top: wp.float64, dry: wp.float64):
    depth = wp.max(wp.float64(0.0), q[0] + z - top)
    scale = wp.float64(0.0)
    if q[0] > dry:
        scale = depth / q[0]
    return wp.vec3d(depth, q[1] * scale, q[2] * scale)


@wp.func
def fv1_minmod(a: wp.float64, b: wp.float64):
    """Limit a directional increment to the smaller same-sign difference."""
    zero = wp.float64(0.0)
    if a > zero and b > zero:
        return wp.min(a, b)
    if a < zero and b < zero:
        return wp.max(a, b)
    return zero


@wp.func
def fv1_terrain_increment(
    k: int, q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), types: wp.array(dtype=wp.int32),
    nx: int, ny: int, axis: int, dry: wp.float64, metrics: wp.array(dtype=wp.vec3d)):
    """Return limited surface and bed increments across one wet cell.

    Interior slopes use adjacent active wet cells. A FREE face can continue
    the single wet interior difference. At wet/dry interfaces and other
    boundaries the affected cell retains its constant traces.
    """
    zero = wp.float64(0.0)
    flat = wp.vec2d(zero)
    h = q[k][0]
    if h <= dry:
        return flat
    stride = wp.where(axis == 0, 1, nx)
    position = wp.where(axis == 0, k % nx, k / nx)
    length = wp.where(axis == 0, nx, ny)
    face_lo = wp.where(axis == 0, k + k / nx, k)
    lo = k - stride
    hi = k + stride
    wet_lo = position > 0 and active[lo] != 0 and q[lo][0] > dry
    wet_hi = position + 1 < length and active[hi] != 0 and q[hi][0] > dry
    factors = increments(metrics, k, nx, axis)
    dz = zero
    deta = zero
    if wet_lo and wet_hi:
        dz_lo = bed[k] - bed[lo]
        dz_hi = bed[hi] - bed[k]
        dz = fv1_minmod(dz_lo * factors[0], dz_hi * factors[1])
        deta = fv1_minmod(((h - q[lo][0]) + dz_lo) * factors[0], ((q[hi][0] - h) + dz_hi) * factors[1])
    elif wet_lo and types[face_lo + stride] == 2:
        dz = bed[k] - bed[lo]
        deta = (h - q[lo][0]) + dz
        dz *= factors[0]
        deta *= factors[0]
    elif wet_hi and types[face_lo] == 2:
        dz = bed[hi] - bed[k]
        deta = (q[hi][0] - h) + dz
        dz *= factors[1]
        deta *= factors[1]
    if wp.float64(0.5) * wp.abs(deta - dz) >= h - dry:
        return flat
    return wp.vec2d(deta, dz)


@wp.func
def fv1_terrain_trace(q: wp.vec3d, increment: wp.vec2d, half_side: wp.float64, dry: wp.float64):
    """Trace depth and keep the cell velocity in both momentum components."""
    if q[0] <= dry:
        return q
    h = q[0] + half_side * (increment[0] - increment[1])
    scale = h / q[0]
    return wp.vec3d(h, q[1] * scale, q[2] * scale)


@wp.func
def faces_at(k: int, q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
          active: wp.array(dtype=wp.int32), types: wp.array(dtype=wp.int32),
          stages: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.vec3d),
          pressure: wp.array(dtype=wp.vec2d), nx: int, ny: int, axis: int,
          g: wp.float64, dry: wp.float64, stage_momentum_mode: int,
          ctrl: wp.array(dtype=wp.float64), flux_mode: int, linear_bed: int, metrics: wp.array(dtype=wp.vec3d)):
    if ctrl[7] < wp.float64(0.0):
        return
    left = int(-1)
    right = int(-1)
    if axis == 0:
        j = k / (nx + 1)
        i = k % (nx + 1)
        if i > 0:
            left = j * nx + i - 1
        if i < nx:
            right = j * nx + i
    else:
        j = k / nx
        i = k % nx
        if j > 0:
            left = (j - 1) * nx + i
        if j < ny:
            right = j * nx + i
    al = bool(False)
    ar = bool(False)
    if left >= 0:
        al = active[left] != 0
    if right >= 0:
        ar = active[right] != 0
    # Inactive pairs have the exact zero Riemann solution. Clear both
    # outputs, including pressure retained from a preceding wet step.
    if not al and not ar:
        flux[k] = wp.vec3d(wp.float64(0.0))
        pressure[k] = wp.vec2d(wp.float64(0.0))
        return
    ql = wp.vec3d(wp.float64(0.0))
    qr = wp.vec3d(wp.float64(0.0))
    zl = wp.float64(0.0)
    zr = wp.float64(0.0)
    if al:
        ql = q[left]
        zl = bed[left]
    if ar:
        qr = q[right]
        zr = bed[right]
    correction = wp.vec2d(wp.float64(0.0))
    if linear_bed != 0:
        half = wp.float64(0.5)
        inc_l = wp.vec2d(wp.float64(0.0))
        inc_r = wp.vec2d(wp.float64(0.0))
        if al:
            inc_l = fv1_terrain_increment(left, q, bed, active, types, nx, ny, axis, dry, metrics)
        if ar:
            inc_r = fv1_terrain_increment(right, q, bed, active, types, nx, ny, axis, dry, metrics)
        # Allocate -g h d(eta) to the two momentum flux residuals. The
        # shared Riemann flux remains the sole conservative mass transport.
        correction = half * g * wp.vec2d(-ql[0] * inc_l[0], qr[0] * inc_r[0])
        ql = fv1_terrain_trace(ql, inc_l, half, dry)
        qr = fv1_terrain_trace(qr, inc_r, -half, dry)
        if al and ar:
            # Work in a face-local datum so sub-cell increments are applied
            # after the subtraction of potentially large terrain elevations.
            zl = (zl - zr) + half * inc_l[1]
            zr = -half * inc_r[1]
    if axis == 1:
        ql = wp.vec3d(ql[0], ql[2], ql[1])
        qr = wp.vec3d(qr[0], qr[2], qr[1])
    wall = bool(False)
    if al != ar:
        inside = qr
        zin = zr
        if al:
            inside = ql
            zin = zl
        ghost = inside
        wall = types[k] <= 1
        if wall:
            ghost = wp.vec3d(inside[0], -inside[1], inside[2])
        elif types[k] == 3:
            outward = wp.float64(-1.0)
            if al:
                outward = wp.float64(1.0)
            ghost = stage_boundary_state(inside,wp.max(wp.float64(0.0),stages[k]-zin),dry,stage_momentum_mode,g,outward)
        if al:
            qr = ghost
        else:
            ql = ghost
        zl = zin
        zr = zin
    top = wp.max(zl, zr)
    ls = wp.vec3d(wp.float64(0.0))
    rs = wp.vec3d(wp.float64(0.0))
    if linear_bed != 0:
        ls = reconstruct(ql, zl - top, wp.float64(0.0), dry)
        rs = reconstruct(qr, zr - top, wp.float64(0.0), dry)
    else:
        ls = reconstruct(ql, zl, top, dry)
        rs = reconstruct(qr, zr, top, dry)
    # Apply this only after constructing boundary ghosts: a wet prescribed
    # stage can inundate an otherwise dry pair. No dry-depth tolerance is
    # used; every nonzero reconstructed depth retains the full HLL operator.
    if ls[0] == wp.float64(0.0) and rs[0] == wp.float64(0.0):
        flux[k] = wp.vec3d(wp.float64(0.0))
        pressure[k] = correction
        return
    f = wp.vec3d(wp.float64(0.0))
    if flux_mode < 4:
        f = hll(ls, rs, g, dry, flux_mode)
    else:
        evaluated = research_flux(left=ls, right=rs, g=g, dry=dry, mode=flux_mode)
        f = wp.vec3d(evaluated[0], evaluated[1], evaluated[2])
        if ctrl[15] != wp.float64(0.0):
            wp.atomic_add(ctrl, 16, wp.float64(1.0))
            if evaluated[3] > wp.float64(0.0):
                wp.atomic_add(ctrl, 16 + int(evaluated[3]), wp.float64(1.0))
    if wall:
        f = wp.vec3d(wp.float64(0.0), f[1], wp.float64(0.0))
    if al != ar and types[k] == 2 and ((al and f[0] < wp.float64(0.0)) or (ar and f[0] > wp.float64(0.0))):
        # Block advective exchange while retaining the inside hydrostatic
        # traction. Removing pressure creates an O(g h^2) acceleration even
        # as the incoming velocity tends to zero.
        f = wp.vec3d(wp.float64(0.0), wp.float64(0.5) * g * inside[0] * inside[0], wp.float64(0.0))
    if not al and not ar:
        f = wp.vec3d(wp.float64(0.0))
    if axis == 1:
        f = wp.vec3d(f[0], f[2], f[1])
    flux[k] = f
    pressure[k] = wp.vec2d(wp.float64(0.5) * g * ls[0] * ls[0], wp.float64(0.5) * g * rs[0] * rs[0])
    if linear_bed != 0:
        pressure[k] += correction


@wp.kernel
def faces(q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
          active: wp.array(dtype=wp.int32), types: wp.array(dtype=wp.int32),
          stages: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.vec3d),
          pressure: wp.array(dtype=wp.vec2d), nx: int, ny: int, axis: int,
          g: wp.float64, dry: wp.float64, stage_momentum_mode: int,
          ctrl: wp.array(dtype=wp.float64), flux_mode: int, linear_bed: int, metrics: wp.array(dtype=wp.vec3d)):
    faces_at(wp.tid(), q, bed, active, types, stages, flux, pressure, nx, ny, axis, g, dry, stage_momentum_mode, ctrl, flux_mode, linear_bed, metrics)


@wp.func
def draining_at(k: int, q: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.vec3d),
             fy: wp.array(dtype=wp.vec3d), theta: wp.array(dtype=wp.float64),
             ctrl: wp.array(dtype=wp.float64), nx: int, dx: wp.float64, dy: wp.float64):
    if ctrl[7] < wp.float64(0.0):
        return
    j = k / nx
    i = k % nx
    rate = (wp.max(fx[j * (nx + 1) + i + 1][0], wp.float64(0.0)) - wp.min(fx[j * (nx + 1) + i][0], wp.float64(0.0))) / dx
    rate += (wp.max(fy[(j + 1) * nx + i][0], wp.float64(0.0)) - wp.min(fy[j * nx + i][0], wp.float64(0.0))) / dy
    value = wp.float64(1.0)
    if rate * ctrl[2] > wp.float64(0.0):
        value = wp.min(value, q[k][0] / (rate * ctrl[2]))
    theta[k] = value


@wp.kernel
def draining(q: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.vec3d),
             fy: wp.array(dtype=wp.vec3d), theta: wp.array(dtype=wp.float64),
             ctrl: wp.array(dtype=wp.float64), nx: int, dx: wp.float64, dy: wp.float64):
    draining_at(wp.tid(), q, fx, fy, theta, ctrl, nx, dx, dy)


@wp.kernel
def grid_draining(q: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.vec3d),
                  fy: wp.array(dtype=wp.vec3d), theta: wp.array(dtype=wp.float64),
                  ctrl: wp.array(dtype=wp.float64), nx: int, dx: wp.float64, dy: wp.float64,
                  metrics: wp.array(dtype=wp.vec3d)):
    k = wp.tid()
    size = cell_size(metrics, k, nx, dx, dy)
    draining_at(k, q, fx, fy, theta, ctrl, nx, size[0], size[1])


@wp.func
def limit_faces_at(k: int, flux: wp.array(dtype=wp.vec3d), theta: wp.array(dtype=wp.float64),
                active: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64),
                ctrl: wp.array(dtype=wp.float64), nx: int, ny: int, axis: int, width: wp.float64):
    if ctrl[7] < wp.float64(0.0):
        return
    donor = int(-1)
    if axis == 0:
        j = k / (nx + 1)
        i = k % (nx + 1)
        if flux[k][0] >= wp.float64(0.0) and i > 0:
            donor = j * nx + i - 1
        elif flux[k][0] < wp.float64(0.0) and i < nx:
            donor = j * nx + i
    else:
        j = k / nx
        i = k % nx
        if flux[k][0] >= wp.float64(0.0) and j > 0:
            donor = (j - 1) * nx + i
        elif flux[k][0] < wp.float64(0.0) and j < ny:
            donor = j * nx + i
    if donor >= 0:
        if active[donor] != 0:
            flux[k] = flux[k] * theta[donor]
    volume[k] += flux[k][0] * ctrl[2] * width


@wp.kernel
def limit_faces(flux: wp.array(dtype=wp.vec3d), theta: wp.array(dtype=wp.float64),
                active: wp.array(dtype=wp.int32), volume: wp.array(dtype=wp.float64),
                ctrl: wp.array(dtype=wp.float64), nx: int, ny: int, axis: int, width: wp.float64, metrics: wp.array(dtype=wp.vec3d)):
    limit_faces_at(wp.tid(), flux, theta, active, volume, ctrl, nx, ny, axis, face_span(metrics, wp.tid(), nx, axis, width))


@wp.func
def update_at(k: int, q: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.vec3d), fy: wp.array(dtype=wp.vec3d),
           px: wp.array(dtype=wp.vec2d), py: wp.array(dtype=wp.vec2d),
           active: wp.array(dtype=wp.int32), manning: wp.array(dtype=wp.float64),
           maximum: wp.array(dtype=wp.float64), inflow: wp.array(dtype=wp.float64),
           outflow: wp.array(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64),
           nx: int, ny: int, dx: wp.float64, dy: wp.float64, g: wp.float64, dry: wp.float64,
           linear_bed: int):
    if active[k] != 0 and ctrl[7] >= wp.float64(0.0):
        j = k / nx
        i = k % nx
        w = j * (nx + 1) + i
        e = w + 1
        s = k
        n = k + nx
        dt = ctrl[2]
        # Remove each reconstructed pressure before differencing. The omitted
        # cell-local 0.5*g*h^2 cancels, preserving a lake even at large datums.
        fw = fx[w] - wp.vec3d(wp.float64(0.0), px[w][1], wp.float64(0.0))
        fe = fx[e] - wp.vec3d(wp.float64(0.0), px[e][0], wp.float64(0.0))
        fs = fy[s] - wp.vec3d(wp.float64(0.0), wp.float64(0.0), py[s][1])
        fn = fy[n] - wp.vec3d(wp.float64(0.0), wp.float64(0.0), py[n][0])
        value = q[k] + dt / dx * (fw - fe) + dt / dy * (fs - fn)
        if value[0] < wp.float64(-1.e-12) or not wp.isfinite(value[0]) or not wp.isfinite(value[1]) or not wp.isfinite(value[2]):
            wp.atomic_add(ctrl, 7, wp.float64(1.0))
        depth = wp.max(value[0], wp.float64(0.0))
        hu = wp.float64(0.0)
        hv = wp.float64(0.0)
        if depth > dry:
            drag = dt * g * manning[k] * manning[k] * wp.sqrt(value[1] * value[1] + value[2] * value[2]) / wp.pow(depth, wp.float64(7.0) / wp.float64(3.0))
            denominator = wp.float64(1.0) + drag
            if linear_bed != 0:
                # Solve the backward-Euler vector Manning equation for the
                # new momentum magnitude. This preserves a steady balance
                # with the preceding bed acceleration at finite timestep.
                denominator = wp.float64(0.5) * (wp.float64(1.0) + wp.sqrt(wp.float64(1.0) + wp.float64(4.0) * drag))
            hu = value[1] / denominator
            hv = value[2] / denominator
        q[k] = wp.vec3d(depth, hu, hv)
        maximum[k] = wp.max(maximum[k], depth)
        bw = bool(i == 0)
        be = bool(i == nx - 1)
        bs = bool(j == 0)
        bn = bool(j == ny - 1)
        if i > 0:
            bw = active[k - 1] == 0
        if i < nx - 1:
            be = active[k + 1] == 0
        if j > 0:
            bs = active[k - nx] == 0
        if j < ny - 1:
            bn = active[k + nx] == 0
        a = wp.float64(0.0)
        b = wp.float64(0.0)
        c = wp.float64(0.0)
        d = wp.float64(0.0)
        if bw:
            a = -fx[w][0] * dy * dt
        if be:
            b = fx[e][0] * dy * dt
        if bs:
            c = -fy[s][0] * dx * dt
        if bn:
            d = fy[n][0] * dx * dt
        outflow[k] += wp.max(a, wp.float64(0.0)) + wp.max(b, wp.float64(0.0)) + wp.max(c, wp.float64(0.0)) + wp.max(d, wp.float64(0.0))
        inflow[k] -= wp.min(a, wp.float64(0.0)) + wp.min(b, wp.float64(0.0)) + wp.min(c, wp.float64(0.0)) + wp.min(d, wp.float64(0.0))


@wp.kernel
def update(q: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.vec3d), fy: wp.array(dtype=wp.vec3d),
           px: wp.array(dtype=wp.vec2d), py: wp.array(dtype=wp.vec2d),
           active: wp.array(dtype=wp.int32), manning: wp.array(dtype=wp.float64),
           maximum: wp.array(dtype=wp.float64), inflow: wp.array(dtype=wp.float64),
           outflow: wp.array(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64),
           nx: int, ny: int, dx: wp.float64, dy: wp.float64, g: wp.float64, dry: wp.float64,
           linear_bed: int, metrics: wp.array(dtype=wp.vec3d)):
    size = cell_size(metrics, wp.tid(), nx, dx, dy)
    update_at(wp.tid(), q, fx, fy, px, py, active, manning, maximum, inflow, outflow, ctrl, nx, ny, size[0], size[1], g, dry, linear_bed)


@wp.kernel
def finish_step(ctrl: wp.array(dtype=wp.float64), condition: wp.array(dtype=wp.int32),
                histogram: wp.array(dtype=wp.int64), minimum_dt: wp.float64):
    if ctrl[7] < wp.float64(0.0):
        condition[0] = 0
        return
    dt = ctrl[2]
    if dt <= wp.float64(0.0) or ctrl[0] + dt == ctrl[0]:
        ctrl[7] += wp.float64(1.0)
    if ctrl[14] < minimum_dt:
        ctrl[7] += wp.float64(1.0)
    ctrl[0] += dt
    ctrl[3] += wp.float64(1.0)
    ctrl[4] = wp.min(ctrl[4], dt)
    ctrl[5] = wp.max(ctrl[5], dt)
    ctrl[6] += dt * dt
    if dt > wp.float64(0.0):
        bucket = wp.clamp(int(wp.floor(wp.log(dt) / wp.log(wp.float64(2.0)))) + 32, 0, 63)
        histogram[bucket] += wp.int64(1)
    condition[0] = int(ctrl[0] < ctrl[1] and ctrl[7] == wp.float64(0.0) and ctrl[3] < ctrl[13])
