"""FP64 MUSCL shallow water on face-balanced blocks and quadtrees.

The reconstruction is in cell-width units. The two traces on a hanging
face meet at the midpoint of the same subface. All stage buffers are
private until both the donor limit and the stage CFL tests have passed.
"""

import numpy as np
import warp as wp

from . import full_swe_kernels as swe
from . import fv2_kernels as fv2
from .leaf_transport import Connections, reduction_size
from .local_fv1 import (
    Cells,
    Faces,
    LocalFV1Solver,
    _begin,
    _boundary_value,
    _commit_step,
    _draining,
    _finish,
    _index,
    _inflow_flux,
    _normal_depth_flux,
    _open_step,
    _rotate,
)
from .solver_defaults import DEFAULT_SOLVER_METHOD, canonical_solver_method

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class Reconstruction:
    width: wp.array(dtype=wp.vec2d)
    offset: wp.array(dtype=wp.vec4d)
    metric: wp.array(dtype=wp.float64)
    skew: wp.array(dtype=wp.vec4d)
    complete: wp.array(dtype=wp.int32)
    neighbours: wp.array(dtype=wp.vec4i)
    sx: wp.array(dtype=wp.vec4d)
    sy: wp.array(dtype=wp.vec4d)
    trace: wp.array(dtype=wp.vec3d)
    primitive: wp.array(dtype=wp.vec4d)


def _geometry(graph):
    grid = graph.grid
    # Build geometry once, using integer grid coordinates where available.
    if hasattr(grid, "_leaves"):
        ticks = np.asarray(grid._leaves)
        xy = (ticks[:, :2]+.5*ticks[:, 2:])*grid._unit
    else:
        xy = grid.centres
    l, r, axis = grid.left, grid.right, grid.axis
    widths = grid.widths
    middle = xy[np.where(widths[l, axis] < widths[r, axis], l, r), 1-axis]
    offset = np.zeros((graph.m, 4))
    rows = np.arange(graph.m)
    for i, origin, sign in ((l, 0, 1), (r, 2, -1)):
        offset[rows, origin+axis] = .5*sign
        offset[rows, origin+1-axis] = (middle-xy[i, 1-axis])/widths[i, 1-axis]

    # Same stable signed incidence order as leaf_transport.connections.
    order = np.argsort(np.r_[l, r], kind="stable")
    owner, other = np.r_[l, r][order], np.r_[r, l][order]
    d = np.tile(axis, 2)[order]
    side = 2*d+(order < graph.m)
    span = np.tile(grid.span, 2)[order]
    coverage = span/widths[owner, 1-d]
    distance = (xy[other]-xy[owner])/widths[owner]
    metric = coverage/distance[np.arange(order.size), d]
    skew = np.zeros((graph.n, 4))
    np.add.at(skew, (owner, side), metric*distance[np.arange(order.size), 1-d])
    # A partial exterior has the complementary first moment of its
    # interior subfaces. Keep the exact side ordering used by LocalFV1Solver.
    moments = np.zeros_like(skew)
    tangent = np.r_[offset[rows, 1-axis], offset[rows, 3-axis]][order]
    np.add.at(moments, (owner, side), span*tangent)
    pieces = [offset]
    complete = np.full(graph.n, 3, dtype=np.int32)
    for j, name in enumerate(("west", "east", "south", "north")):
        ids, length = graph.boundary(name)
        ext = np.zeros((ids.size, 4))
        k = 0 if j % 2 else 2
        ext[:, k+j//2] = .5 if j % 2 else -.5
        ext[:, k+1-j//2] = -moments[ids, j]/length
        pieces.append(ext)
        complete[ids] &= ~(1 << (j//2))

    def upload(a, dtype):
        return wp.array(a, dtype=dtype, device=graph.device)

    geom = Reconstruction()
    geom.width = upload(widths, wp.vec2d)
    geom.offset = upload(np.concatenate(pieces), wp.vec4d)
    geom.metric = graph.upload(metric)
    geom.skew = upload(skew, wp.vec4d)
    geom.complete = upload(complete, wp.int32)
    # The common interior stencil has four aligned unit differences.
    # Exclude even slight deviations in the stored metrics so this path
    # leaves the arithmetic on graded cells and split faces unchanged.
    neighbours = np.full((graph.n, 4), -1, dtype=np.int32)
    neighbours[owner, side] = other
    # A whole exterior side contributes a zero difference, so both
    # limiters return zero along its axis. Split and partial sides must
    # still use the general stencil, even where their moments cancel.
    present = neighbours >= 0
    full_axes = (present[:, 0] & present[:, 1]).astype(np.int32)
    full_axes += 2 * (present[:, 2] & present[:, 3])
    regular = (full_axes == complete) & (np.bincount(owner, minlength=graph.n) == present.sum(axis=1))
    regular &= (skew == 0.).all(axis=1)
    neighbours = np.where(present, neighbours, np.arange(graph.n, dtype=np.int32)[:, None])
    regular[owner[(coverage != 1.) | (metric != np.where(order < graph.m, 1., -1.))]] = False
    neighbours[~regular] = -1
    geom.neighbours = upload(neighbours, wp.vec4i)
    geom.sx, geom.sy = (wp.empty(graph.n, dtype=wp.vec4d, device=graph.device) for _ in range(2))
    geom.trace = wp.empty(graph.n, dtype=wp.vec3d, device=graph.device)
    geom.primitive = wp.empty(0, dtype=wp.vec4d, device=graph.device)
    return geom


@wp.func
def _cell_limit(q: wp.vec3d, width: wp.vec2d, gravity: wp.float64, cfl: wp.float64, dry: wp.float64):
    if q[0] > dry:
        wave = wp.sqrt(gravity*q[0])
        rate = wp.max((wp.abs(q[1])/q[0]+wave)/width[0],
                      (wp.abs(q[2])/q[0]+wave)/width[1])
        # Leave headroom for the reconstructed face signal.
        return wp.float64(.45)*cfl/rate
    return wp.float64(1.e300)


@wp.kernel
def _propose(c: Cells, width: wp.array(dtype=wp.vec2d), ctrl: wp.array(dtype=wp.float64),
             gravity: wp.float64, cfl: wp.float64, dry: wp.float64, lanes: int,
             cells: wp.array(dtype=wp.int32), count: int):
    if ctrl[0] >= ctrl[1] or ctrl[4] != wp.float64(0.):
        return
    tid = wp.tid()
    limit = wp.float64(1.e300)
    if tid < count:
        i = _index(cells, tid)
        limit = _cell_limit(c.q[i], width[i], gravity, cfl, dry)
    if lanes > 1:
        limit = wp.tile_min(wp.tile(limit))[0]
    if tid % lanes == 0:
        wp.atomic_min(ctrl, 2, limit)


@wp.func
def _source(q: wp.vec3d, rain: wp.float64, infil: wp.float64, n: wp.float64,
            dt: wp.float64, gravity: wp.float64, dry: wp.float64):
    zero = wp.float64(0.)
    if q[0] == zero and rain == zero:
        return wp.vec4d(zero)
    duration = wp.float64(.5)*dt
    if rain == zero and infil == zero:
        # The two Manning updates straddle an identity exchange here.
        # Share h^(7/3) but keep the two momentum roundings in order.
        if q[0] <= dry:
            return wp.vec4d(q[0], zero, zero, zero)
        momentum = wp.vec2d(q[1], q[2])
        if n != zero and (q[1] != zero or q[2] != zero):
            power = wp.pow(q[0], wp.float64(7.)/wp.float64(3.))
            scale = wp.float64(.5)*duration*gravity*n*n
            for _ in range(2):
                if momentum[0] != zero or momentum[1] != zero:
                    beta = scale*wp.length(momentum)/power
                    momentum = momentum/(wp.float64(1.)+beta)
        return wp.vec4d(q[0], momentum[0], momentum[1], zero)
    # Symmetric Manning and constant-rate mass exchange, with finite supply.
    before = fv2.drag(q, n, wp.float64(.5)*duration, gravity, dry)
    change = fv2.water_exchange(before, zero, rain, duration, infil, zero, zero, zero, dry)
    wet = wp.vec3d(change[0], before[1]*change[1], before[2]*change[1])
    after = fv2.drag(wet, n, wp.float64(.5)*duration, gravity, dry)
    return wp.vec4d(after[0], after[1], after[2], change[3])


@wp.kernel
def _start(c: Cells, base: wp.array(dtype=wp.vec3d), ctrl: wp.array(dtype=wp.float64),
           gravity: wp.float64, dry: wp.float64, cells: wp.array(dtype=wp.int32),
           primitive: wp.array(dtype=wp.vec4d), cached: int):
    if ctrl[2] <= wp.float64(0.):
        return
    i = _index(cells, wp.tid())
    wet = _source(c.q[i], c.rain[i], c.infil[i], c.roughness[i], ctrl[2], gravity, dry)
    base[i] = wp.vec3d(wet[0], wet[1], wet[2])
    c.transfer[i] = wet[3]*c.area[i]
    if cached != 0:
        # Each velocity pair feeds five regular stencils. Also flag the
        # only cells capable of triggering the adaptive compression rule.
        h = wet[0]
        flow = wp.vec4d(wp.float64(0.))
        if h > dry:
            threshold = wp.float64(.64)*(gravity*h*h*h)
            fast = wp.max(wet[1]*wet[1], wet[2]*wet[2]) > threshold
            flow = wp.vec4d(h, wet[1]/h, wet[2]/h, wp.float64(fast))
        primitive[i] = flow


@wp.func
def _limit(a: wp.vec4d, b: wp.vec4d, rule: int):
    slopes = fv2.surface_bed_slopes(a[1], b[1], a[0], b[0], rule)
    return wp.vec4d(slopes[0], slopes[1], fv2.limited(a[2], b[2], rule), fv2.limited(a[3], b[3], rule))


@wp.func
def _general_slopes(i: int, conn: Connections, axis: wp.array(dtype=wp.int32), geom: Reconstruction,
                    bed: wp.array(dtype=wp.float64), q: wp.array(dtype=wp.vec3d),
                    gravity: wp.float64, dry: wp.float64, limiter: int):
    h = q[i][0]
    u, v = q[i][1]/h, q[i][2]/h
    zero = wp.float64(0.)
    flat = wp.vec4d(zero)
    valid = geom.complete[i]
    # Give every loop accumulator its own Warp value. Reusing a single
    # zero vector here aliases the loop variables during code generation.
    a, b = wp.vec4d(zero), wp.vec4d(zero)
    c, d = wp.vec4d(zero), wp.vec4d(zero)
    rule = wp.min(limiter, 1)
    for p in range(conn.offsets[i], conn.offsets[i+1]):
        k = conn.edges[p]
        e = wp.abs(k)-1
        j = wp.where(k > 0, conn.right[e], conn.left[e])
        other = q[j]
        direction = axis[e]
        if other[0] <= dry:
            valid = valid & ~(1 << direction)
        else:
            if limiter == 2 and fv2.compression_rule(q[conn.left[e]], q[conn.right[e]], direction, gravity) == 0:
                rule = 0
            delta = geom.metric[p]*wp.vec4d(other[0]-h, bed[j]-bed[i],
                                              other[1]/other[0]-u, other[2]/other[0]-v)
            if direction == 0:
                if k > 0:
                    b += delta
                else:
                    a += delta
            else:
                if k > 0:
                    d += delta
                else:
                    c += delta

    # Invert the 2x2 system for centre offsets, then subtract tangential
    # changes before limiting the two directional differences separately.
    skew = geom.skew[i]
    x = wp.float64(.5)*(a+b)
    y = wp.float64(.5)*(c+d)
    kx = wp.float64(.5)*(skew[0]+skew[1])
    ky = wp.float64(.5)*(skew[2]+skew[3])
    sx, sy = flat, flat
    if valid == 3:
        inv = wp.float64(1.)/(wp.float64(1.)-kx*ky)
        gx, gy = inv*(x-kx*y), inv*(y-ky*x)
        sx = _limit(a-skew[0]*gy, b-skew[1]*gy, rule)
        sy = _limit(c-skew[2]*gx, d-skew[3]*gx, rule)
    elif valid == 1:
        sx = _limit(a, b, rule)
    elif valid == 2:
        sy = _limit(c, d, rule)
    return sx, sy


@wp.func
def _regular_slope(lo: wp.vec3d, hi: wp.vec3d, zlo: wp.float64, zhi: wp.float64,
                   h: wp.float64, z: wp.float64, u: wp.float64, v: wp.float64,
                   rule: int, dry: wp.float64):
    if lo[0] <= dry or hi[0] <= dry:
        return wp.vec4d(wp.float64(0.))
    return _limit(wp.vec4d(h-lo[0], z-zlo, u-lo[1]/lo[0], v-lo[2]/lo[0]),
                  wp.vec4d(hi[0]-h, zhi-z, hi[1]/hi[0]-u, hi[2]/hi[0]-v), rule)


@wp.func
def _cached_slope(lo: wp.vec4d, hi: wp.vec4d, zlo: wp.float64, zhi: wp.float64,
                  mid: wp.vec4d, z: wp.float64, rule: int):
    if lo[0] == wp.float64(0.) or hi[0] == wp.float64(0.):
        return wp.vec4d(wp.float64(0.))
    return _limit(wp.vec4d(mid[0]-lo[0], z-zlo, mid[1]-lo[1], mid[2]-lo[2]),
                  wp.vec4d(hi[0]-mid[0], zhi-z, hi[1]-mid[1], hi[2]-mid[2]), rule)


@wp.func
def _predict(width: wp.vec2d, base: wp.vec3d, sx: wp.vec4d, sy: wp.vec4d,
             u: wp.float64, v: wp.float64, dt: wp.float64, gravity: wp.float64,
             dry: wp.float64, hancock: int):
    h = base[0]
    flat = wp.vec4d(wp.float64(0.))
    hx, hy = sx[0]-sx[1], sy[0]-sy[1]
    excursion = wp.float64(.5)*(wp.abs(hx)+wp.abs(hy))
    candidate = base
    if hancock != 0:
        tx = wp.float64(.5)*dt/width[0]
        ty = wp.float64(.5)*dt/width[1]
        dh = -tx*(u*hx+h*sx[2])-ty*(v*hy+h*sy[3])
        du = -tx*(u*sx[2]+gravity*sx[0])-ty*v*sy[2]
        dv = -tx*u*sx[3]-ty*(v*sy[3]+gravity*sy[0])
        candidate = base+wp.vec3d(dh, u*dh+h*du, v*dh+h*dv)
    if wp.min(h, candidate[0]) > dry+excursion and wp.isfinite(candidate):
        return sx, sy, candidate
    return flat, flat, base


@wp.kernel
def _reconstruct_cached(geom: Reconstruction, bed: wp.array(dtype=wp.float64),
                        q: wp.array(dtype=wp.vec3d), ctrl: wp.array(dtype=wp.float64),
                        gravity: wp.float64, dry: wp.float64, limiter: int,
                        cells: wp.array(dtype=wp.int32)):
    if ctrl[2] <= wp.float64(0.):
        return
    i = cells[wp.tid()]
    base = q[i]
    if base[0] <= dry or geom.complete[i] == 0:
        geom.trace[i] = base
        geom.sx[i] = wp.vec4d(wp.float64(0.))
        geom.sy[i] = wp.vec4d(wp.float64(0.))
        return
    ids = geom.neighbours[i]
    mid = geom.primitive[i]
    w, e = geom.primitive[ids[0]], geom.primitive[ids[1]]
    s, n = geom.primitive[ids[2]], geom.primitive[ids[3]]
    rule = wp.min(limiter, 1)
    if limiter == 2 and mid[3]+w[3]+e[3]+s[3]+n[3] != wp.float64(0.) and (
            (w[0] > dry and fv2.compression_rule(q[ids[0]], base, 0, gravity) == 0)
            or (e[0] > dry and fv2.compression_rule(base, q[ids[1]], 0, gravity) == 0)
            or (s[0] > dry and fv2.compression_rule(q[ids[2]], base, 1, gravity) == 0)
            or (n[0] > dry and fv2.compression_rule(base, q[ids[3]], 1, gravity) == 0)):
        rule = 0
    sx = _cached_slope(w, e, bed[ids[0]], bed[ids[1]], mid, bed[i], rule)
    sy = _cached_slope(s, n, bed[ids[2]], bed[ids[3]], mid, bed[i], rule)
    ax, ay, trace = _predict(geom.width[i], base, sx, sy, mid[1], mid[2], ctrl[2], gravity, dry, 1)
    geom.sx[i] = ax
    geom.sy[i] = ay
    geom.trace[i] = trace


@wp.kernel
def _reconstruct(conn: Connections, axis: wp.array(dtype=wp.int32), geom: Reconstruction,
                 bed: wp.array(dtype=wp.float64), q: wp.array(dtype=wp.vec3d),
                 ctrl: wp.array(dtype=wp.float64), gravity: wp.float64, dry: wp.float64,
                 limiter: int, hancock: int, cells: wp.array(dtype=wp.int32)):
    if ctrl[2] <= wp.float64(0.):
        return
    i = _index(cells, wp.tid())
    base = q[i]
    h = base[0]
    flat = wp.vec4d(wp.float64(0.))
    if h <= dry or geom.complete[i] == 0:
        geom.trace[i] = base
        geom.sx[i] = flat
        geom.sy[i] = flat
        return
    u, v = base[1]/h, base[2]/h
    ids = geom.neighbours[i]
    if ids[0] >= 0:
        west, east, south, north = q[ids[0]], q[ids[1]], q[ids[2]], q[ids[3]]
        rule = wp.min(limiter, 1)
        if limiter == 2 and (
                (west[0] > dry and fv2.compression_rule(west, base, 0, gravity) == 0)
                or (east[0] > dry and fv2.compression_rule(base, east, 0, gravity) == 0)
                or (south[0] > dry and fv2.compression_rule(south, base, 1, gravity) == 0)
                or (north[0] > dry and fv2.compression_rule(base, north, 1, gravity) == 0)):
            rule = 0
        sx = _regular_slope(west, east, bed[ids[0]], bed[ids[1]], h, bed[i], u, v, rule, dry)
        sy = _regular_slope(south, north, bed[ids[2]], bed[ids[3]], h, bed[i], u, v, rule, dry)
    else:
        sx, sy = _general_slopes(i, conn, axis, geom, bed, q, gravity, dry, limiter)

    ax, ay, trace = _predict(geom.width[i], base, sx, sy, u, v, ctrl[2], gravity, dry, hancock)
    geom.sx[i] = ax
    geom.sy[i] = ay
    geom.trace[i] = trace


@wp.func
def _primitive(q: wp.vec3d, dry: wp.float64):
    r = fv2.wet_inverse(q[0], dry)
    return wp.vec3d(q[0], r*q[1], r*q[2])


@wp.func
def _correction(h: wp.float64, delta: wp.vec4d, cut: wp.float64, gravity: wp.float64):
    # Hydrostatic pressure minus the reconstructed free-surface increment.
    # On a level bed the correction is constant around a cell, even if
    # only one side is split. At rest the two cut pressures cancel exactly.
    half = wp.float64(.5)
    return gravity*(half*cut*cut-delta[0]*(h+half*(delta[0]-delta[1])))


@wp.func
def _face(c: Cells, f: Faces, geom: Reconstruction, k: int,
          gravity: wp.float64, dry: wp.float64, cfl: wp.float64):
    zero = wp.float64(0.)
    a, b = f.conn.left[k], f.conn.right[k]
    axis = f.axis[k]
    i, j = wp.where(a >= 0, a, b), wp.where(b >= 0, b, a)
    # Empty traces have zero slopes. Clear the previous flux as a front
    # recedes, but keep stage and discharge faces live on dry ground.
    if f.kind[k] <= 2 and geom.trace[i][0] == zero and geom.trace[j][0] == zero:
        f.pressure[k] = wp.vec2d(zero)
        f.flux[k] = wp.vec3d(zero)
        return wp.float64(1.e300)
    dr = geom.offset[k]
    dl = dr[0]*geom.sx[i]+dr[1]*geom.sy[i]
    dh = dr[2]*geom.sx[j]+dr[3]*geom.sy[j]
    jump = (c.bed[j]-c.bed[i])+(dh[1]-dl[1])
    if f.kind[k] != 0:
        jump = zero
    ql, qr = geom.trace[i], geom.trace[j]
    two = wp.float64(2.)
    left = fv2.cut_trace(ql, fv2.wet_inverse(ql[0], dry), two*dl, wp.float64(1.), jump, axis, dry)
    right = fv2.cut_trace(qr, fv2.wet_inverse(qr[0], dry), two*dh, wp.float64(1.), -jump, axis, dry)
    if f.kind[k] != 0:
        inside = wp.where(a < 0, right, left)
        ghost = inside
        if f.kind[k] == 1:
            ghost = wp.vec3d(inside[0], -inside[1], inside[2])
        elif f.kind[k] == 3:
            level = _boundary_value(f, k)-c.bed[i]-wp.where(a < 0, dh[1], dl[1])
            state = wp.vec3d(inside[0], inside[1]*inside[0], inside[2]*inside[0])
            ghost = _primitive(swe.stage_ghost(state, wp.max(zero, level), dry, 1), dry)
        if a < 0:
            left = ghost
        else:
            right = ghost
    p = wp.vec2d(_correction(ql[0], dl, left[0], gravity), _correction(qr[0], dh, right[0], gravity))
    if f.kind[k] >= 4:
        f.pressure[k] = p
        state = wp.where(a < 0, right, left)
        if f.kind[k] == 5:
            return _normal_depth_flux(f, k, state[0], state[1], state[2], gravity, cfl)
        return _inflow_flux(f, k, state[0], state[1], gravity, cfl)
    flux = fv2.primitive_contact(left, right, gravity, dry)
    f.pressure[k] = p
    value = wp.vec3d(flux[0], flux[1], flux[2])
    if f.kind[k] == 1:
        value = wp.vec3d(zero, flux[1], zero)
    elif f.kind[k] == 2 and ((a < 0 and flux[0] > zero) or (b < 0 and flux[0] < zero)):
        value = wp.vec3d(zero, wp.where(a < 0, p[1], p[0]), zero)
    f.flux[k] = _rotate(value, axis)
    if flux[3] > zero:
        return wp.float64(.5)*cfl*f.geometry[k][1]/flux[3]
    return wp.float64(1.e300)


@wp.kernel
def _riemann(c: Cells, f: Faces, geom: Reconstruction, ctrl: wp.array(dtype=wp.float64),
             gravity: wp.float64, dry: wp.float64, cfl: wp.float64, lanes: int,
             faces: wp.array(dtype=wp.int32), count: int, guard: wp.array(dtype=wp.int32)):
    if ctrl[2] <= wp.float64(0.):
        return
    tid = wp.tid()
    limit = wp.float64(1.e300)
    if tid < count:
        k = _index(faces, tid)
        limit = _face(c, f, geom, k, gravity, dry, cfl)
        if guard.shape[0] != 0 and f.flux[k][0] != wp.float64(0.):
            a, b = f.conn.left[k], f.conn.right[k]
            if (a >= 0 and guard[a] != 2) or (b >= 0 and guard[b] != 2):
                # A dry bank would exchange mass. Hold the entire trial
                # before any conserved state or ledger entry is changed.
                wp.atomic_max(ctrl, 8, wp.float64(1.))
    if lanes > 1:
        limit = wp.tile_min(wp.tile(limit))[0]
    if tid % lanes == 0:
        wp.atomic_min(ctrl, 6, limit)


@wp.kernel
def _check(ctrl: wp.array(dtype=wp.float64), final: int):
    if ctrl[8] != wp.float64(0.):
        if ctrl[2] > wp.float64(0.):
            ctrl[6] = ctrl[2]
        ctrl[2] = wp.float64(0.)
        return
    if ctrl[2] > ctrl[6]:
        ctrl[2] = wp.float64(0.)
        ctrl[6] *= wp.float64(.95)
        ctrl[7] += wp.float64(1.)
        if ctrl[7] >= wp.float64(12.):
            ctrl[4] = wp.float64(1.)
    elif final != 0 and ctrl[2] > wp.float64(0.):
        ctrl[7] = wp.float64(0.)
        if final == 2:
            # Reuse the accepted face bound's slot for the next cell CFL.
            ctrl[6] = wp.float64(1.e300)


@wp.kernel
def _accept(c: Cells, f: Faces, ctrl: wp.array(dtype=wp.float64), stage: int,
            counter: wp.array(dtype=wp.float64), faces: wp.array(dtype=wp.int32)):
    # A water-only step without a limited donor already has the accepted flux.
    if ctrl[2] <= wp.float64(0.) or (ctrl[9] == wp.float64(0.) and ctrl[10] == wp.float64(0.)):
        return
    k = _index(faces, wp.tid())
    flux = f.flux[k]
    donor = wp.where(flux[0] >= wp.float64(0.), f.conn.left[k], f.conn.right[k])
    if donor >= 0:
        flux *= c.theta[donor]
    f.flux[k] = flux
    if ctrl[9] == wp.float64(0.):
        return
    q = flux[0]*f.geometry[k][0]*ctrl[2]
    if stage == 2 and k < counter.shape[0]:
        previous = f.volume[k]
        # The signed net closes the water equation. The smaller opposing
        # contribution is also needed by both donor rows in transport.
        counter[k] = wp.float64(0.)
        if (previous < wp.float64(0.)) != (q < wp.float64(0.)):
            counter[k] = wp.float64(.5)*wp.min(wp.abs(previous), wp.abs(q))
        q = wp.float64(.5)*(previous+q)
    f.volume[k] = q


@wp.kernel
def _advance(c: Cells, f: Faces, base: wp.array(dtype=wp.vec3d), stage_q: wp.array(dtype=wp.vec3d),
             ctrl: wp.array(dtype=wp.float64), interior: int, stage: int, gravity: wp.float64, dry: wp.float64,
             cells: wp.array(dtype=wp.int32), core: wp.array(dtype=wp.int32),
             width: wp.array(dtype=wp.vec2d), cfl: wp.float64, lanes: int):
    dt = ctrl[2]
    zero = wp.float64(0.)
    if dt <= zero:
        return
    # Only the guarded, single-stage water pass proposes the next step.
    tid = wp.tid()
    if lanes == 0 or tid < cells.shape[0]:
        i = _index(cells, tid)
        # Both endpoints apply the same frozen donor factor at gather.
        limit_flux = lanes != 0 and ctrl[10] != zero
        initial = base[i]
        if stage == 2:
            initial = stage_q[i]
        volume = initial[0]*c.area[i]
        momentum = wp.vec2d(initial[1], initial[2])
        added, removed = wp.float64(0.), wp.float64(0.)
        for p in range(f.conn.offsets[i], f.conn.offsets[i+1]):
            edge = f.conn.edges[p]
            k = wp.abs(edge)-1
            sign = wp.where(edge > 0, wp.float64(-1.), wp.float64(1.))
            flux = f.flux[k]
            if limit_flux:
                donor = wp.where(flux[0] >= zero, f.conn.left[k], f.conn.right[k])
                if donor >= 0:
                    flux *= c.theta[donor]
            volume_change = sign*(flux[0]*f.geometry[k][0]*dt)
            volume += volume_change
            if k >= interior:
                added += wp.max(zero, volume_change)
                removed += wp.max(zero, -volume_change)
            normal = wp.where(edge > 0, f.pressure[k][0], f.pressure[k][1])
            traction = wp.vec2d(flux[1] - wp.where(f.axis[k] == 0, normal, zero),
                                flux[2] - wp.where(f.axis[k] == 1, normal, zero))
            momentum += sign*dt*f.geometry[k][0]/c.area[i]*traction

        if volume < -wp.float64(1.e-12)*c.area[i] or not wp.isfinite(volume) or not wp.isfinite(momentum):
            wp.atomic_max(ctrl, 4, wp.float64(1.))
        depth = wp.max(zero, volume)/c.area[i]
        if depth <= dry:
            momentum = wp.vec2d(zero)
        q = wp.vec3d(depth, momentum[0], momentum[1])
        if stage == 1:
            stage_q[i] = q
            c.incoming[i] = added
            c.outgoing[i] = removed
            return
        if stage == 2:
            q = wp.float64(.5)*(base[i]+q)
            added = wp.float64(.5)*(added+c.incoming[i])
            removed = wp.float64(.5)*(removed+c.outgoing[i])
        out = _source(q, c.rain[i], c.infil[i], c.roughness[i], dt, gravity, dry)
        rain = dt*c.rain[i]*c.area[i]
        infil = c.transfer[i]+out[3]*c.area[i]
        end = out[0]*c.area[i]
        if not wp.isfinite(out) or not wp.isfinite(rain+infil) or not wp.isfinite(end):
            wp.atomic_max(ctrl, 4, wp.float64(1.))
        if ctrl[9] != zero:
            c.start[i] = c.q[i][0]*c.area[i]
            c.end[i] = end
            c.transfer[i] = infil
            c.precipitation[i] = rain
            c.incoming[i] = added+rain
            c.outgoing[i] = removed+infil
        c.q[i] = wp.vec3d(out[0], out[1], out[2])
        # Each cell has exactly one writer. In-place += would emit four atomics.
        if rain != zero or infil != zero or added != zero or removed != zero:
            c.totals[i] = c.totals[i] + wp.vec4d(rain, infil, added, removed)
        if core.shape[0] > 0 and out[0] > zero and core[i] == 0:
            wp.atomic_max(ctrl, 8, wp.float64(1.))
        if lanes != 0:
            # Preserve the full FP64 cell cap from each accepted wet cell.
            # The fused tile collective can produce zero on partial CUDA
            # blocks even though every physical cell proposes a finite dt.
            if out[0] > dry:
                limit = _cell_limit(c.q[i], width[i], gravity, cfl, dry)
                wp.atomic_min(ctrl, 6, limit)


@wp.kernel
def _next_compact(ctrl: wp.array(dtype=wp.float64), minimum: wp.float64, maximum: wp.float64):
    # On a CFL retry ctrl[6] already holds the smaller retry cap. A bank
    # crossing instead restarts with a fresh proposal on the wider list.
    _commit_step(ctrl, minimum)
    if ctrl[8] == wp.float64(0.):
        _open_step(ctrl, wp.min(maximum, ctrl[6]))


class _LocalMUSCL(LocalFV1Solver):
    """Shared conservative MUSCL stages on a local face list."""

    def __init__(self, grid, *, limiter="adaptive", **kwargs):
        if limiter not in ("mc", "minmod", "adaptive"):
            raise ValueError("Choose adaptive, mc or minmod")
        super().__init__(grid, **kwargs)
        self.limiter = limiter
        self._rule = {"minmod": 0, "mc": 1, "adaptive": 2}[limiter]
        self._geometry = _geometry(self.graph)
        self._base = wp.empty_like(self.cells.q)
        self._stage = self._base
        if self.method_name == "fv2":
            self._stage = wp.empty_like(self._base)
            self._counterflow = self.graph.empty(self.graph.m)

    def _enqueue(self, packed=None, commands=None, subcycle=None, *, explicit=False, empty=False, guarded=False):
        g, f, c, geom = self.graph, self.faces, self.cells, self._geometry
        ctrl, gravity, dry = self.ctrl, self.gravity, self.dry_depth
        pressure = None if explicit else getattr(self, "_pressure", None)
        if subcycle is not None:
            ctrl = subcycle.ctrl
        cells, faces, core = packed if packed is not None else (self._all_ids,) * 3
        nc, nf = cells.size or g.n, faces.size or f.axis.size

        def launch(kernel, n, *args, **options):
            command = wp.launch(kernel, dim=n, device=self.device, inputs=args,
                                record_cmd=commands is not None, **options)
            if commands is not None:
                commands.append(command)

        maximum = self.maximum_dt
        if subcycle is not None and self.maximum_substep is not None:
            maximum = min(maximum, self.maximum_substep)
        predicted = subcycle is not None and self.subcycle_predictor == "face"
        if predicted:
            from .local_subcycling import _cap_predicted, _open_predicted

            launch(_open_predicted, 1, ctrl, self.maximum_dt)
        elif not guarded:
            launch(_begin, 1, ctrl, maximum)
        if empty:
            # No water, momentum, rain, inflow or stage. Keep the CFL
            # clock and step budget without visiting the empty mesh.
            launch(_finish, 1, ctrl, self.minimum_dt)
            return
        size, lanes = reduction_size(nc, self.device)
        if pressure is not None:
            pressure.propose(self, ctrl, cells, nc)
        elif not guarded:
            launch(_propose, size, c, geom.width, ctrl, gravity, self.cfl, dry, lanes, cells, nc, block_dim=lanes)
        if predicted:
            launch(_cap_predicted, 1, ctrl, maximum)
        cached = guarded and self._active.regular
        launch(_start, nc, c, self._base, ctrl, gravity, dry, cells, geom.primitive, int(cached))
        size, lanes = reduction_size(nf, self.device)
        for stage in ((1, 2) if self.method_name == "fv2" else (0,)):
            state = self._stage if stage == 2 else self._base
            if cached:
                launch(_reconstruct_cached, nc, geom, c.bed, state, ctrl, gravity, dry, self._rule, cells)
            else:
                launch(_reconstruct, nc, g.conn, f.axis, geom, c.bed, state, ctrl, gravity, dry,
                       self._rule, int(self.method_name == "fv1_hancock"), cells)
            if pressure is None:
                launch(_riemann, size, c, f, geom, ctrl, gravity, dry, self.cfl, lanes,
                       faces, nf, core if guarded else self._all_ids, block_dim=lanes)
                launch(_check, 1, ctrl, 2 if guarded else int(stage != 1))
            else:
                pressure.project(self, ctrl, faces, nf)
            launch(_draining, nc, c, f, ctrl, state, cells)
            if guarded:
                size, lanes = reduction_size(nc, self.device)
                launch(_advance, size, c, f, self._base, self._base, ctrl, g.m, 0, gravity, dry,
                       cells, core, geom.width, self.cfl, lanes, block_dim=lanes)
                launch(_next_compact, 1, ctrl, self.minimum_dt, self.maximum_dt)
                return
            if subcycle is not None:
                subcycle.limit(self)
            launch(_accept, nf, c, f, ctrl, stage,
                   self._counterflow if self._counterflow is not None else f.volume, faces)
            if subcycle is not None:
                subcycle.accumulate(self)
            launch(_advance, nc, c, f, self._base, self._stage, ctrl, g.m, stage, gravity, dry,
                   cells, core, geom.width, self.cfl, 0)
        launch(_finish, 1, ctrl, self.minimum_dt)


class LocalFV2Solver(_LocalMUSCL):
    """Two-stage SSP-RK2 with MUSCL reconstruction at each stage."""
    method_name = "fv2"


class LocalHancockSolver(_LocalMUSCL):
    """Unsplit MUSCL–Hancock with a primitive half-time predictor.

    Experimental implicit_gravity=True packs the selected pressure_mask
    cells into a shared-face gravity solve. Choose the packed V-cycle or
    the diagonal PCG preconditioner with pressure_preconditioner. Steep
    fronts use explicit contact-HLL even inside this mask.

    auto_switch=True uses compact explicit water steps while a small
    fraction of the local mesh is active. It rechecks the footprint as
    fronts grow and the plain drains, sharing state with implicit steps.

    A boolean subcycle_mask selects the cells taking short steps in
    run_device_loop. The pressure mask defaults to these cells, or all
    cells in single-rate mode. A transfer receipt always uses one common
    step so it describes the actual flux in each direction.
    maximum_substep limits the fine clock without reducing the outer cap.
    The optional subcycle_predictor="face" uses the last accepted fast
    face signal to cap the next cell proposal within an interval. It
    leaves all reconstructed face checks active.
    """
    method_name = "fv1_hancock"

    def __new__(cls, grid, **kwargs):
        if cls is LocalHancockSolver and kwargs.get("device") in ("vulkan", "vulkan:0"):
            from .rust_local import VulkanLocalHancock

            return object.__new__(VulkanLocalHancock)
        return object.__new__(cls)

    def _checked_substep(self, value, subcycling):
        if value is None:
            return None
        if not subcycling:
            raise ValueError("maximum_substep requires a subcycle_mask")
        if (isinstance(value, (bool, np.bool_)) or not np.isfinite(value)
                or value <= 0. or value < self.minimum_dt):
            raise ValueError("maximum_substep must be positive, finite and at least minimum_dt")
        return float(value)

    def __init__(self, grid, *, implicit_gravity=False, pressure_mask=None, subcycle_mask=None,
                 pressure_preconditioner=None, auto_switch=False, subcycle_predictor="cell",
                 maximum_substep=None, **kwargs):
        if subcycle_predictor not in ("cell", "face"):
            raise ValueError("Expected cell or face subcycle predictor")
        if subcycle_predictor == "face" and subcycle_mask is None:
            raise ValueError("The face predictor requires subcycle_mask")
        self.subcycle_predictor = subcycle_predictor
        if not isinstance(implicit_gravity, bool):
            raise ValueError("implicit_gravity must be a boolean")  # noqa: TRY004 - same contract as raster Hancock
        if pressure_mask is not None and not implicit_gravity:
            raise ValueError("pressure_mask requires implicit_gravity=True")
        if not isinstance(auto_switch, bool) or (auto_switch and not implicit_gravity):
            raise ValueError("auto_switch must be boolean and requires implicit_gravity=True when enabled")
        if pressure_preconditioner is not None and (
                not implicit_gravity or pressure_preconditioner not in ("packed", "diagonal")):
            raise ValueError("pressure_preconditioner requires implicit_gravity=True and packed or diagonal")
        super().__init__(grid, **kwargs)
        self.maximum_substep = self._checked_substep(maximum_substep, subcycle_mask is not None)
        self.implicit_gravity = implicit_gravity
        self.auto_switch = auto_switch
        self._subcycle = None
        if subcycle_mask is not None:
            from .local_subcycling import Subcycle

            self._subcycle = Subcycle(self, np.asarray(subcycle_mask))
            if implicit_gravity and pressure_mask is None:
                pressure_mask = subcycle_mask
        if implicit_gravity:
            from .local_pressure import LocalPressure

            mask = np.ones(self.grid.n, bool) if pressure_mask is None else np.asarray(pressure_mask)
            if mask.dtype != bool or mask.shape != (self.grid.n,) or not mask.any():
                raise ValueError("pressure_mask must be a nonempty boolean selection of grid cells")
            if subcycle_mask is not None and np.any(mask & ~np.asarray(subcycle_mask)):
                raise ValueError("pressure_mask must be inside subcycle_mask")
            self._pressure = LocalPressure(self, mask, pressure_preconditioner or "packed")

    def _run(self, *args, **kwargs):
        if self.implicit_gravity:
            self._pressure.stats.zero_()
            self._pressure.solves.zero_()
            if self.device.is_cuda and self._graph is None:
                self._pressure.preload()
                wp.load_module(module=type(self._pressure).__module__, device=self.device)
        result = super()._run(*args, **kwargs)
        if self.implicit_gravity:
            result.update(self._pressure.report())
        return result

    def run_device_loop(self, *, duration, max_steps=1000000, sparse=False):
        """Advance a water interval. max_steps counts synchronised steps.

        The returned substeps count tracks accepted short steps within
        these intervals. With auto_switch enabled the schedules list
        identifies each change by elapsed time and synchronised step.
        """
        if sparse and (self.implicit_gravity or self._subcycle is not None):
            raise ValueError("sparse=True requires single-rate explicit Hancock")
        sub = self._subcycle
        if sub is not None:
            sub.steps.zero_()
        if sparse or self.auto_switch:
            from .local_active import ActiveLeaves, ActiveSchedule

            if not hasattr(self, "_active"):
                self._active = ActiveLeaves(self)
            schedule = ActiveSchedule(self)
            stats = self._run(duration, max_steps, scheduler=schedule) | schedule.report()
        elif sub is not None:
            def schedule(*_):
                return sub.schedule(self), None

            stats = self._run(duration, max_steps, scheduler=schedule)
        else:
            return super().run_device_loop(duration=duration, max_steps=max_steps)
        if sub is not None:
            accepted, rejected, _ = sub.steps.numpy()
            stats.update(substeps=int(accepted), rejected_substeps=int(rejected),
                         subcycle_cells=sub.cells.size, subcycle_predictor=self.subcycle_predictor,
                         maximum_substep=self.maximum_substep)
        return stats


class LocalMUSCLEulerSolver(_LocalMUSCL):
    """MUSCL spatial reconstruction and a single forward Euler time step."""
    method_name = "fv1_muscl_euler"


def create_local_solver(grid, *, solver_method=DEFAULT_SOLVER_METHOD, **kwargs):
    """Create a local SWE solver on a DIS, block or quadtree plan. Defaults to Hancock."""
    methods = {"fv1": LocalFV1Solver, "fv1_hancock": LocalHancockSolver,
               "fv2": LocalFV2Solver, "fv1_muscl_euler": LocalMUSCLEulerSolver}
    cls = methods.get(canonical_solver_method(method=solver_method))
    if cls is None:
        raise ValueError("Local meshes support hancock, fv2, fv1_muscl_euler and fv1")
    if str(kwargs.get("device")).startswith("vulkan") and cls is not LocalHancockSolver:
        raise NotImplementedError("Direct Vulkan requires local Hancock hydraulics")
    if kwargs.get("device") == "rust:cpu":
        if cls is not LocalHancockSolver:
            raise NotImplementedError("Rust CPU requires local Hancock hydraulics")
        from .rust_local import RustLocalHancock
        cls = RustLocalHancock
    return cls(grid, **kwargs)
