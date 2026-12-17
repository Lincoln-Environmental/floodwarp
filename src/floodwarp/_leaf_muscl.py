"""Bounded midpoint MUSCL correction of accepted-volume tracer fluxes.

The implicit mixture is both a first-order predictor and the low-order
solution for flux correction. A single limited mass per internal face
enters its two cells with opposite signs. No water step is repeated.
"""
import numpy as np
import warp as wp

from .leaf_transport import Connections

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class Geometry:
    columns: int
    horizontal: int
    contact: int
    axis: wp.array(dtype=wp.int32)
    metric: wp.array(dtype=wp.vec2d)
    tangent: wp.array(dtype=wp.vec2d)
    skew: wp.array(dtype=wp.vec4d)
    vertical: wp.array(dtype=wp.vec2d)


def _geometry(graph):
    """One horizontal stencil for all tracers and all terrain-following layers."""
    grid = graph.grid
    if hasattr(grid, "_leaves"):
        ticks = np.asarray(grid._leaves)
        xy = (ticks[:, :2]+.5*ticks[:, 2:])*grid._unit
    else:
        xy = grid.centres
    l, r, d = grid.left, grid.right, grid.axis
    widths = grid.widths
    mid = xy[np.where(widths[l, d] < widths[r, d], l, r), 1-d]
    distance = .5*(widths[l, d]+widths[r, d])
    metric, tangent = np.empty((len(l), 2)), np.empty((len(l), 2))
    skew = np.zeros((grid.n, 4))
    for k, i in enumerate((l, r)):
        # Normal difference in units of the donor width, averaged by
        # subface coverage. Both traces meet at the same physical midpoint.
        metric[:, k] = grid.span/widths[i, 1-d]*widths[i, d]/distance
        tangent[:, k] = (mid-xy[i, 1-d])/widths[i, 1-d]
        offset = (xy[r, 1-d]-xy[l, 1-d])/widths[i, 1-d]
        np.add.at(skew, (i, 2*d+1-k), metric[:, k]*offset)

    def upload(a, dtype):
        return wp.array(a, dtype=dtype, device=graph.device)

    geom = Geometry()
    geom.columns = grid.n
    geom.horizontal = len(l)*(graph.n//grid.n)
    geom.contact = getattr(graph, "contact_start", graph.m)
    geom.axis = upload(d, wp.int32)
    geom.metric = upload(metric, wp.vec2d)
    geom.tangent = upload(tangent, wp.vec2d)
    geom.skew = upload(skew, wp.vec4d)
    dz = graph.thickness[:, 0]
    vertical = np.zeros((len(dz), 2))
    vertical[:-1, 1] = 2.*dz[:-1]/(dz[1:]+dz[:-1])
    vertical[1:, 0] = 2.*dz[1:]/(dz[1:]+dz[:-1])
    geom.vertical = upload(vertical, wp.vec2d)
    return geom


@wp.func
def _mc(a: wp.float64, b: wp.float64):
    zero = wp.float64(0.)
    if (a > zero and b > zero) or (a < zero and b < zero):
        magnitude = wp.min(wp.float64(.5)*wp.abs(a+b),
                           wp.float64(2.)*wp.min(wp.abs(a), wp.abs(b)))
        return wp.where(a > zero, magnitude, -magnitude)
    return zero


@wp.kernel
def _reconstruct(g: Connections, geom: Geometry, volume: wp.array(dtype=wp.vec4d),
                 old: wp.array(dtype=wp.float64), low: wp.array(dtype=wp.float64),
                 source: wp.array(dtype=wp.float64), trace: wp.array(dtype=wp.vec4d),
                 bounds: wp.array(dtype=wp.vec2d)):
    i = wp.tid()
    v = volume[i]  # initial and final capacities, external inflow and advective removal
    zero, half = wp.float64(0.), wp.float64(.5)
    if v[0] <= zero or v[1] <= zero:
        trace[i] = wp.vec4d(zero)
        bounds[i] = wp.vec2d(zero)
        return
    lo, hi = wp.min(old[i], low[i]), wp.max(old[i], low[i])
    if v[2] > zero:
        lo, hi = wp.min(lo, source[i]), wp.max(hi, source[i])
    xm, xp = wp.float64(0.), wp.float64(0.)
    ym, yp = wp.float64(0.), wp.float64(0.)
    zm, zp = wp.float64(0.), wp.float64(0.)
    valid = int(3)
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        j = wp.where(k > 0, g.right[e], g.left[e])
        wet = volume[j][0] > zero and volume[j][1] > zero
        delta = wp.float64(0.)
        if wet:
            lo, hi = wp.min(lo, old[j]), wp.max(hi, old[j])
            delta = half*((old[j]-old[i])+(low[j]-low[i]))
        if e < geom.horizontal:
            face = e % geom.axis.shape[0]
            axis = geom.axis[face]
            if not wet:
                valid = valid & ~(1 << axis)
            weight = geom.metric[face]
            if axis == 0:
                if k > 0:
                    xp += weight[0]*delta
                else:
                    xm -= weight[1]*delta
            else:
                if k > 0:
                    yp += weight[0]*delta
                else:
                    ym -= weight[1]*delta
        elif e < geom.contact:
            if k > 0:
                zp += delta
            else:
                zm -= delta
        # A surface/soil contact transfers mass but is not a soil layer.

    # The two centred differences include tangential offsets. Invert
    # the 2x2 system first, then limit each pair of one-sided slopes.
    skew = geom.skew[i % geom.columns]
    dx, dy = half*(xm+xp), half*(ym+yp)
    kx, ky = half*(skew[0]+skew[1]), half*(skew[2]+skew[3])
    det = wp.float64(1.)-kx*ky
    gx, gy = (dx-kx*dy)/det, (dy-ky*dx)/det
    sx = _mc(xm-skew[0]*gy, xp-skew[1]*gy)
    sy = _mc(ym-skew[2]*gx, yp-skew[3]*gx)
    z = geom.vertical[i//geom.columns]
    sz = _mc(zm*z[0], zp*z[1])
    # The last component is the midpoint minus the implicit donor.
    trace[i] = wp.vec4d(wp.where((valid & 1) != 0, sx, zero),
                        wp.where((valid & 2) != 0, sy, zero), sz, half*(old[i]-low[i]))
    bounds[i] = wp.vec2d(lo-low[i], hi-low[i])


@wp.kernel
def _antidiffusion(g: Connections, geom: Geometry, q: wp.array(dtype=wp.float64),
                   counter: wp.array(dtype=wp.float64), trace: wp.array(dtype=wp.vec4d),
                   bounds: wp.array(dtype=wp.vec2d), correction: wp.array(dtype=wp.float64)):
    e = wp.tid()
    zero = wp.float64(0.)
    back = wp.float64(0.)
    if counter.shape[0] > 0:
        back = counter[e]
    if q[e] == zero and back == zero:
        correction[e] = zero
        return
    i, j = g.left[e], g.right[e]
    a, b = trace[i], trace[j]
    left, right = a[3], b[3]
    half = wp.float64(.5)
    if e < geom.horizontal:
        face = e % geom.axis.shape[0]
        d = geom.axis[face]
        t = geom.tangent[face]
        if d == 0:
            left += half*a[0]+t[0]*a[1]
            right += -half*b[0]+t[1]*b[1]
        else:
            left += half*a[1]+t[0]*a[0]
            right += -half*b[1]+t[1]*b[0]
    elif e < geom.contact:
        left += half*a[2]
        right -= half*b[2]
    # Limit the face traces before forming the two oriented mass fluxes.
    # A transverse correction at a hanging face can exceed a 1-D bound.
    left = wp.clamp(left, bounds[i][0], bounds[i][1])
    right = wp.clamp(right, bounds[j][0], bounds[j][1])
    correction[e] = q[e]*wp.where(q[e] >= zero, left, right)+back*(left-right)


@wp.func
def _fraction(room: wp.float64, request: wp.float64):
    # Leave roundoff headroom when a cell gives up all of its mass.
    if request > wp.float64(0.):
        return wp.min(wp.float64(1.), wp.float64(.999999999999996)*room/request)
    return wp.float64(1.)


@wp.kernel
def _allowances(g: Connections, volume: wp.array(dtype=wp.vec4d),
                q: wp.array(dtype=wp.float64), counter: wp.array(dtype=wp.float64),
                trace: wp.array(dtype=wp.vec4d), bounds: wp.array(dtype=wp.vec2d),
                correction: wp.array(dtype=wp.float64), ratios: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    zero = wp.float64(0.)
    limit = bounds[i]
    v = volume[i]
    if v[0] <= zero or v[1] <= zero:
        ratios[i] = wp.vec3d(zero)
        return
    incoming, outgoing = v[2], v[3]
    external = v[3]*trace[i][3]
    gain, loss = wp.max(-external, zero), wp.max(external, zero)
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        out = wp.where(k > 0, q[e], -q[e])
        incoming += wp.max(-out, zero)
        outgoing += wp.max(out, zero)
        if counter.shape[0] > 0:
            incoming += counter[e]
            outgoing += counter[e]
        amount = correction[e]
        out = wp.where(k > 0, amount, -amount)
        gain += wp.max(-out, zero)
        loss += wp.max(out, zero)
    # Keep the implicit mixture at high turnover. Ramp down locally
    # between Courant numbers 1/2 and 1, counting both directions.
    courant = wp.max(outgoing/v[0], incoming/v[1])
    blend = wp.clamp(wp.float64(2.)*(wp.float64(1.)-courant), zero, wp.float64(1.))
    # Zalesak flux correction in mass units, including external withdrawals.
    rise = wp.min(blend, _fraction(v[1]*limit[1], gain))
    fall = wp.min(blend, _fraction(-v[1]*limit[0], loss))
    ratios[i] = wp.vec3d(rise, fall, external*wp.where(external > zero, fall, rise))


@wp.kernel
def _correct(g: Connections, volume: wp.array(dtype=wp.vec4d), correction: wp.array(dtype=wp.float64),
             ratios: wp.array(dtype=wp.vec3d), candidate: wp.array(dtype=wp.float64),
             sink: wp.array(dtype=wp.float64)):
    i = wp.tid()
    r = ratios[i]
    sink[i] = sink[i]*candidate[i]+r[2]
    capacity = volume[i][1]
    if capacity <= wp.float64(0.):
        return
    change = -r[2]
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        j = wp.where(k > 0, g.right[e], g.left[e])
        out = wp.where(k > 0, correction[e], -correction[e])
        other = ratios[j]
        fraction = wp.where(out > wp.float64(0.), wp.min(r[1], other[0]), wp.min(r[0], other[1]))
        change -= fraction*out
    candidate[i] += change/capacity


class MidpointMUSCL:
    """Reusable device buffers. Capture only stable pointers, never a receipt."""

    def __init__(self, graph):
        if not hasattr(graph, "_tracer_geometry"):
            if graph.device.is_cuda:
                wp.load_module(module=__name__, device=graph.device)
            graph._tracer_geometry = _geometry(graph)
        self.volume = wp.empty(graph.n, dtype=wp.vec4d, device=graph.device)
        self.trace = wp.empty_like(self.volume)
        self.bounds = wp.empty(graph.n, dtype=wp.vec2d, device=graph.device)
        self.ratios = wp.empty(graph.n, dtype=wp.vec3d, device=graph.device)
        self.correction = graph.empty(graph.m)
        self._graphs = {}

    def _launch(self, tracer, counter):
        g = tracer.graph
        geom = g._tracer_geometry
        wp.launch(_reconstruct, dim=g.n, device=g.device, inputs=[
            g.conn, geom, self.volume, tracer.values, tracer._candidate,
            tracer.source, self.trace, self.bounds])
        if g.m:
            wp.launch(_antidiffusion, dim=g.m, device=g.device, inputs=[
                g.conn, geom, tracer._adv, counter, self.trace, self.bounds, self.correction])
        wp.launch(_allowances, dim=g.n, device=g.device, inputs=[
            g.conn, self.volume, tracer._adv, counter, self.trace, self.bounds, self.correction, self.ratios])
        wp.launch(_correct, dim=g.n, device=g.device, inputs=[
            g.conn, self.volume, self.correction, self.ratios, tracer._candidate, tracer._sink])

    def apply(self, tracer, counter):
        device = tracer.graph.device
        if not device.is_cuda:
            self._launch(tracer, counter)
            return
        key = tracer._candidate.ptr, tracer._sink.ptr, counter.ptr
        if key not in self._graphs:
            with wp.ScopedCapture(device=device) as capture:
                self._launch(tracer, counter)
            self._graphs[key] = capture.graph
        wp.capture_launch(self._graphs[key])
