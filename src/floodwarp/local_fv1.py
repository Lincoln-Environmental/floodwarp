"""First-order shallow water on fixed, balanced local grids."""
import math
from dataclasses import replace

import numpy as np
import warp as wp

from . import _swe_readback as readback
from . import full_swe_kernels as swe
from .leaf_transport import (
    DEFAULT_LOCAL_ADVECTION,
    Connections,
    LeafGraph,
    LeafHeat,
    LeafTransport,
    LeafWaterReceipt,
    connections,
    field,
    reduction_size,
)
from .local_refinement import as_local_grid

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class Faces:
    conn: Connections
    axis: wp.array(dtype=wp.int32)
    geometry: wp.array(dtype=wp.vec2d)
    kind: wp.array(dtype=wp.int32)
    # Exterior only. Stage (3), unit inflow (4) or Manning factor (5).
    boundary_value: wp.array(dtype=wp.float64)
    flux: wp.array(dtype=wp.vec3d)
    pressure: wp.array(dtype=wp.vec2d)
    volume: wp.array(dtype=wp.float64)


@wp.struct
class Cells:
    q: wp.array(dtype=wp.vec3d)
    bed: wp.array(dtype=wp.float64)
    area: wp.array(dtype=wp.float64)
    roughness: wp.array(dtype=wp.float64)
    rain: wp.array(dtype=wp.float64)
    infil: wp.array(dtype=wp.float64)
    theta: wp.array(dtype=wp.float64)
    start: wp.array(dtype=wp.float64)
    end: wp.array(dtype=wp.float64)
    incoming: wp.array(dtype=wp.float64)
    outgoing: wp.array(dtype=wp.float64)
    totals: wp.array(dtype=wp.vec4d)
    precipitation: wp.array(dtype=wp.float64)
    transfer: wp.array(dtype=wp.float64)
    returned: wp.array(dtype=wp.float64)


@wp.func
def _open_step(ctrl: wp.array(dtype=wp.float64), cap: wp.float64):
    # elapsed, duration, dt, steps, error, rounding, stage CFL limit, retries,
    # repack, request for a transfer receipt, at least one limited donor
    remaining = (ctrl[1]-ctrl[0])+ctrl[5]
    active = ctrl[4] == wp.float64(0.) and ctrl[0] < ctrl[1] and ctrl[8] == wp.float64(0.)
    ctrl[2] = wp.where(active, wp.min(cap, remaining), wp.float64(0.))
    if ctrl[7] > wp.float64(0.):
        ctrl[2] = wp.min(ctrl[2], ctrl[6])
    ctrl[6] = wp.float64(1.e300)
    ctrl[10] = wp.float64(0.)


@wp.kernel
def _begin(ctrl: wp.array(dtype=wp.float64), cap: wp.float64):
    _open_step(ctrl, cap)


@wp.func
def _rotate(q: wp.vec3d, axis: int):
    if axis == 1:
        return wp.vec3d(q[0], q[2], q[1])
    return q


@wp.func
def _boundary_value(f: Faces, k: int):
    return f.boundary_value[k - (f.kind.shape[0] - f.boundary_value.shape[0])]


@wp.func
def _inflow_flux(f: Faces, k: int, h: wp.float64, normal: wp.float64,
                 gravity: wp.float64, cfl: wp.float64):
    # Inward unit discharge is prescribed. Match the outgoing shallow
    # water characteristic u - 2c, where u is positive into the domain.
    # On dry or supercritical entry use critical depth as the closure.
    direction = wp.where(f.conn.left[k] < 0, wp.float64(1.), wp.float64(-1.))
    q = _boundary_value(f, k)
    wave = wp.sqrt(gravity*h)
    two = wp.float64(2.)
    invariant = direction*normal - two*wave
    critical = wp.pow(gravity*q, wp.float64(1.)/wp.float64(3.))
    c = critical
    if invariant < -critical:
        # The subcritical root of 2c - gq/c² + invariant = 0 lies above
        # both lower bounds. Newton iterates increase towards that root.
        c = wp.max(critical, -invariant/two)
        for _ in range(6):
            speed = gravity*q/(c*c)
            c -= (two*c - speed + invariant)/(two + two*speed/c)
    depth = c*c/gravity
    velocity = q/depth
    flux = wp.vec3d(direction*q, q*velocity + wp.float64(.5)*gravity*depth*depth, wp.float64(0.))
    f.flux[k] = _rotate(flux, f.axis[k])
    fastest = wp.max(wave + wp.abs(normal), c + velocity)
    return wp.float64(.5)*cfl*f.geometry[k][1]/fastest


@wp.func
def _normal_depth_flux(f: Faces, k: int, h: wp.float64, normal: wp.float64, tangent: wp.float64,
                       gravity: wp.float64, cfl: wp.float64):
    # Outward velocity positive. Match the outgoing invariant u + 2c to
    # Manning's wide-channel rating u = sqrt(S)/n * (c²/g)^(2/3).
    zero, two = wp.float64(0.), wp.float64(2.)
    if h <= zero:
        f.flux[k] = wp.vec3d(zero)
        return wp.float64(1.e300)
    direction = wp.where(f.conn.left[k] < 0, wp.float64(-1.), wp.float64(1.))
    velocity = direction*normal
    wave = wp.sqrt(gravity*h)
    fastest = wave + wp.abs(velocity)
    depth = h
    if velocity < wave:
        invariant = velocity + two*wave
        if invariant <= zero:
            velocity = zero
        else:
            # The subcritical root lies between critical and still water.
            # Clip a steeper rating to critical control. Supercritical
            # outflow above already uses the two outgoing characteristics.
            factor = _boundary_value(f, k)
            critical = invariant/wp.float64(3.)
            c = invariant/two
            for _ in range(5):
                speed = factor*wp.pow(c*c/gravity, wp.float64(2./3.))
                derivative = two + wp.float64(4./3.)*speed/c
                c = wp.max(critical, c - (speed + two*c - invariant)/derivative)
            depth = c*c/gravity
            velocity = wp.max(zero, invariant - two*c)
            fastest = wp.max(fastest, c + velocity)
    q = direction*depth*velocity
    flux = wp.vec3d(q, depth*velocity*velocity + wp.float64(.5)*gravity*depth*depth, q*tangent)
    f.flux[k] = _rotate(flux, f.axis[k])
    return wp.float64(.5)*cfl*f.geometry[k][1]/fastest


@wp.func
def _face(c: Cells, f: Faces, k: int, gravity: wp.float64, dry: wp.float64, cfl: wp.float64):
    limit = wp.float64(1.e300)
    zero = wp.float64(0.)
    a, b, axis = f.conn.left[k], f.conn.right[k], f.axis[k]
    left, right = wp.max(0, a), wp.max(0, b)
    l, r = _rotate(c.q[left], axis), _rotate(c.q[right], axis)
    zl = c.bed[left]
    zr = c.bed[right]
    if a < 0 or b < 0:
        inside = wp.where(a < 0, r, l)
        z = wp.where(a < 0, zr, zl)
        ghost = inside
        if f.kind[k] == 1:
            ghost = wp.vec3d(inside[0], -inside[1], inside[2])
        elif f.kind[k] >= 4:
            f.pressure[k] = wp.vec2d(wp.float64(.5)*gravity*inside[0]*inside[0])
            normal = wp.float64(0.)
            tangent = wp.float64(0.)
            if inside[0] > dry:
                normal = inside[1]/inside[0]
                tangent = inside[2]/inside[0]
            if f.kind[k] == 5:
                return _normal_depth_flux(f, k, inside[0], normal, tangent, gravity, cfl)
            return _inflow_flux(f, k, inside[0], normal, gravity, cfl)
        elif f.kind[k] == 3:
            ghost = swe.stage_ghost(inside, wp.max(zero, _boundary_value(f, k)-z), dry, 1)
        l = wp.where(a < 0, ghost, inside)
        r = wp.where(a < 0, inside, ghost)
        zl, zr = z, z
    top = wp.max(zl, zr)
    # Subtract the datum first so thin films survive large map elevations.
    l = swe.reconstruct(l, zl-top, zero, dry)
    r = swe.reconstruct(r, zr-top, zero, dry)
    pressure = wp.float64(.5)*gravity*wp.vec2d(l[0]*l[0], r[0]*r[0])
    flux = wp.vec3d(zero)
    if l[0] > zero or r[0] > zero:
        speeds = swe.hll_speeds(l, r, gravity, dry, 1)
        fastest = wp.max(wp.abs(speeds[0]), wp.abs(speeds[1]))
        if fastest > zero:
            limit = wp.float64(.5)*cfl*f.geometry[k][1]/fastest
        flux = swe.hll(l, r, gravity, dry, 1)
        if f.kind[k] == 1:
            flux = wp.vec3d(zero, flux[1], zero)
        if f.kind[k] == 2 and ((a < 0 and flux[0] > zero) or (b < 0 and flux[0] < zero)):
            flux = wp.vec3d(zero, wp.where(a < 0, pressure[1], pressure[0]), zero)
    f.flux[k] = _rotate(flux, axis)
    f.pressure[k] = pressure
    return limit


@wp.kernel
def _riemann(c: Cells, f: Faces, ctrl: wp.array(dtype=wp.float64),
             gravity: wp.float64, dry: wp.float64, cfl: wp.float64, lanes: int):
    if ctrl[0] >= ctrl[1] or ctrl[4] != wp.float64(0.):
        return
    k = wp.tid()
    limit = wp.float64(1.e300)
    if k < f.axis.shape[0]:
        limit = _face(c, f, k, gravity, dry, cfl)
    if lanes > 1:
        limit = wp.tile_min(wp.tile(limit))[0]
    if k % lanes == 0:
        wp.atomic_min(ctrl, 2, limit)


@wp.func
def _index(ids: wp.array(dtype=wp.int32), k: int):
    if ids.shape[0] != 0:
        return ids[k]
    return k


@wp.kernel
def _draining(c: Cells, f: Faces, ctrl: wp.array(dtype=wp.float64),
              donor: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=wp.int32)):
    if ctrl[2] <= wp.float64(0.):
        return
    i = _index(cells, wp.tid())
    total = wp.float64(0.)
    for p in range(f.conn.offsets[i], f.conn.offsets[i+1]):
        e = f.conn.edges[p]
        k = wp.abs(e)-1
        q = f.flux[k][0] * f.geometry[k][0]
        total += wp.max(wp.float64(0.), wp.where(e > 0, q, -q))
    theta = wp.float64(1.)
    if total > wp.float64(0.):
        theta = wp.min(wp.float64(1.), donor[i][0]*c.area[i]/(ctrl[2]*total))
    c.theta[i] = theta
    if theta < wp.float64(1.):
        wp.atomic_max(ctrl, 10, wp.float64(1.))


@wp.kernel
def _accept(f: Faces, c: Cells, ctrl: wp.array(dtype=wp.float64)):
    if ctrl[2] <= wp.float64(0.):
        return
    k = wp.tid()
    q = f.flux[k]
    donor = wp.where(q[0] >= wp.float64(0.), f.conn.left[k], f.conn.right[k])
    if donor >= 0:
        q *= c.theta[donor]
    f.flux[k] = q
    f.volume[k] = q[0]*f.geometry[k][0]*ctrl[2]


@wp.kernel
def _update(c: Cells, f: Faces, ctrl: wp.array(dtype=wp.float64), interior: int,
            gravity: wp.float64, dry: wp.float64):
    i = wp.tid()
    dt = ctrl[2]
    zero = wp.float64(0.)
    if dt <= zero:
        return
    volume = c.q[i][0]*c.area[i]
    c.start[i] = volume
    incoming, outgoing = wp.float64(0.), wp.float64(0.)
    momentum = wp.vec2d(c.q[i][1], c.q[i][2])
    for p in range(f.conn.offsets[i], f.conn.offsets[i+1]):
        e = f.conn.edges[p]
        k = wp.abs(e)-1
        sign = wp.where(e > 0, wp.float64(-1.), wp.float64(1.))
        change = sign*f.volume[k]
        volume += change
        if k >= interior:
            incoming += wp.max(zero, change)
            outgoing += wp.max(zero, -change)
        traction = wp.vec2d(f.flux[k][1], f.flux[k][2])
        # Subtract each side's pressure separately to preserve a lake at rest.
        h = wp.where(e > 0, f.pressure[k][0], f.pressure[k][1])
        if f.axis[k] == 0:
            traction[0] -= h
        else:
            traction[1] -= h
        momentum += sign*dt*f.geometry[k][0]/c.area[i]*traction
    if volume < -wp.float64(1.e-12)*c.area[i] or not wp.isfinite(volume):
        wp.atomic_max(ctrl, 4, wp.float64(1.))
    volume = wp.max(volume, zero)
    rain = c.rain[i]*dt*c.area[i]
    volume += rain
    infiltration = wp.min(volume, c.infil[i]*dt*c.area[i])
    if volume > zero:
        momentum *= (volume-infiltration)/volume
    volume -= infiltration
    depth = volume/c.area[i]
    if depth <= dry:
        momentum = wp.vec2d(zero)
    else:
        drag = gravity*c.roughness[i]*c.roughness[i]*wp.length(momentum)
        momentum /= wp.float64(1.) + dt*drag/wp.pow(depth, wp.float64(7./3.))
    if (not wp.isfinite(momentum[0]) or not wp.isfinite(momentum[1])
            or not wp.isfinite(depth) or not wp.isfinite(volume)
            or not wp.isfinite(rain) or not wp.isfinite(infiltration)):
        wp.atomic_max(ctrl, 4, wp.float64(1.))
    c.q[i] = wp.vec3d(depth, momentum[0], momentum[1])
    c.end[i] = volume
    c.precipitation[i] = rain
    c.transfer[i] = infiltration
    c.incoming[i] = rain+incoming
    c.outgoing[i] = infiltration+outgoing
    c.totals[i] = c.totals[i] + wp.vec4d(rain, infiltration, incoming, outgoing)


@wp.kernel
def _exchange(c: Cells, down: wp.array(dtype=wp.float64), gross: wp.array(dtype=wp.vec2d),
              dry: wp.float64,
              ctrl: wp.array(dtype=wp.float64)):
    # Complete the source stage with the finite-supply Richards top flux.
    # Outgoing water carries local momentum. Return flow enters at rest.
    i = wp.tid()
    removal = wp.max(wp.float64(0.), down[i])
    addition = wp.max(wp.float64(0.), -down[i])
    if gross.shape[0] > 0:
        # Different parts of one cell may drain and receive water at once.
        # Only the drained fraction removes horizontal momentum.
        removal = gross[i][0]
        addition = gross[i][1]
    available = c.end[i]
    net = down[i]
    depth = (available-net)/c.area[i]
    if not wp.isfinite(depth) or depth < wp.float64(0.) or removal > available:
        wp.atomic_max(ctrl, 4, wp.float64(1.))
        return
    factor = wp.float64(0.)
    if depth > dry and available > wp.float64(0.):
        factor = (available-removal)/available
    c.q[i] = wp.vec3d(depth, factor*c.q[i][1], factor*c.q[i][2])
    c.end[i] = available-net
    c.transfer[i] = net
    c.incoming[i] = c.incoming[i] + addition
    c.outgoing[i] = c.outgoing[i] + removal
    c.returned[i] = c.returned[i] + addition
    c.totals[i] = c.totals[i] + wp.vec4d(wp.float64(0.), removal, wp.float64(0.), wp.float64(0.))


@wp.func
def _commit_step(ctrl: wp.array(dtype=wp.float64), minimum: wp.float64):
    if ctrl[4] != wp.float64(0.):
        return
    if ctrl[0] < ctrl[1]:
        if ctrl[2] <= wp.float64(0.):
            if ctrl[7] == wp.float64(0.) and ctrl[8] == wp.float64(0.):
                ctrl[4] = wp.float64(1.)
            return
        # Compensated summation prevents an extra step after long runs
        # of identical time increments that are inexact in binary.
        delta = ctrl[2]-ctrl[5]
        elapsed = ctrl[0]+delta
        ctrl[5] = (elapsed-ctrl[0])-delta
        if elapsed <= ctrl[0]:
            ctrl[4] = wp.float64(1.)
            return
        # A rounded sum such as ten 0.1 s steps must finish the interval.
        if ctrl[1]-elapsed <= wp.float64(8.881784197001252e-16)*ctrl[1]:
            elapsed = ctrl[1]
        if ctrl[2] < minimum and elapsed < ctrl[1]:
            ctrl[4] = wp.float64(2.)
            return
        ctrl[0] = elapsed
        ctrl[3] += wp.float64(1.)


@wp.kernel
def _finish(ctrl: wp.array(dtype=wp.float64), minimum: wp.float64):
    _commit_step(ctrl, minimum)


class LocalFV1Solver:
    """Fixed local mesh with reflective, free outflow, stage or inflow boundaries.

    Arrays follow LocalGrid leaf IDs. Boundary values follow boundary_cells(side).
    A stage is in metres. Use "free" for one-way outflow. Unspecified sides are walls.
    Set inward discharges after construction with set_boundary_inflow.
    """

    method_name = "fv1"

    def __init__(self, grid, *, bed_elevation=0., manning_n=.03, boundaries=None,
                 gravity=9.81, dry_depth=1.e-8, cfl=.8, maximum_dt=60., minimum_dt=0., device="cpu"):
        if not all(map(math.isfinite, (gravity, dry_depth, cfl, maximum_dt, minimum_dt))) or not (
                0 < cfl <= 1 and gravity > 0 and dry_depth >= 0 and maximum_dt > 0 and 0 <= minimum_dt <= maximum_dt):
            raise ValueError("Invalid local SWE time control or gravity")
        self.minimum_dt = minimum_dt
        grid = as_local_grid(grid)
        self.grid, self.device = grid, wp.get_device(device)
        self.gravity, self.dry_depth, self.cfl, self.maximum_dt = gravity, dry_depth, cfl, maximum_dt
        self.time, self.steps, self.initial_volume = 0., 0, 0.
        g = self.graph = LeafGraph(grid, [1.], device)
        c, f = Cells(), Faces()
        c.area = g.volumes
        c.q = wp.zeros(g.n, dtype=wp.vec3d, device=device)
        c.bed = g.upload(field(bed_elevation, g.n, "bed"))
        c.roughness = g.upload(field(manning_n, g.n, "Manning n", nonnegative=True))
        c.totals = wp.zeros(g.n, dtype=wp.vec4d, device=device)
        c.rain, c.infil = wp.zeros_like(c.area), wp.zeros_like(c.area)
        self._rain_everywhere = False
        self.has_prescribed_infiltration = False
        c.precipitation, c.transfer, c.returned = g.empty(), g.empty(), wp.zeros_like(c.area)
        c.theta, c.start, c.end, c.incoming, c.outgoing = (g.empty() for _ in range(5))
        self.ctrl = wp.zeros(11, dtype=wp.float64, device=device)
        self._all_ids = wp.empty(0, dtype=wp.int32, device=device)
        sides = dict(boundaries or {})
        self._open_sides = {side for side, value in sides.items() if value is not None}
        self.closed_boundaries = not self._open_sides
        self._boundary_ranges = {}
        offset = 0
        left, right, axes = [grid.left], [grid.right], [grid.axis]
        widths = np.minimum(grid.widths[grid.left, grid.axis], grid.widths[grid.right, grid.axis])
        lengths, distances = [grid.span], [widths]
        kinds, stages = [np.zeros(g.m, int)], []
        for side, axis, positive in (("west", 0, False), ("east", 0, True),
                                     ("south", 1, False), ("north", 1, True)):
            ids, spans = g.boundary(side)
            self._boundary_ranges[side] = (offset, offset + len(ids))
            offset += len(ids)
            ghost = np.full_like(ids, -1)
            left.append(ids if positive else ghost)
            right.append(ghost if positive else ids)
            axes.append(np.full_like(ids, axis))
            lengths.append(spans)
            distances.append(grid.widths[ids, axis])
            bc = sides.pop(side, None)
            free = isinstance(bc, str) and bc == "free"
            kind = 1 if bc is None else (2 if free else 3)
            kinds.append(np.full_like(ids, kind))
            stages.append(field(bc if kind == 3 else 0., len(ids), "boundary stage"))
        if sides:
            raise ValueError(f"Unknown boundary sides {list(sides)}")
        f.conn = connections(np.concatenate(left), np.concatenate(right), g.n, device)
        f.axis = wp.array(np.concatenate(axes), dtype=wp.int32, device=device)
        f.geometry = wp.array(np.column_stack((np.concatenate(lengths), np.concatenate(distances))),
                              dtype=wp.vec2d, device=device)
        f.kind = wp.array(np.concatenate(kinds), dtype=wp.int32, device=device)
        f.boundary_value = g.upload(np.concatenate(stages))
        f.flux = wp.empty(f.axis.size, dtype=wp.vec3d, device=device)
        f.pressure = wp.empty(f.axis.size, dtype=wp.vec2d, device=device)
        f.volume = g.empty(f.axis.size)
        self.cells, self.faces = c, f
        self._graph = None
        self._record_shear = False
        self._counterflow = None
        self._no_gross = wp.empty(0, dtype=wp.vec2d, device=device)
        self._backup = wp.empty_like(c.q), wp.empty_like(c.totals), wp.empty_like(c.returned)

    def set_boundary_inflow(self, *, side, discharge_m3_s):
        """Replace one side with inward discharges in m³/s, zero for walls.

        A scalar is a total distributed in proportion to exposed length.
        An array supplies one volume rate per face in boundary_cells order.
        Rates remain constant until the next call, including CUDA replay.
        """
        if side not in self._boundary_ranges:
            raise ValueError("Expected west, east, south or north")
        start, stop = self._boundary_ranges[side]
        spans = self.graph.boundary(side)[1]
        if stop == start:
            raise ValueError("No exposed faces on this side")
        rates = np.asarray(discharge_m3_s, dtype=np.float64)
        if rates.ndim == 0:
            rates = np.full_like(spans, float(rates) / spans.sum(), dtype=np.float64)
        elif rates.shape == spans.shape:
            rates = rates / spans
        else:
            raise ValueError("Expected a total discharge or one rate per boundary face")
        if not np.all(np.isfinite(rates)) or np.any(rates < 0.):
            raise ValueError("Inflow must be finite and nonnegative")
        # Preserve the pointers used by captured CUDA graphs.
        self.faces.boundary_value[start:stop].assign(rates)
        interior = self.graph.m
        kinds = np.where(rates > 0., 4, 1).astype(np.int32)
        self.faces.kind[interior+start:interior+stop].assign(kinds)
        if np.any(rates):
            self._open_sides.add(side)
        else:
            self._open_sides.discard(side)
        self.closed_boundaries = not self._open_sides

    def set_boundary_normal_depth(self, *, side, friction_slope):
        """Use a one-way wide-channel Manning rating on an exterior side.

        Supply a positive dimensionless friction slope. The solver uses
        the Manning roughness of each exposed cell and permits outward
        supercritical flow to leave without imposing a downstream state.
        """
        if side not in self._boundary_ranges:
            raise ValueError("Expected west, east, south or north")
        if not np.isscalar(friction_slope) or not math.isfinite(friction_slope) or friction_slope <= 0.:
            raise ValueError("Expected a finite positive friction slope")
        start, stop = self._boundary_ranges[side]
        if stop == start:
            raise ValueError("No exposed faces on this side")
        n = self.cells.roughness.numpy()[self.graph.boundary(side)[0]]
        if np.any(n <= 0.):
            raise ValueError("Normal depth requires positive Manning roughness")
        factor = math.sqrt(friction_slope) / n
        if not np.isfinite(factor).all():
            raise ValueError("Nonfinite Manning rating")
        self.faces.boundary_value[start:stop].assign(factor)
        interior = self.graph.m
        self.faces.kind[interior+start:interior+stop].fill_(5)
        self._open_sides.add(side)
        self.closed_boundaries = False

    def set_water_depth(self, depth):
        if self.steps:
            raise ValueError("Set initial depth before stepping")
        h = field(depth, self.grid.n, "water depth", nonnegative=True)
        q = self.cells.q.numpy().copy()
        q[:, 0] = h
        self.cells.q.assign(q)
        self.initial_volume = float(h @ self.grid.areas)

    def set_momentum(self, *, hu, hv):
        if self.steps:
            raise ValueError("Set initial momentum before stepping")
        q = self.cells.q.numpy().copy()
        q[:, 1] = field(hu, self.grid.n, "hu")
        q[:, 2] = field(hv, self.grid.n, "hv")
        self.cells.q.assign(q)

    def set_source_rates(self, *, rain=0., infil=0.):
        # Validate both before replacing either field. Avoid a host vector and
        # full device upload on each step of a spatially uniform hyetograph.
        rates = []
        for x in (rain, infil):
            if np.isscalar(x):
                if not math.isfinite(x) or x < 0.:
                    raise ValueError("Invalid source rate")
                rates.append(float(x))
            else:
                rates.append(field(x, self.grid.n, "source rate", nonnegative=True))
        for target, rate in zip((self.cells.rain, self.cells.infil), rates):
            if np.isscalar(rate):
                target.fill_(rate)
            else:
                target.assign(rate)
        self.has_prescribed_infiltration = bool(np.any(rates[1]))
        self._rain_everywhere = bool(np.all(rates[0]))

    def get_conservative_state(self):
        return readback.snapshot(self.cells.q)

    def get_water_depth(self):
        return readback.first_component(self.cells.q)

    def _enqueue(self):
        c, f, ctrl = self.cells, self.faces, self.ctrl
        n, m = self.graph.n, f.axis.size
        wp.launch(_begin, dim=1, inputs=[ctrl, self.maximum_dt], device=self.device)
        size, lanes = reduction_size(m, self.device)
        wp.launch(_riemann, dim=size, block_dim=lanes, device=self.device, inputs=[
            c, f, ctrl, self.gravity, self.dry_depth, self.cfl, lanes])
        wp.launch(_draining, dim=n, inputs=[c, f, ctrl, c.q, self._all_ids], device=self.device)
        wp.launch(_accept, dim=m, inputs=[f, c, ctrl], device=self.device)
        wp.launch(_update, dim=n, inputs=[c, f, ctrl, self.graph.m, self.gravity, self.dry_depth], device=self.device)
        wp.launch(_finish, dim=1, inputs=[ctrl, self.minimum_dt], device=self.device)

    def _full_schedule(self):
        if not self.device.is_cuda:
            return self._enqueue
        if self._graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._enqueue()
            self._graph = capture.graph
        return lambda: wp.capture_launch(self._graph)

    def _run(self, duration, limit, one=False, fixed=False, scheduler=None):
        if (not math.isfinite(duration) or duration <= 0 or isinstance(limit, bool)
                or not isinstance(limit, (int, np.integer)) or limit < 1):
            raise ValueError("Expected positive duration and step limit")
        control = np.zeros(self.ctrl.size)
        control[1], control[9] = duration, float(one)
        self.ctrl.assign(control)
        state = self.cells.q, self.cells.totals, self.cells.returned
        for backup, value in zip(self._backup, state):
            wp.copy(backup, value)
        try:
            if self.device.is_cuda and (self._graph is None or scheduler is not None):
                wp.load_module(module=__name__, device=self.device)
                if self.method_name != "fv1":
                    wp.load_module(module=__package__+".local_fv2", device=self.device)
            if scheduler is not None:
                enqueue, review = scheduler(0, 0.)
            else:
                enqueue, review = self._full_schedule(), None
            steps = 0
            while steps < limit:
                batch = min(32 if self.device.is_cuda else 1, limit-int(steps))
                # A graph launch can commit at most one synchronised step.
                # Stop at the same review point on CPU and CUDA, even
                # when a rejected CFL trial uses up a launch.
                if review is not None:
                    batch = min(batch, review-int(steps))
                for _ in range(batch):
                    enqueue()
                elapsed, _, dt, steps, invalid, _, _, retries, repack, _, _ = self.ctrl.numpy()
                if retries >= 12:
                    raise ArithmeticError("Local stage CFL retry limit exceeded")
                if invalid == 2.:
                    raise ArithmeticError("Local CFL step below minimum_dt")
                if invalid == 3.:
                    raise ArithmeticError("Local pressure solve failed its true residual check")
                if invalid or not math.isfinite(elapsed) or not dt >= 0:
                    raise ArithmeticError(f"Invalid local {self.method_name.upper()} state")
                if elapsed >= duration or (one and (fixed or steps > 0)):
                    break
                if (repack or steps == review) and steps < limit:
                    # The step into the outer ring has committed. Subsequent
                    # launches in the CUDA batch were held by _begin.
                    if repack:
                        self.ctrl[8:9].zero_()
                    enqueue, review = scheduler(int(steps), float(elapsed))
            if (not one or fixed) and elapsed < duration:
                raise ArithmeticError("CFL restricted the requested interval or exceeded the step limit")
            if not math.isfinite(self.time+elapsed) or self.time+elapsed <= self.time:
                raise ArithmeticError("Flow interval cannot advance the clock")
        except Exception:
            for backup, value in zip(self._backup, state):
                wp.copy(value, backup)
            raise
        self.time += float(elapsed)
        self.steps += int(steps)
        return {"steps": int(steps), "duration_s": float(elapsed), "cuda_graph": self.device.is_cuda}

    def _restore_previous_state(self, time, steps):
        """Undo the last accepted interval if its downstream receiver rejects it."""
        wp.copy(self.cells.q, self._backup[0])
        wp.copy(self.cells.totals, self._backup[1])
        wp.copy(self.cells.returned, self._backup[2])
        self.time, self.steps = time, steps

    def run_device_loop(self, *, duration, max_steps=1000000):
        return self._run(duration, max_steps)

    def step_with_receipt(self, *, remaining_time=None, fixed_dt=None):
        if remaining_time is not None and fixed_dt is not None:
            raise ValueError("Choose remaining_time or fixed_dt")
        start = self.time
        limit = self.maximum_dt if remaining_time is None else remaining_time
        accepted = self._run(limit if fixed_dt is None else fixed_dt, 1, one=True, fixed=fixed_dt is not None)
        c = self.cells
        return LeafWaterReceipt(self.graph, start, accepted["duration_s"], wp.clone(c.start), wp.clone(c.end),
                                wp.clone(self.faces.volume[:self.graph.m]) if self.graph.m else self.graph.empty(0),
                                wp.clone(c.incoming), wp.clone(c.outgoing),
                                interface_m3=wp.clone(c.transfer), rainfall_m3=wp.clone(c.precipitation),
                                bed_shear_pa=self._shear(),
                                counterflow_m3=(wp.clone(self._counterflow)
                                                if self._counterflow is not None else None))

    def _finish_exchange(self, receipt, down, *, gross=None):
        """Finish a provisional water step inside advance_local_infiltration."""
        c = self.cells
        wp.launch(_exchange, dim=self.grid.n, device=self.device, inputs=[
            c, down, self._no_gross if gross is None else gross, self.dry_depth, self.ctrl])
        if self.ctrl.numpy()[4]:
            raise ArithmeticError("Soil exchange exceeds available surface water")
        return replace(receipt, water_end=wp.clone(c.end), injection=wp.clone(c.incoming),
                       extraction=wp.clone(c.outgoing), interface_m3=wp.clone(c.transfer),
                       bed_shear_pa=self._shear())

    def _shear(self):
        if self._record_shear:
            from .local_sediment import endpoint_shear
            return endpoint_shear(self)

    def create_sediment_transport(self, initial_concentration=0., **options):
        from .local_sediment import LocalSediment
        return LocalSediment(self, initial_concentration, **options)

    def create_solute_transport(self, initial_concentration=0., *, advection=DEFAULT_LOCAL_ADVECTION,
                                linear_preconditioner="auto"):
        """Use bounded MUSCL advection by default, or select advection="upwind"."""
        return LeafTransport(self.graph, (self.grid.n,), initial_concentration, self.time, advection=advection,
                             linear_preconditioner=linear_preconditioner)

    def create_heat_transport(self, initial_temperature, *, solid_capacity_m3=0., advection=DEFAULT_LOCAL_ADVECTION,
                                linear_preconditioner="auto"):
        return LeafHeat(self.graph, (self.grid.n,), initial_temperature, self.time,
                        solid_capacity_m3=solid_capacity_m3, advection=advection,
                        linear_preconditioner=linear_preconditioner)

    def cumulative_accounting(self, *, return_depth=False):
        """Return the water ledger, optionally paired with its depth snapshot."""
        # Accumulate the four contiguous counters per cell together.
        rain, infil, added, removed = np.einsum("ij->j", self.cells.totals.numpy())
        depth = self.get_water_depth()
        storage = depth @ self.grid.areas
        returned = float(self.cells.returned.numpy().sum())
        residual = self.initial_volume + rain + returned - infil + added - removed - storage
        budget = {"storage": float(storage), "rain": float(rain), "infiltration": float(infil),
                "exfiltration": returned, "boundary_inflow": float(added), "boundary_outflow": float(removed),
                "residual": float(residual)}
        return (budget, depth) if return_depth else budget
