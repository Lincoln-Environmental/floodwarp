"""One-way lift stations on the accepted FV1 and MUSCL–Hancock step.

Each link owns its cells. With the hydraulic step held fixed, changing
storage gives an affine lift as a function of pumped volume. Integrating
the rating curve on this path resolves shutoff within a single step.
"""
from collections.abc import Mapping
import hashlib
import json
from numbers import Real

import numpy as np
import warp as wp

from floodwarp.config import PRECISION_MODE
from floodwarp.fv1_intakes import accumulate, debit

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class Pump:
    inlet: int
    outlet: int                 # -1 for an external discharge
    inlet_area: wp.float64
    outlet_area: wp.float64
    tail: wp.float64
    start: wp.float64
    stop: wp.float64
    shutoff: wp.float64
    capacity: wp.float64
    full: wp.float64            # screw pump full submergence depth
    first: int                  # first and last curve points, inclusive
    last: int


@wp.func
def linear_volume(rate: wp.float64, slope: wp.float64, dt: wp.float64):
    # Integrate dV/dt = rate - slope*V. Avoid cancellation near a flat segment.
    x = slope*dt
    if x < wp.float64(1.e-5):
        return rate*dt*(wp.float64(1.)-x*(wp.float64(.5)-x/wp.float64(6.)))
    return rate*((wp.float64(1.)-wp.exp(-x))/slope)


@wp.func
def curve_volume(p: Pump, points: wp.array(dtype=wp.vec2d), initial_head: wp.float64,
                 head_per_volume: wp.float64, dt: wp.float64):
    # Hold the zero-lift flow until the receiving stage exceeds the source.
    head = wp.max(initial_head, wp.float64(0.))
    remaining = wp.max(dt+wp.min(initial_head, wp.float64(0.))/(p.capacity*head_per_volume),
                       wp.float64(0.))
    volume = p.capacity*(dt-remaining)
    for k in range(p.first, p.last):
        a = points[k]
        b = points[k+1]
        if remaining > wp.float64(0.) and head < b[0]:
            gradient = (a[1]-b[1])/(b[0]-a[0])
            rate = b[1]+gradient*(b[0]-head)
            slope = gradient*head_per_volume
            span = (b[0]-head)/head_per_volume
            next_volume = linear_volume(rate, slope, remaining)
            if next_volume < span or b[1] == wp.float64(0.):
                volume += wp.min(next_volume, span)
                remaining = wp.float64(0.)
            else:
                # Resolve the crossing, then continue on the next segment.
                elapsed = span/rate
                ratio = (rate-b[1])/b[1]
                if ratio > wp.float64(1.e-6):
                    elapsed = wp.log(rate/b[1])/slope
                elif slope > wp.float64(0.):
                    elapsed = span/b[1]*(wp.float64(1.)-ratio*wp.float64(.5)+ratio*ratio/wp.float64(3.))
                volume += span
                remaining -= elapsed
                head = b[0]
    return volume


@wp.func
def screw_volume(p: Pump, depth: wp.float64, dt: wp.float64):
    # Full buckets above full_depth_m, then linear filling down to cutoff.
    full_volume = wp.max(depth-p.full, wp.float64(0.))*p.inlet_area
    if full_volume >= p.capacity*dt:
        return p.capacity*dt
    slope = p.capacity/(p.inlet_area*(p.full-p.stop))
    initial_rate = slope*p.inlet_area*(wp.min(depth, p.full)-p.stop)
    return full_volume+linear_volume(initial_rate, slope, dt-full_volume/p.capacity)


@wp.kernel
def snapshot(pumps: wp.array(dtype=Pump), maximum: wp.array(dtype=wp.float64),
             previous: wp.array(dtype=wp.float64)):
    i = wp.tid()
    previous[i] = maximum[pumps[i].inlet]


@wp.kernel
def transfer(pumps: wp.array(dtype=Pump), points: wp.array(dtype=wp.vec2d),
             enabled: wp.array(dtype=int), records: wp.array2d(dtype=wp.float64),
             q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
             maximum: wp.array(dtype=wp.float64), previous: wp.array(dtype=wp.float64),
             ctrl: wp.array(dtype=wp.float64), hancock: int, dry: wp.float64):
    i = wp.tid()
    dt = ctrl[2]
    if ctrl[7] != wp.float64(0.) or dt <= wp.float64(0.):
        return
    if hancock != 0:
        if dt > ctrl[17]:
            return
    p = pumps[i]
    donor = q[p.inlet]
    h = donor[0]
    tail = p.tail
    dh_dv = wp.float64(1.)/p.inlet_area
    if p.outlet >= 0:
        tail = bed[p.outlet]+q[p.outlet][0]
        dh_dv += wp.float64(1.)/p.outlet_area
    lift = tail-(bed[p.inlet]+h)
    records[i, 0] = wp.float64(0.)
    records[i, 4] = wp.max(lift, wp.float64(0.))
    # Subtracting two absolute stages can put the same physical shutoff
    # just below the threshold on successive steps. Avoid false restarts.
    scale = wp.max(wp.max(wp.abs(tail), wp.abs(bed[p.inlet])), wp.max(h, p.shutoff))
    head_tol = wp.float64(1.7763568394002505e-15)*scale
    if enabled[i] == 0 or h <= p.stop or p.shutoff-lift <= head_tol:
        records[i, 7] = wp.float64(0.)
        return
    if records[i, 7] == wp.float64(0.):
        if h < p.start:
            return
        records[i, 7] = wp.float64(1.)
        records[i, 3] += wp.float64(1.)
    requested = p.capacity*dt
    if p.last > p.first:
        requested = curve_volume(p, points, lift, dh_dv, dt)
    elif p.full > p.stop:
        requested = screw_volume(p, h, dt)
    # A finite lift limit can stop even a constant-discharge pump midstep.
    allowed = wp.min((h-p.stop)*p.inlet_area, (p.shutoff-lift)/dh_dv)
    amount = wp.min(allowed, requested)
    r = debit(q, p.inlet, p.inlet_area, amount, p.stop, dry)
    volume = r[2]
    if p.outlet >= 0 and volume > wp.float64(0.):
        target = q[p.outlet]
        after = target[0]+volume/p.outlet_area
        if after == target[0]:
            # No representable receiver change. Do not lose donor storage.
            q[p.inlet] = donor
            volume = wp.float64(0.)
        else:
            q[p.outlet] = wp.vec3d(after, target[1], target[2])
            maximum[p.outlet] = wp.max(maximum[p.outlet], after)
    maximum[p.inlet] = wp.max(previous[i], q[p.inlet][0])
    records[i, 0] = volume/dt
    accumulate(records, i, 1, volume)
    records[i, 5] = wp.max(records[i, 5], volume/dt)
    if requested >= allowed or q[p.inlet][0] <= p.stop or p.shutoff-lift-volume*dh_dv <= head_tol:
        records[i, 6] += wp.float64(1.)
        records[i, 7] = wp.float64(0.)


def _number(item, name):
    v = item.get(name)
    if isinstance(v, bool) or not isinstance(v, Real):
        raise ValueError(f"Pump requires finite numeric {name}")
    try:
        value = float(v)
    except OverflowError as exc:
        raise ValueError(f"Pump requires finite numeric {name}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Pump requires finite numeric {name}")
    return value


def _endpoint(active, dx, dy, item, side, used):
    ny, nx = active.shape
    row, col = item.get(side+"_row"), item.get(side+"_col")
    if (any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (row, col))
            or not 0 <= row < ny or not 0 <= col < nx or not active[row, col]):
        raise ValueError("Pump endpoints require active integer row and column indices")
    if (row, col) in used:
        raise ValueError("Pump cells must be distinct from every other endpoint and intake")
    used.add((row, col))
    area = np.broadcast_to(dx, nx)[col]*np.broadcast_to(dy, ny)[row]
    if not np.isfinite(area) or area <= 0.:
        raise ValueError("Pump cells require finite positive areas")
    return int(row*nx+col), float(area)


def _definition(active, dx, dy, item, points, used):
    fields = {"type", "id", "inlet_row", "inlet_col", "on_depth_m", "off_depth_m"}
    p = Pump()
    p.inlet, p.inlet_area = _endpoint(active, dx, dy, item, "inlet", used)
    if "outlet_stage_m" in item:
        fields.add("outlet_stage_m")
        p.outlet = -1
        p.tail = _number(item, "outlet_stage_m")
    else:
        fields.update(("outlet_row", "outlet_col"))
        p.outlet, p.outlet_area = _endpoint(active, dx, dy, item, "outlet", used)
    p.start = _number(item, "on_depth_m")
    p.stop = _number(item, "off_depth_m")
    if not 0. <= p.stop <= p.start:
        raise ValueError("Require 0 <= off_depth_m <= on_depth_m")
    if item["type"] == "screw_pump":
        fields.update(("displacement_m3_rev", "speed_rpm", "volumetric_efficiency", "full_depth_m", "max_head_m"))
        speed = _number(item, "speed_rpm")
        displacement = _number(item, "displacement_m3_rev")
        efficiency = _number(item, "volumetric_efficiency")
        p.full = _number(item, "full_depth_m")
        if min(speed, displacement) <= 0. or not 0. < efficiency <= 1. or p.full <= p.stop:
            raise ValueError("Invalid screw speed, displacement, volumetric efficiency or full depth")
        p.capacity = displacement*(speed/60.)*efficiency
        p.shutoff = _number(item, "max_head_m")
    elif "head_flow_curve" in item:
        fields.add("head_flow_curve")
        raw = np.asarray(item["head_flow_curve"], dtype=object)
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in raw.flat):
            raise ValueError("Supply numeric pump curve pairs")
        try:
            curve = raw.astype(float)
        except OverflowError as exc:
            raise ValueError("Supply finite pump curve pairs") from exc
        if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 2
                or not np.isfinite(curve).all() or curve[0, 0] != 0. or curve[-1, 1] != 0.
                or np.any(curve[:-1, 1] <= 0.) or np.any(np.diff(curve[:, 0]) <= 0.)
                or np.any(np.diff(curve[:, 1]) > 0.)):
            raise ValueError("Require [head, flow] from zero lift to shutoff with rising head and nonincreasing flow")
        p.capacity, p.shutoff = float(curve[0, 1]), float(curve[-1, 0])
        p.first = len(points)
        points.extend(curve.tolist())
        p.last = len(points)-1
    else:
        fields.update(("capacity_m3_s", "max_head_m"))
        p.capacity = _number(item, "capacity_m3_s")
        p.shutoff = _number(item, "max_head_m")
    if set(item) != fields or not np.isfinite(p.capacity) or min(p.capacity, p.shutoff) <= 0.:
        raise ValueError("Invalid pump fields, capacity or maximum lift")
    return p


def split_structures(solver, structures):
    """Separate active lifts from passive links, rejecting ambiguous ownership."""
    pumps, passive = [], []
    for item in structures:
        if not isinstance(item, Mapping):
            raise ValueError("Supply hydraulic structure records as mappings")
        (pumps if item.get("type") in ("pump", "screw_pump") else passive).append(item)
    if not pumps:
        return passive, None
    definitions, points = prepare_pumps(active=solver._active, dx=solver.dx, dy=solver.dy, pumps=pumps,
                                        passive=passive, intake_cells=solver.intake_cells)
    return passive, Pumps(solver, pumps, definitions, points)


def prepare_pumps(*, active, dx, dy, pumps, passive=(), intake_cells=()):
    """Validate records without a device allocation during UI input review."""
    if PRECISION_MODE != "fp64":
        raise ValueError("Pumps require FP64 state")
    if not pumps or any(not isinstance(item, Mapping) or item.get("type") not in ("pump", "screw_pump")
                        for item in pumps):
        raise ValueError("Supply one or more pump or screw_pump structures")
    names = [item.get("id") for item in (*pumps, *passive)]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Use unique nonempty structure IDs")
    used = set(intake_cells)
    for link in passive:
        for side in ("inlet", "outlet"):
            used.add((link.get(side+"_row"), link.get(side+"_col")))
    points = []
    return [_definition(active, dx, dy, item, points, used) for item in pumps], points


class Pumps:
    """Immutable definitions and device-resident switch, rate and volume state."""

    def __init__(self, solver, items, definitions, points):
        self.names = [item["id"] for item in items]
        self.external = np.array([p.outlet < 0 for p in definitions])
        normalized = [self.names, [p.numpy_value() for p in definitions], points]
        self.identity = hashlib.sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()
        device = solver.device
        self.definitions = wp.array(definitions, dtype=Pump, device=device)
        self.points = wp.array(points or [[0., 0.]], dtype=wp.vec2d, device=device)
        self.previous = wp.empty(len(items), dtype=wp.float64, device=device)
        self.enabled = solver._fields["pump_enabled"] = wp.ones(len(items), dtype=int, device=device)
        # Last Q, cumulative V, Kahan correction, starts, lift, peak Q,
        # limited steps and running flag. Snapshot all eight together.
        self.records = solver._fields["pump_records"] = wp.zeros((len(items), 8), dtype=wp.float64, device=device)

    def snapshot(self, solver):
        wp.launch(snapshot, dim=len(self.names), device=solver.device,
                  inputs=[self.definitions, solver._fields["maximum"], self.previous])

    def enqueue(self, solver, hancock=False):
        f = solver._fields
        wp.launch(transfer, dim=len(self.names), device=solver.device,
                  inputs=[self.definitions, self.points, self.enabled, self.records, solver.q,
                          f["bed"], f["maximum"], self.previous, solver.ctrl, int(hancock), solver.dry_depth])

    def switch(self, enabled):
        if not isinstance(enabled, Mapping) or any(k not in self.names or type(v) is not bool for k, v in enabled.items()):
            raise ValueError("Supply known pump IDs mapped to boolean enable flags")
        state = self.enabled.numpy().copy()
        for name, value in enabled.items():
            state[self.names.index(name)] = int(value)
        self.enabled.assign(state)

    def diagnostics(self):
        return [dict(id=name, external=bool(external), enabled=bool(enabled), running=bool(row[7]),
                     discharge_m3_s=float(row[0]), forward_volume_m3=float(row[1]), reverse_volume_m3=0.,
                     net_volume_m3=float(row[1]), starts=int(row[3]), last_lift_m=float(row[4]),
                     maximum_abs_discharge_m3_s=float(row[5]), limited_steps=int(row[6]))
                for name, external, enabled, row in zip(self.names, self.external, self.enabled.numpy(),
                                                        self.records.numpy(), strict=True)]

    @staticmethod
    def validate(arrays):
        records = arrays["pump_records"]
        if (np.any(records[:, [0, 1, 3, 4, 5, 6]] < 0.) or not np.isin(records[:, 7], [0., 1.]).all()
                or not np.isin(arrays["pump_enabled"], [0, 1]).all()
                or np.any(records[:, [3, 6]] != np.floor(records[:, [3, 6]]))):
            raise ValueError("Invalid pump switch or volume ledger")
