"""One coarse local-inertial Green–Ampt source update, at fixed dt.

This operator deliberately stops at the source interface. Committed face
fluxes, when present, are independent inputs supplied by the momentum step.
The momentum solve and continuity update are not differentiated here.
"""

from copy import copy

import numpy as np
import warp as wp

from .config import PRECISION_MODE
from .local_inertial_kernels import (
    _green_ampt_dry_source_depth,
    _green_ampt_potential_depth,
)
from .local_inertial_solver import LocalInertialSolver


@wp.struct
class _Inputs:
    water_depth: wp.array2d(dtype=wp.float64)
    cumulative_infiltration: wp.array2d(dtype=wp.float64)
    infiltration_cap_remaining_m: wp.array2d(dtype=wp.float64)
    rainfall_rate: wp.array2d(dtype=wp.float64)
    other_source_rate: wp.array2d(dtype=wp.float64)
    additional_source_rate: wp.array2d(dtype=wp.float64)
    green_ampt_ks: wp.array2d(dtype=wp.float64)
    green_ampt_psi: wp.array2d(dtype=wp.float64)
    green_ampt_delta_theta: wp.array2d(dtype=wp.float64)
    committed_qx: wp.array2d(dtype=wp.float64)
    committed_qy: wp.array2d(dtype=wp.float64)


@wp.struct
class _Outputs:
    water_depth: wp.array2d(dtype=wp.float64)
    cumulative_infiltration: wp.array2d(dtype=wp.float64)
    infiltration_cap_remaining_m: wp.array2d(dtype=wp.float64)
    applied_infil: wp.array2d(dtype=wp.float64)


@wp.struct
class _Step:
    accepted: wp.array2d(dtype=wp.float64)
    active: wp.array2d(dtype=wp.int32)
    excluded: wp.array2d(dtype=wp.int32)
    capped: int
    committed: int
    dt: wp.float64
    dx: wp.float64
    dy: wp.float64
    metrics: wp.array2d(dtype=wp.float64)


@wp.func
def _potential_partials(f: wp.float64, ks: wp.float64, a: wp.float64,
                        r: wp.float64, dt: wp.float64, dry: bool, uptake: wp.float64):
    # Derivatives of potential uptake w.r.t. history, Ks, suction*deficit,
    # and total supplied rate. Follow the exact dry-to-ponded switch.
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if ks <= zero or (dry and r <= zero):
        return wp.vec4d(zero)
    if dry and r <= ks:
        return wp.vec4d(zero, zero, zero, dt)
    if a <= zero:
        return wp.vec4d(zero, dt, zero, zero)
    pre = zero
    if dry:
        ponding = ks * a / (r - ks)
        if f < ponding:
            pre = wp.min(dt, (ponding - f) / r)
            if pre >= dt:
                return wp.vec4d(zero, zero, zero, dt)

    # Differentiate the converged safeguarded-Newton equation
    # x - a log(1+x/(b+a)) = Ks (dt-pre), with b = f + r*pre.
    # At ponding, b/(b+a) = Ks/r, so the terms in d(pre) cancel.
    b = f + r * pre
    x = uptake - r * pre
    inv_j = (b + a + x) / (b + x)
    df = -a * x / ((b + a) * (b + x))
    ratio = x / (b + a)
    # Evaluate (1+r)log(1+r)-r without subtractive cancellation.
    rem = (one + ratio) * wp.log(one + ratio) - ratio
    if ratio < wp.float64(.001):
        rem = ratio * ratio * (wp.float64(.5) + ratio * (wp.float64(-1.0 / 6.0)
                + ratio * (wp.float64(1.0 / 12.0) + ratio * (wp.float64(-.05)
                + ratio * wp.float64(1.0 / 30.0)))))
    da = (b * ratio + (b + a) * rem) / (b + x)
    return wp.vec4d(df, (dt - pre) * inv_j, da, (one + df) * pre)


@wp.func
def _uptake(s: _Step, v: _Inputs, j: int, i: int, drain: wp.float64):
    # Coefficients for the three state variables and committed outward
    # depth, three source rates, and three soil properties. Never assembled
    # as arrays. Only the forward kernels decide the accepted water supply.
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if s.excluded[j, i] != 0:
        return wp.vec4d(zero), wp.vec3d(zero), wp.vec3d(zero)
    h = v.water_depth[j, i]
    f = wp.max(v.cumulative_infiltration[j, i], zero)
    k = v.green_ampt_ks[j, i]
    psi = v.green_ampt_psi[j, i]
    theta = v.green_ampt_delta_theta[j, i]
    rain = wp.max(zero, v.rainfall_rate[j, i])
    other = wp.max(zero, v.other_source_rate[j, i])
    additional = wp.max(zero, v.additional_source_rate[j, i])
    rate = rain + other + additional
    dry = h - drain <= zero
    rainfall = rain * s.dt
    pond = h + other * s.dt + additional * s.dt
    if s.committed != 0:
        pond = wp.max(zero, pond - drain)
    sink = s.accepted[j, i]
    if s.capped != 0 and sink >= v.infiltration_cap_remaining_m[j, i]:
        return wp.vec4d(zero, zero, one, zero), wp.vec3d(zero), wp.vec3d(zero)
    # With unit wet fraction, uptake below the total available depth is
    # the converged capacity. Reuse it directly. At the availability limit
    # recover the production capacity to distinguish ties and active caps.
    capacity = sink
    if sink >= rainfall + pond:
        if dry:
            capacity = _green_ampt_dry_source_depth(f, k, psi, theta, rate, s.dt)
        else:
            capacity = _green_ampt_potential_depth(f, k, psi, theta, s.dt)
    if pond < capacity - wp.min(rainfall, capacity):
        available = wp.where(pond > zero, one, zero)
        return (wp.vec4d(available, zero, zero, -available),
                wp.vec3d(s.dt, s.dt * available, s.dt * available), wp.vec3d(zero))

    partials = _potential_partials(f, k, psi * theta, rate, s.dt, dry, capacity)
    return (wp.vec4d(zero, partials[0], zero, zero), wp.vec3d(partials[3]),
            wp.vec3d(partials[1], theta * partials[2], psi * partials[2]))


@wp.kernel(enable_backward=False)
def _product(s: _Step, v: _Inputs, d: _Inputs, e: _Outputs, reverse: int):
    j, i = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if s.active[j, i] == 0:
        if reverse == 0:
            e.water_depth[j, i] = d.water_depth[j, i]
            e.cumulative_infiltration[j, i] = d.cumulative_infiltration[j, i]
            e.infiltration_cap_remaining_m[j, i] = d.infiltration_cap_remaining_m[j, i]
        else:
            d.water_depth[j, i] += e.water_depth[j, i]
            d.cumulative_infiltration[j, i] += e.cumulative_infiltration[j, i]
            d.infiltration_cap_remaining_m[j, i] += e.infiltration_cap_remaining_m[j, i]
        return
    drain = zero
    face = wp.vec4d(zero)
    if s.committed != 0:
        dx = s.dx
        dy = s.dy
        if s.metrics.shape[0] != 0:
            dx = s.metrics[i, 0]
            dy = s.metrics[s.active.shape[1] + 1 + j, 0]
        west = v.committed_qx[j, i]
        east = v.committed_qx[j, i + 1]
        south = v.committed_qy[j, i]
        north = v.committed_qy[j + 1, i]
        drain = s.dt * ((wp.max(zero, east) + wp.max(zero, -west)) / dx
                        + (wp.max(zero, north) + wp.max(zero, -south)) / dy)
        face = wp.vec4d(wp.where(west < zero, -s.dt / dx, zero),
                        wp.where(east > zero, s.dt / dx, zero),
                        wp.where(south < zero, -s.dt / dy, zero),
                        wp.where(north > zero, s.dt / dy, zero))
    state, source, soil = _uptake(s, v, j, i, drain)
    use_cap = wp.where(s.capped != 0 and s.excluded[j, i] == 0, one, zero)
    dr = wp.where(v.rainfall_rate[j, i] >= zero, one, zero)
    d_other = wp.where(v.other_source_rate[j, i] >= zero, one, zero)
    dg = wp.where(v.additional_source_rate[j, i] >= zero, one, zero)
    if reverse == 0:
        outward = zero
        if s.committed != 0:
            outward = wp.dot(face, wp.vec4d(d.committed_qx[j, i], d.committed_qx[j, i+1],
                                             d.committed_qy[j, i], d.committed_qy[j+1, i]))
        h = d.water_depth[j, i]
        f = d.cumulative_infiltration[j, i]
        cap = d.infiltration_cap_remaining_m[j, i]
        rain = dr * d.rainfall_rate[j, i]
        other = d_other * d.other_source_rate[j, i]
        added = dg * d.additional_source_rate[j, i]
        sink = (wp.dot(state, wp.vec4d(h, f, cap, outward))
                + wp.dot(source, wp.vec3d(rain, other, added))
                + wp.dot(soil, wp.vec3d(d.green_ampt_ks[j, i], d.green_ampt_psi[j, i],
                                        d.green_ampt_delta_theta[j, i])))
        e.water_depth[j, i] = h + (rain + other + added) * s.dt - sink
        e.cumulative_infiltration[j, i] = f + sink
        e.infiltration_cap_remaining_m[j, i] = cap - use_cap * sink
        e.applied_infil[j, i] = sink
    else:
        h = e.water_depth[j, i]
        f = e.cumulative_infiltration[j, i]
        cap = e.infiltration_cap_remaining_m[j, i]
        # Routing can already have contributed to the entry-state gradient.
        # Accumulate here, just as for the shared committed face inputs.
        sink = e.applied_infil[j, i] - h + f - use_cap * cap
        d.water_depth[j, i] += h + state[0] * sink
        d.cumulative_infiltration[j, i] += f + state[1] * sink
        d.infiltration_cap_remaining_m[j, i] += cap + state[2] * sink
        d.rainfall_rate[j, i] += dr * (s.dt * h + source[0] * sink)
        d.other_source_rate[j, i] += d_other * (s.dt * h + source[1] * sink)
        d.additional_source_rate[j, i] += dg * (s.dt * h + source[2] * sink)
        d.green_ampt_ks[j, i] += soil[0] * sink
        d.green_ampt_psi[j, i] += soil[1] * sink
        d.green_ampt_delta_theta[j, i] += soil[2] * sink
        if s.committed != 0 and state[3] != zero:
            force = state[3] * sink
            wp.atomic_add(d.committed_qx, j, i, face[0] * force)
            wp.atomic_add(d.committed_qx, j, i + 1, face[1] * force)
            wp.atomic_add(d.committed_qy, j, i, face[2] * force)
            wp.atomic_add(d.committed_qy, j + 1, i, face[3] * force)


_STATE = ("water_depth", "cumulative_infiltration", "infiltration_cap_remaining_m")
_SOURCE = ("rainfall_rate", "other_source_rate", "additional_source_rate")
_SOIL = ("green_ampt_ks", "green_ampt_psi", "green_ampt_delta_theta")
_OUTPUTS = (*_STATE, "applied_infil")


def _assign(dst, value, name):
    if isinstance(value, wp.array):
        if value.shape != dst.shape or value.dtype != dst.dtype or value.device != dst.device:
            raise ValueError(f"Expected {name} to match the solver array")
        wp.copy(dst, value)
    else:
        a = np.ascontiguousarray(value, dtype=np.float64)
        if a.shape != dst.shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid array for {name}")
        dst.assign(a)


def _result(fields, names, device):
    out = {}
    for name in names:
        value = getattr(fields, name)
        if device:
            out[name] = wp.clone(value)
        else:
            out[name] = value.numpy().copy()
            if not np.isfinite(out[name]).all():
                raise ArithmeticError(f"Nonfinite Green-Ampt output for {name}")
    return out


class GreenAmptSourceLinearization:
    """Differentiate one fixed-duration local-inertial source substep.

    Use a solver at entry to the source substep. Pass both committed flux
    fields for sources after the outflow limiter. Otherwise the operator
    describes a source update before momentum. The solver is left unchanged.
    Arrays are indexed as (row, column), including face arrays. Device
    results are independent copies, so subsequent products cannot edit them.
    """

    def __init__(self, solver, dt, *, committed_qx=None, committed_qy=None):
        if (type(solver) is not LocalInertialSolver or PRECISION_MODE != "fp64"
                or solver.hydraulic_geometry_mode != "coarse" or solver.infiltration_method != 3
                or solver._source_subgrid_infiltration_enabled):
            raise ValueError("Green-Ampt source derivatives require coarse FP64 local-inertial Green-Ampt")
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError("Use a positive finite source interval")
        if (committed_qx is None) != (committed_qy is None):
            raise ValueError("Both committed flux arrays are required")
        self.device = solver.device
        self.shape = (solver.ny, solver.nx)
        self.inputs = (*_STATE, *_SOURCE, *_SOIL)
        self.outputs = _OUTPUTS
        self.config = config = _Step()
        config.dt, config.dx, config.dy = float(dt), solver._dx, solver._dy
        config.metrics = solver._metrics
        config.capped = int(solver.infiltration_cap_active)
        config.committed = int(committed_qx is not None)
        config.active = wp.clone(solver.active_mask)
        config.excluded = wp.clone(solver.infiltration_exclusion_mask)
        self.values = values = _Inputs()
        for name in self.inputs:
            setattr(values, name, wp.clone(getattr(solver, name)))
        if config.committed:
            self.inputs += ("committed_qx", "committed_qy")
            values.committed_qx = wp.empty((solver.ny, solver.nx + 1), dtype=wp.float64, device=self.device)
            values.committed_qy = wp.empty((solver.ny + 1, solver.nx), dtype=wp.float64, device=self.device)
            _assign(values.committed_qx, committed_qx, "committed_qx")
            _assign(values.committed_qy, committed_qy, "committed_qy")
            committed_qx, committed_qy = values.committed_qx, values.committed_qy

        # The same production kernel computes the primal state, without
        # touching the solver's accepted state or accounting ledgers.
        work = copy(solver)
        for name in _STATE:
            setattr(work, name, wp.clone(getattr(solver, name)))
        for name in ("applied_infil", "applied_rain", "applied_other", "cumulative_totals"):
            setattr(work, name, wp.zeros_like(getattr(solver, name)))
        work._apply_sources(wp.float64(dt), False, False, committed_qx, committed_qy)
        config.accepted = work.applied_infil
        self.primal = _Outputs()
        self.direction = _Inputs()
        self.response = _Outputs()
        for name in self.inputs:
            setattr(self.direction, name, wp.empty_like(getattr(values, name)))
        for name in self.outputs:
            setattr(self.primal, name, getattr(work, name))
            setattr(self.response, name, wp.empty_like(getattr(work, name)))

    def forward(self, *, device=False):
        return _result(self.primal, self.outputs, device)

    def _apply(self, forcing, reverse, device):
        names = self.outputs if reverse else self.inputs
        unknown = set(forcing) - set(names)
        if unknown:
            raise ValueError(f"Unsupported Green-Ampt source fields {sorted(unknown)}")
        for name in self.inputs:
            getattr(self.direction, name).zero_()
        for name in self.outputs:
            getattr(self.response, name).zero_()
        fields = self.response if reverse else self.direction
        for name, value in forcing.items():
            _assign(getattr(fields, name), value, name)
        wp.launch(_product, dim=self.shape, device=self.device,
                  inputs=[self.config, self.values, self.direction, self.response, int(reverse)])
        if reverse:
            return _result(self.direction, self.inputs, device)
        return _result(self.response, self.outputs, device)

    def jvp(self, direction, *, device=False):
        return self._apply(direction, False, device)

    def vjp(self, forcing, *, device=False):
        return self._apply(forcing, True, device)
