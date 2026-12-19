# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit Hancock substeps coupled to a single pressure step.

The band is rebuilt on the device from the pressure screen on every trial.
Each face touching the band has one explicit owner. Its time-averaged
flux is both the pressure boundary condition and the conservative flux
used by the native update and water ledgers. All substep state is scratch.
"""

import warp as wp

from floodwarp import fv2_kernels as fv
from floodwarp.hancock_pressure import predict_uniform

# The macro gravity Courant limit is two. Leave a buffer beyond the
# distance travelled in one step and the two-cell reconstruction stencil.
_HALO = 5
SUBSTEPS = 10
_DIVISOR = float(SUBSTEPS)
_CAPACITY_DIVISOR = 4  # at most one quarter of active cells


@wp.struct
class _Band:
    mask: wp.array(dtype=wp.uint8)
    cells: wp.array(dtype=wp.int32)
    counts: wp.array(dtype=wp.int32)
    remaining: wp.array(dtype=wp.int32)
    ctrl: wp.array(dtype=wp.float64)
    state: wp.array(dtype=wp.vec3d)
    initial: wp.array(dtype=wp.vec3d)
    balance: wp.array(dtype=wp.vec3d)
    water: wp.array(dtype=wp.float64)
    hu: wp.array(dtype=wp.float64)
    hv: wp.array(dtype=wp.float64)
    left: wp.array(dtype=wp.float64)
    right: wp.array(dtype=wp.float64)
    stride: int


@wp.struct
class _Faces:
    flux: wp.array(dtype=wp.vec3d)
    pressure: wp.array(dtype=wp.vec2d)
    slope: wp.array(dtype=wp.vec4d)
    types: wp.array(dtype=wp.int32)
    stages: wp.array(dtype=wp.float64)
    series: wp.array(dtype=wp.float64)


@wp.func
def halo_max(
    values: wp.array(dtype=wp.float64), i: int, stride: int, pos: int, length: int
):
    # The fixed interior stencil can be unrolled on both backends. Only
    # the margins and grids narrower than the halo need clipped ranges.
    peak = wp.float64(0.0)
    if pos >= _HALO and pos + _HALO < length:
        peak = values[i]
        for j in range(wp.static(_HALO)):
            step = (j + 1) * stride
            peak = wp.max(peak, wp.max(values[i - step], values[i + step]))
    else:
        for offset in range(wp.max(-pos, -_HALO), wp.min(length - pos, _HALO + 1)):
            peak = wp.max(peak, values[i + offset * stride])
    return peak


@wp.kernel(enable_backward=False)
def mark_rows(
    exposed: wp.array(dtype=wp.float64),
    signals: wp.array(dtype=wp.float64),
    rows: wp.array(dtype=wp.float64),
    nx: int,
    gain_sq: wp.float64,
):
    # A separable dilation bounds work even if the entire grid is rough.
    # The two pressure work vectors are free until the linear solve starts.
    i = wp.tid()
    peak = halo_max(exposed, i, 1, i % nx, nx)
    rows[i] = wp.float64(int(peak * gain_sq > signals[0]))


@wp.kernel(enable_backward=False)
def pack(
    band: _Band,
    rows: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    tx: wp.array(dtype=wp.int32),
    ty: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    dry: wp.float64,
):
    i = wp.tid()
    q = band.state
    if active[i] == 0:
        return
    if halo_max(rows, i, nx, i / nx, ny) == wp.float64(0.0):
        return
    band.mask[i] = wp.uint8(1)
    w = i + i / nx
    # The first version only subcycles wet bands. A stage series would
    # require re-sampling at every substep and posting separate exchanges.
    unsafe = tx[w] == 3 or tx[w + 1] == 3 or ty[i] == 3 or ty[i + nx] == 3
    if unsafe or q[i][0] <= wp.float64(2.0) * dry:
        wp.atomic_max(band.counts, 1, 1)
    for side in range(4):
        j = fv.neighbor(i, side / 2, 2 * (side % 2) - 1, nx, ny)
        if j >= 0 and active[j] != 0 and q[j][0] <= wp.float64(2.0) * dry:
            wp.atomic_max(band.counts, 1, 1)
    slot = wp.atomic_add(band.counts, 0, 1)
    if slot < band.cells.shape[0]:
        band.cells[slot] = i
        band.initial[slot] = q[i]


@wp.kernel(enable_backward=False)
def choose(
    band: _Band,
    enabled: wp.array(dtype=wp.int32),
    project: wp.array(dtype=wp.int32),
):
    count = band.counts[0]
    enabled[0] = int(count > 0 and count <= band.cells.shape[0] and band.counts[1] == 0)
    project[0] = enabled[0]


@wp.kernel(enable_backward=False)
def begin(band: _Band, ctrl: wp.array(dtype=wp.float64)):
    band.ctrl[2] = ctrl[2] / wp.float64(_DIVISOR)
    band.ctrl[7] = wp.float64(0.0)
    band.ctrl[17] = wp.float64(1.0e100)
    band.remaining[0] = wp.where(ctrl[2] <= ctrl[17], SUBSTEPS, 0)


@wp.kernel(enable_backward=False)
def predict(
    band: _Band,
    mid: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    inverse_mid: wp.array(dtype=wp.float64),
    fallback: wp.array(dtype=wp.uint8),
    flags: wp.array(dtype=wp.int32),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    x: _Faces,
    y: _Faces,
    metrics: wp.array(dtype=wp.vec3d),
    nx: int,
    ny: int,
    dx: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
):
    for slot in range(wp.tid(), band.counts[0], band.stride):
        i = band.cells[slot]
        predict_uniform(
            i,
            band.state,
            mid,
            inverse,
            inverse_mid,
            fallback,
            flags,
            bed,
            active,
            x.slope,
            y.slope,
            x.types,
            y.types,
            metrics,
            band.ctrl,
            nx,
            ny,
            dx,
            dry,
            g,
            cfl,
        )


@wp.func
def owned_face(
    i: int, side: int, axis: int, mask: wp.array(dtype=wp.uint8), nx: int, ny: int
):
    # Each band cell owns west/south plus east/north on its outer edge.
    if side == 1:
        j = fv.neighbor(i, axis, 1, nx, ny)
        if j >= 0 and mask[j] != wp.uint8(0):
            return -1
    return wp.where(axis == 0, i + i / nx + side, i + side * nx)


@wp.kernel(enable_backward=False)
def faces(
    band: _Band,
    mid: wp.array(dtype=wp.vec3d),
    inverse_mid: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    x: _Faces,
    y: _Faces,
    nx: int,
    ny: int,
    dx: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    mode: int,
    metrics: wp.array(dtype=wp.vec3d),
):
    # Map the two directions to separate groups of threads in one launch.
    axis = wp.tid() / band.stride
    f = wp.where(axis == 0, x, y)
    for slot in range(wp.tid() % band.stride, band.counts[0], band.stride):
        i = band.cells[slot]
        for side in range(2):
            other = fv.neighbor(i, axis, 2 * side - 1, nx, ny)
            if side == 1 and other >= 0 and band.mask[other] != wp.uint8(0):
                continue
            k = wp.where(axis == 0, i + i / nx + side, i + side * nx)
            # Exterior traces stay at the macro midpoint. The fast interior
            # path already knows both indices and the uniform spacing.
            flux = wp.vec3d(wp.float64(0.0))
            pressure = wp.vec2d(wp.float64(0.0))
            if other >= 0 and active[other] != 0:
                a = wp.where(side == 0, other, i)
                b = wp.where(side == 0, i, other)
                face, pressure = fv.interior_contact(
                    mid[a],
                    mid[b],
                    inverse_mid[a],
                    inverse_mid[b],
                    bed[a],
                    bed[b],
                    f.slope[a],
                    f.slope[b],
                    axis,
                    g,
                    dry,
                )
                flux = wp.vec3d(face[0], face[axis + 1], face[2 - axis])
                f.flux[k] = flux
                f.pressure[k] = pressure
                fv.face_signal(band.ctrl, face[3], axis, dx, cfl)
            else:
                fv.solve_face(
                    k,
                    mid,
                    inverse_mid,
                    bed,
                    active,
                    f.slope,
                    f.types,
                    f.stages,
                    f.series,
                    band.ctrl,
                    f.flux,
                    f.pressure,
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
                flux = f.flux[k]
                pressure = f.pressure[k]
            j = slot + (2 * axis + side) * band.cells.shape[0]
            if band.remaining[0] != SUBSTEPS:
                flux += wp.vec3d(band.water[j], band.hu[j], band.hv[j])
                pressure += wp.vec2d(band.left[j], band.right[j])
            band.water[j] = flux[0]
            band.hu[j] = flux[1]
            band.hv[j] = flux[2]
            band.left[j] = pressure[0]
            band.right[j] = pressure[1]


@wp.kernel(enable_backward=False)
def advance(
    band: _Band,
    mid: wp.array(dtype=wp.vec3d),
    inverse: wp.array(dtype=wp.float64),
    x: _Faces,
    y: _Faces,
    nx: int,
    dx: wp.float64,
    g: wp.float64,
    dry: wp.float64,
):
    scale = band.ctrl[2] / dx
    for slot in range(wp.tid(), band.counts[0], band.stride):
        i = band.cells[slot]
        w = i + i / nx
        west = x.flux[w]
        east = x.flux[w + 1]
        south = y.flux[i]
        north = y.flux[i + nx]
        west[1] -= x.pressure[w][1]
        east[1] -= x.pressure[w + 1][0]
        south[2] -= y.pressure[i][1]
        north[2] -= y.pressure[i + nx][0]
        q = band.state[i] + scale * (west - east) + scale * (south - north)
        q[1] -= scale * g * mid[i][0] * x.slope[i][0]
        q[2] -= scale * g * mid[i][0] * y.slope[i][0]
        # Keep an integrated bed force and a gross outflow budget. If a
        # cell needs water received in this trial to fund an outflow,
        # shorten the step before the macro donor limiter changes the
        # fluxes used by the local predictors.
        zero = wp.float64(0.0)
        balance = wp.vec3d(zero, zero, band.state[i][0])
        if band.remaining[0] != SUBSTEPS:
            balance = band.balance[slot]
        balance[0] += mid[i][0] * x.slope[i][0]
        balance[1] += mid[i][0] * y.slope[i][0]
        out = wp.max(zero, east[0]) - wp.min(zero, west[0])
        out += wp.max(zero, north[0]) - wp.min(zero, south[0])
        balance[2] -= scale * out
        band.balance[slot] = balance
        # Reject before dry clipping or the high-Froude compression
        # limiter would be needed. The next trial starts from the old q.
        speed = wp.abs(q[1]) + wp.abs(q[2])
        if (
            balance[2] <= zero
            or q[0] <= dry
            or not wp.isfinite(q)
            or speed * speed > wp.float64(0.64) * g * q[0] * q[0] * q[0]
        ):
            wp.atomic_max(band.ctrl, 7, wp.float64(1.0))
        else:
            band.state[i] = q
            inverse[i] = wp.float64(1.0) / q[0]


@wp.kernel(enable_backward=False)
def next_substep(band: _Band, ctrl: wp.array(dtype=wp.float64)):
    band.remaining[0] -= 1
    # Convert the tightest native predictor or face bound to a macro bound.
    ctrl[17] = wp.min(ctrl[17], wp.float64(_DIVISOR) * band.ctrl[17])
    if band.ctrl[7] != wp.float64(0.0):
        ctrl[17] = wp.min(ctrl[17], wp.float64(0.5) * ctrl[2])
    if ctrl[2] > ctrl[17]:
        band.remaining[0] = 0


@wp.func
def write_mean(band: _Band, f: _Faces, face: int, j: int, weight: wp.float64):
    f.flux[face] = weight * wp.vec3d(band.water[j], band.hu[j], band.hv[j])
    f.pressure[face] = weight * wp.vec2d(band.left[j], band.right[j])


@wp.kernel(enable_backward=False)
def average(
    band: _Band,
    mid: wp.array(dtype=wp.vec3d),
    x: _Faces,
    y: _Faces,
    nx: int,
    ny: int,
    ctrl: wp.array(dtype=wp.float64),
):
    weight = wp.float64(1.0) / wp.float64(_DIVISOR)
    for slot in range(wp.tid(), band.counts[0], band.stride):
        i = band.cells[slot]
        # Restore the source-split starting state, even on a failed substep.
        # Only the common conservative update can commit these transfers.
        start = band.initial[slot]
        band.state[i] = start
        if ctrl[2] > ctrl[17]:
            continue
        # Preserve the mean h_mid * slope_eta in the common Euler kernel.
        mid[i] = start
        force = (weight / start[0]) * band.balance[slot]
        x.slope[i] = wp.vec4d(
            force[0], wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
        )
        y.slope[i] = wp.vec4d(
            force[1], wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
        )
        for side in range(2):
            j = slot + side * band.cells.shape[0]
            w = owned_face(i, side, 0, band.mask, nx, ny)
            if w >= 0:
                write_mean(band, x, w, j, weight)
            s = owned_face(i, side, 1, band.mask, nx, ny)
            if s >= 0:
                write_mean(band, y, s, j + 2 * band.cells.shape[0], weight)


class LocalHancock:
    """Bounded device worklist and reusable explicit substep storage."""

    def __init__(self, solver, pressure):
        device = solver.device
        n = solver.q.size
        capacity = int(solver._active.sum()) // _CAPACITY_DIVISOR
        self.candidate = wp.zeros(1, dtype=wp.int32, device=device)
        self.enabled = wp.zeros_like(self.candidate)
        b = self.band = _Band()
        b.mask = wp.empty(n, dtype=wp.uint8, device=device)
        b.counts = wp.zeros(2, dtype=wp.int32, device=device)
        b.cells = wp.empty(capacity, dtype=wp.int32, device=device)
        b.remaining = wp.zeros_like(self.enabled)
        b.ctrl = wp.zeros(fv.LEGACY_CONTROL_SIZE, dtype=wp.float64, device=device)
        # The explicit band finishes before pressure assembly. Use seven
        # idle fine-grid vectors for the two cell records and the five
        # face components. Each component needs at most 4 * capacity <= n.
        # Pack only the original band centres. Exterior centres stay frozen.
        level = pressure.level
        b.state = solver._start
        b.initial = level.x[: 3 * capacity].reshape((capacity, 3)).view(wp.vec3d)
        b.balance = level.rhs[: 3 * capacity].reshape((capacity, 3)).view(wp.vec3d)
        b.water, b.hu, b.hv = level.east, level.north, level.inverse
        b.left, b.right = pressure.b, pressure.delta
        b.stride = max(1, min(capacity, 32768)) if device.is_cuda else 1
        self.faces = []
        for axis, name in enumerate(("x", "y")):
            f = _Faces()
            f.flux = solver._flux[0][axis]
            f.pressure = solver._fields["pressure_" + name]
            f.slope = solver._slopes[axis]
            f.types = solver._fields["types_" + name]
            f.stages = solver._fields["stages_" + name]
            f.series = solver._samples[axis]
            self.faces.append(f)

    def diagnostics(self):
        b = self.band
        arrays = (
            self.candidate,
            self.enabled,
            b.mask,
            b.counts,
            b.cells,
            b.remaining,
            b.ctrl,
        )
        return {
            "local_capacity_cells": b.cells.size,
            "local_workspace_bytes": sum(a.capacity for a in arrays),
        }

    def select(self, solver, pressure, gain_sq):
        b = self.band

        def build():
            f = solver._fields
            pressure.launch(
                mark_rows,
                pressure.ap,
                pressure.signals,
                pressure.p,
                solver.nx,
                gain_sq,
            )
            pressure.launch(
                pack,
                b,
                pressure.p,
                f["active"],
                f["types_x"],
                f["types_y"],
                solver.nx,
                solver.ny,
                solver.dry_depth,
            )
            pressure.launch(choose, b, self.enabled, pressure.selected, dim=1)

        wp.capture_if(self.candidate, on_true=build)

    def enqueue(self, solver, pressure):
        b = self.band
        f = solver._fields
        mid = solver._predicted
        nx, ny, dx = solver.nx, solver.ny, solver._dx
        g, dry, cfl = solver.gravity, solver.dry_depth, solver.cfl

        def substep():
            pressure.launch(
                predict,
                b,
                mid,
                solver._inverse,
                f["theta"],
                solver._predictor_fallback,
                solver._shock_flags,
                f["bed"],
                f["active"],
                *self.faces,
                solver._metrics,
                nx,
                ny,
                dx,
                g,
                dry,
                cfl,
                dim=b.stride,
            )
            pressure.launch(
                faces,
                b,
                mid,
                f["theta"],
                f["bed"],
                f["active"],
                *self.faces,
                nx,
                ny,
                dx,
                g,
                dry,
                cfl,
                solver._stage_momentum_mode,
                solver._metrics,
                dim=2 * b.stride,
            )
            pressure.launch(
                advance,
                b,
                mid,
                solver._inverse,
                *self.faces,
                nx,
                dx,
                g,
                dry,
                dim=b.stride,
            )
            pressure.launch(next_substep, b, solver.ctrl, dim=1)

        pressure.launch(begin, b, solver.ctrl, dim=1)
        wp.capture_while(b.remaining, while_body=substep)
        pressure.launch(
            average,
            b,
            mid,
            *self.faces,
            nx,
            ny,
            solver.ctrl,
            dim=b.stride,
        )
