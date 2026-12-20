# SPDX-License-Identifier: AGPL-3.0-only
"""Semi-implicit gravity for conservative, locally refined Hancock steps."""

import numpy as np
import warp as wp

from . import local_fv2 as fv
from ._leaf_pressure import LeafPressure, Level, action, diagonal
from ._surface_pressure import FAILED, STEP_ITERS, TOTAL_ITERS, WORST_RATIO_SQ
from .leaf_transport import reduction_size
from .local_fv1 import Cells, Faces
from .local_fv2 import Reconstruction

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _propose(
    c: Cells,
    geom: Reconstruction,
    row: wp.array(dtype=wp.int32),
    ctrl: wp.array(dtype=wp.float64),
    gravity: wp.float64,
    cfl: wp.float64,
    dry: wp.float64,
    lanes: int,
    ids: wp.array(dtype=wp.int32),
    count: int,
):
    if ctrl[0] >= ctrl[1] or ctrl[4] != wp.float64(0.0):
        return
    tid = wp.tid()
    limit = wp.float64(1.0e300)
    if tid < count:
        i = fv._index(ids, tid)
        q = c.q[i]
        if q[0] > dry:
            u, v = wp.abs(q[1]) / q[0], wp.abs(q[2]) / q[0]
            wave = wp.sqrt(gravity * q[0])
            dx, dy = geom.width[i][0], geom.width[i][1]
            rate = wp.max((u + wave) / dx, (v + wave) / dy)
            limit = wp.float64(0.45) * cfl / rate
            # Retain the advective bound and cap the gravity Courant
            # number at 1.43*cfl. Face checks can still shorten the step.
            if row[i] >= 0:
                limit = cfl / wp.max(u / dx + v / dy, rate / wp.float64(1.43))
    if lanes > 1:
        limit = wp.tile_min(wp.tile(limit))[0]
    if tid % lanes == 0:
        wp.atomic_min(ctrl, 2, limit)


@wp.func
def _predict(
    k: int,
    e: int,
    c: Cells,
    f: Faces,
    geom: Reconstruction,
    base: wp.array(dtype=wp.vec3d),
    weight: wp.array(dtype=wp.float64),
    dt: wp.float64,
    g: wp.float64,
    dry: wp.float64,
):
    a, b = f.conn.left[k], f.conn.right[k]
    axis = f.axis[k]
    half = wp.float64(0.5)
    zero = wp.float64(0.0)
    dz = c.bed[b] - c.bed[a]
    ha, hb = base[a][0], base[b][0]
    jump = (hb - ha) + dz
    # Compare surfaces at the same transverse coordinate on a split side.
    dr = geom.offset[k]
    sa, sb = (
        wp.where(axis == 0, geom.sx[a], geom.sy[a]),
        wp.where(axis == 0, geom.sx[b], geom.sy[b]),
    )
    ta, tb = (
        wp.where(axis == 0, geom.sy[a], geom.sx[a]),
        wp.where(axis == 0, geom.sy[b], geom.sx[b]),
    )
    jump += dr[3 - axis] * tb[0] - dr[1 - axis] * ta[0]
    cut = wp.min(ha - wp.max(dz, zero), hb + wp.min(dz, zero))
    weight[e] = zero
    if cut <= dry or wp.abs(jump) > wp.float64(0.3) * cut:
        return False
    # Keep supercritical flow and wet/dry fronts on contact-HLL.
    if wp.abs(base[a][1 + axis]) > ha * wp.sqrt(g * ha) or wp.abs(
        base[b][1 + axis]
    ) > hb * wp.sqrt(g * hb):
        return False
    wa, wb = geom.width[a][axis], geom.width[b][axis]
    signal = wp.sqrt(g * wp.max(ha, hb)) + wp.max(
        wp.abs(base[a][1 + axis] / ha), wp.abs(base[b][1 + axis] / hb)
    )
    if dt * signal < wp.float64(0.32) * wp.min(wa, wb):
        return False
    qa, qb = geom.trace[a], geom.trace[b]
    # Undo the two explicit pressure kicks and apply one shared kick at
    # the subface. Hydrostatic cutting keeps a deep bank from driving
    # flow through the exposed wall below its higher neighbour.
    depth = half * (ha + hb - wp.abs(dz))
    tau = half * dt
    ua = (qa[1 + axis] + tau * g * ha * sa[0] / wa) / qa[0]
    ub = (qb[1 + axis] + tau * g * hb * sb[0] / wb) / qb[0]
    dl, dh = (
        dr[0] * geom.sx[a] + dr[1] * geom.sy[a],
        dr[2] * geom.sx[b] + dr[3] * geom.sy[b],
    )
    ua += (wp.float64(1.0) - (dl[0] - dl[1]) / qa[0]) * dl[2 + axis]
    ub += (wp.float64(1.0) - (dh[0] - dh[1]) / qb[0]) * dh[2 + axis]
    speed = (wb * ua + wa * ub) / (wa + wb)
    residual = jump - half * (sa[0] + sb[0])
    scale = tau * g * depth / (half * (wa + wb))
    # Damp the unresolved normal jump, bounding the explicit part of
    # the dissipation even when the gravity Courant number exceeds one.
    nu = wp.min(wp.sqrt(g * depth), wp.float64(0.36) * wp.min(wa, wb) / dt)
    value = speed * depth - half * wp.max(nu, wp.abs(speed)) * residual - scale * jump
    weight[e] = scale * tau * f.geometry[k][0]
    f.flux[k] = wp.vec3d(
        value, -half * wp.max(zero, nu - wp.abs(speed)) * depth * (ub - ua), zero
    )
    f.pressure[k] = wp.vec2d(jump, depth)
    return True


@wp.kernel
def _faces(
    c: Cells,
    f: Faces,
    geom: Reconstruction,
    base: wp.array(dtype=wp.vec3d),
    edge: wp.array(dtype=wp.int32),
    row: wp.array(dtype=wp.int32),
    weight: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    g: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
    lanes: int,
    ids: wp.array(dtype=wp.int32),
    count: int,
):
    dt = ctrl[2]
    if dt <= wp.float64(0.0):
        return
    tid = wp.tid()
    limit = wp.float64(1.0e300)
    if tid < count:
        k = fv._index(ids, tid)
        e = edge[k]
        implicit = False
        if e >= 0:
            implicit = _predict(k, e, c, f, geom, base, weight, dt, g, dry)
        if not implicit:
            limit = fv._face(c, f, geom, k, g, dry, cfl)
            if f.kind[k] != 0:
                i = wp.max(f.conn.left[k], f.conn.right[k])
                h = base[i][0]
                if row[i] >= 0 and h > dry:
                    # A wall has no mass transfer. At a subcritical
                    # discharge/rating boundary retain the characteristic
                    # closure and cap its Courant number at 1.5*cfl.
                    critical = h * wp.sqrt(g * h)
                    if f.kind[k] == 1:
                        limit = wp.float64(1.0e300)
                    elif (
                        f.kind[k] >= 4
                        and wp.abs(f.flux[k][0]) < critical
                        and wp.abs(base[i][1 + f.axis[k]]) < critical
                    ):
                        limit *= wp.float64(3.0)
    if lanes > 1:
        limit = wp.tile_min(wp.tile(limit))[0]
    if tid % lanes == 0:
        wp.atomic_min(ctrl, 6, limit)


@wp.kernel
def _system(
    f: Faces,
    ids: wp.array(dtype=wp.int32),
    level: Level,
    b: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
):
    j = wp.tid()
    i = ids[j]
    rhs = wp.float64(0.0)
    if ctrl[2] > wp.float64(0.0):
        d = diagonal(j, level)
        level.inverse[j] = wp.float64(1.0) / d
        # Isolated rows cannot feed an implicit correction. Eliminate
        # them exactly so an all-explicit step skips PCG altogether.
        if d == level.area[j]:
            b[j] = wp.float64(0.0)
            level.rhs[j] = wp.float64(0.0)
            delta[j] = wp.float64(0.0)
            return
        for p in range(f.conn.offsets[i], f.conn.offsets[i + 1]):
            edge = f.conn.edges[p]
            k = wp.abs(edge) - 1
            value = f.flux[k][0] * f.geometry[k][0]
            rhs += wp.where(edge > 0, -value, value)
    b[j] = ctrl[2] * rhs
    level.rhs[j] = ctrl[2] * rhs
    delta[j] = wp.float64(0.0)


@wp.kernel
def _residual(
    level: Level,
    b: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
):
    if ctrl[2] > wp.float64(0.0):
        i = wp.tid()
        level.rhs[i] = b[i] - action(i, level, delta)


@wp.kernel
def _validate(
    stats: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    solves: wp.array(dtype=wp.int32),
):
    if stats[STEP_ITERS] > wp.float64(0.0):
        solves[0] += 1
    if stats[FAILED] != wp.float64(0.0):
        ctrl[4] = wp.float64(3.0)
        ctrl[2] = wp.float64(0.0)


@wp.kernel
def _correct(
    f: Faces,
    geom: Reconstruction,
    faces: wp.array(dtype=wp.int32),
    row: wp.array(dtype=wp.int32),
    weight: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64),
    g: wp.float64,
):
    e = wp.tid()
    dt = ctrl[2]
    zero, half = wp.float64(0.0), wp.float64(0.5)
    if dt <= zero or weight[e] == zero:
        return
    k = faces[e]
    axis = f.axis[k]
    a, b = f.conn.left[k], f.conn.right[k]
    da, db = delta[row[a]], delta[row[b]]
    water = f.flux[k][0] - weight[e] * (db - da) / (dt * f.geometry[k][0])
    dr = geom.offset[k]
    i = wp.where(water >= zero, a, b)
    r = wp.where(water >= zero, 0, 2)
    slope = dr[r] * geom.sx[i] + dr[r + 1] * geom.sy[i]
    q = geom.trace[i]
    u, v = q[1] / q[0] + slope[2], q[2] / q[0] + slope[3]
    flux = wp.vec3d(water, water * u, water * v)
    wa, wb = geom.width[a][axis], geom.width[b][axis]
    jump = f.pressure[k][0] + half * (db - da)
    depth = wp.max(zero, f.pressure[k][1] + wp.float64(0.25) * (da + db))
    force = g * depth * jump / (wa + wb)
    flux[1 + axis] += f.flux[k][1]
    # Allocate the pressure force in proportion to the two half-widths.
    # After division by area, both receive the same acceleration on a
    # linear surface. Each split contribution is weighted by its span.
    f.pressure[k] = wp.vec2d(-wa * force, wb * force)
    f.flux[k] = flux


class LocalPressure(LeafPressure):
    def __init__(self, model, mask, preconditioner):
        super().__init__(model.grid, mask, model.device, preconditioner)
        edge = np.full(model.faces.axis.size, -1, np.int32)
        edge[self.face_ids] = np.arange(self.mg.faces.size)
        self.edge = wp.array(edge, dtype=wp.int32, device=model.device)
        self.solves = wp.zeros(1, dtype=wp.int32, device=model.device)

    def propose(self, s, ctrl, ids, n):
        size, lanes = reduction_size(n, s.device)
        self.launch(
            _propose,
            s.cells,
            s._geometry,
            self.mg.row,
            ctrl,
            s.gravity,
            s.cfl,
            s.dry_depth,
            lanes,
            ids,
            n,
            dim=size,
            block_dim=lanes,
        )

    def project(self, s, ctrl, faces, nf):
        c, f, geom, base = s.cells, s.faces, s._geometry, s._base
        g, dry = s.gravity, s.dry_depth
        size, lanes = reduction_size(nf, s.device)
        self.launch(
            _faces,
            c,
            f,
            geom,
            base,
            self.edge,
            self.mg.row,
            self.level.weight,
            ctrl,
            g,
            dry,
            s.cfl,
            lanes,
            faces,
            nf,
            dim=size,
            block_dim=lanes,
        )
        self.launch(fv._check, ctrl, 1, dim=1)
        self.launch(_system, f, self.mg.ids, self.level, self.b, self.delta, ctrl)
        self.check(0)
        wp.capture_if(self.again, on_true=self.pcg)
        self.launch(_residual, self.level, self.b, self.delta, ctrl)
        self.check(3)
        self.launch(_validate, self.stats, ctrl, self.solves, dim=1)
        self.launch(
            _correct,
            f,
            geom,
            self.mg.faces,
            self.mg.row,
            self.level.weight,
            self.delta,
            ctrl,
            g,
            dim=self.mg.faces.size,
        )

    def report(self):
        stats = self.stats.numpy()
        return {
            "pressure_rows": self.count,
            "pressure_levels": len(self.mg.levels),
            "pressure_solves": int(self.solves.numpy()[0]),
            "pressure_iterations": int(stats[TOTAL_ITERS]),
            "pressure_max_residual_ratio": float(np.sqrt(stats[WORST_RATIO_SQ])),
        }
