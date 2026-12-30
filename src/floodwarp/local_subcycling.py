# SPDX-License-Identifier: AGPL-3.0-only
"""Conservative two-rate Hancock on a static subset of local grid cells.

The small-step side owns shared faces. Its neighbouring coarse states are
predicted at the large-step midpoint. The coarse update gathers the time
integrals of the accepted mass flux, momentum flux and bed corrections.
"""

import numpy as np
import warp as wp

from . import local_fv2 as fv
from .leaf_transport import reduction_size
from .local_fv1 import Cells, Faces, _begin, _draining, _finish, _open_step

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.struct
class _Interface:
    # Only the slow endpoints need an additional gross donor budget.
    cells: wp.array(dtype=wp.int32)
    faces: wp.array(dtype=wp.int32)
    fast: wp.array(dtype=wp.int32)
    slow_width: wp.array(dtype=wp.float64)
    crossing: wp.array(dtype=wp.int32)
    available: wp.array(dtype=wp.float64)
    flux: wp.array(dtype=wp.vec3d)
    pressure: wp.array(dtype=wp.vec2d)


@wp.kernel
def _interface_limit(
    interface: _Interface,
    f: Faces,
    c: Cells,
    ctrl: wp.array(dtype=wp.float64),
    target: int,
    gravity: wp.float64,
    dry: wp.float64,
    cfl: wp.float64,
):
    # The coarse neighbour must resolve a wave arriving from the fast
    # side, even if the floodplain itself was completely dry at t=0.
    slot = wp.tid()
    k = interface.faces[slot]
    i = interface.fast[slot]
    q = c.q[i]
    if q[0] > dry:
        wave = wp.sqrt(gravity * q[0])
        j = f.conn.left[k] + f.conn.right[k] - i
        if c.q[j][0] <= dry:
            wave *= wp.float64(2.0)
        signal = wave + wp.abs(q[1 + f.axis[k]]) / q[0]
        wp.atomic_min(ctrl, target, cfl * interface.slow_width[slot] / signal)


@wp.kernel
def _transaction(
    c: Cells,
    cells: wp.array(dtype=wp.int32),
    q: wp.array(dtype=wp.vec3d),
    totals: wp.array(dtype=wp.vec4d),
    ctrl: wp.array(dtype=wp.float64),
    save: int,
):
    slot = wp.tid()
    i = cells[slot]
    if save != 0:
        q[slot] = c.q[i]
        totals[slot] = c.totals[i]
    elif ctrl[2] <= wp.float64(0.0):
        c.q[i] = q[slot]
        c.totals[i] = totals[slot]


@wp.kernel
def _clear(interface: _Interface, f: Faces):
    i = wp.tid()
    interface.flux[i] = wp.vec3d(wp.float64(0.0))
    interface.pressure[i] = wp.vec2d(wp.float64(0.0))
    f.flux[interface.faces[i]] = wp.vec3d(wp.float64(0.0))


@wp.kernel
def _reserve(
    interface: _Interface,
    f: Faces,
    c: Cells,
    base: wp.array(dtype=wp.vec3d),
    ctrl: wp.array(dtype=wp.float64),
):
    if ctrl[2] <= wp.float64(0.0):
        return
    slot = wp.tid()
    i = interface.cells[slot]
    volume = base[i][0] * c.area[i]
    for p in range(f.conn.offsets[i], f.conn.offsets[i + 1]):
        e = f.conn.edges[p]
        k = wp.abs(e) - 1
        rate = f.flux[k][0] * f.geometry[k][0]
        volume -= ctrl[2] * wp.max(wp.float64(0.0), wp.where(e > 0, rate, -rate))
    interface.available[slot] = wp.max(wp.float64(0.0), volume)


@wp.kernel
def _limit(interface: _Interface, f: Faces, c: Cells, ctrl: wp.array(dtype=wp.float64)):
    dt = ctrl[2]
    zero = wp.float64(0.0)
    if dt <= zero:
        return
    slot = wp.tid()
    i = interface.cells[slot]
    volume = wp.float64(0.0)
    for p in range(f.conn.offsets[i], f.conn.offsets[i + 1]):
        e = f.conn.edges[p]
        k = wp.abs(e) - 1
        if interface.crossing[k] != 0:
            rate = f.flux[k][0] * f.geometry[k][0]
            volume += dt * wp.max(zero, wp.where(e > 0, rate, -rate))
    available = interface.available[slot]
    theta = wp.float64(1.0)
    if volume > available:
        theta = available / volume
        wp.atomic_max(ctrl, 10, wp.float64(1.0))
    interface.available[slot] = wp.max(zero, available - volume)
    c.theta[i] = theta


@wp.kernel
def _accumulate(interface: _Interface, f: Faces, ctrl: wp.array(dtype=wp.float64)):
    dt = ctrl[2]
    if dt > wp.float64(0.0):
        i = wp.tid()
        k = interface.faces[i]
        interface.flux[i] = interface.flux[i] + dt * f.flux[k]
        interface.pressure[i] = interface.pressure[i] + dt * f.pressure[k]


@wp.kernel
def _mean(interface: _Interface, f: Faces, ctrl: wp.array(dtype=wp.float64)):
    dt = ctrl[2]
    if dt > wp.float64(0.0):
        i = wp.tid()
        k = interface.faces[i]
        f.flux[k] = interface.flux[i] / dt
        f.pressure[k] = interface.pressure[i] / dt


@wp.kernel
def _open_predicted(inner: wp.array(dtype=wp.float64), maximum: wp.float64):
    # Compare the untruncated cell bound to the previous accepted face
    # signal. A retry already has a smaller bound from its failed trial.
    inner[11] = inner[6]
    _open_step(inner, maximum)
    if inner[2] > wp.float64(0.0) and inner[7] == wp.float64(0.0):
        inner[2] = maximum


@wp.kernel
def _cap_predicted(inner: wp.array(dtype=wp.float64), maximum: wp.float64):
    if inner[7] == wp.float64(0.0):
        cap = inner[2]
        if inner[11] > wp.float64(0.0) and cap > inner[11]:
            cap = wp.float64(0.95) * inner[11]
        remaining = (inner[1] - inner[0]) + inner[5]
        inner[2] = wp.min(wp.min(cap, maximum), remaining)


@wp.kernel
def _start_clock(
    outer: wp.array(dtype=wp.float64),
    inner: wp.array(dtype=wp.float64),
    again: wp.array(dtype=wp.int32),
    steps: wp.array(dtype=wp.float64),
):
    for j in range(11):
        inner[j] = wp.float64(0.0)
    inner[1] = outer[2]
    inner[6] = steps[2]
    again[0] = int(outer[2] > wp.float64(0.0))


@wp.kernel
def _next(
    outer: wp.array(dtype=wp.float64),
    inner: wp.array(dtype=wp.float64),
    again: wp.array(dtype=wp.int32),
    steps: wp.array(dtype=wp.float64),
):
    if inner[7] > wp.float64(0.0):
        steps[1] += wp.float64(1.0)
    if inner[4] != wp.float64(0.0):
        outer[4] = inner[4]
        outer[2] = wp.float64(0.0)
        again[0] = 0
    elif outer[2] > outer[6]:
        again[0] = 0
    elif inner[0] >= inner[1]:
        # Only a complete, accepted outer transaction can publish a
        # new face bound. An interface retry keeps the previous value.
        steps[0] = steps[0] + inner[3]
        steps[2] = inner[6]
        again[0] = 0


class Subcycle:
    def __init__(self, s, fast):
        n, device = s.grid.n, s.device
        if fast.dtype != bool or fast.shape != (n,) or not fast.any() or fast.all():
            raise ValueError(
                "subcycle_mask must be a boolean selection of some but not all cells"
            )

        def indices(mask):
            return wp.array(np.flatnonzero(mask), dtype=wp.int32, device=device)

        a, b = s.faces.conn.left.numpy(), s.faces.conn.right.numpy()
        owned = ((a >= 0) & fast[a]) | ((b >= 0) & fast[b])
        crossing = owned & (a >= 0) & (b >= 0) & (fast[a] != fast[b])
        if not crossing.any():
            raise ValueError(
                "subcycle_mask must share at least one face with the rest of the mesh"
            )
        endpoints = np.zeros(n, bool)
        endpoints[a[crossing]] = endpoints[b[crossing]] = True
        self.cells, self.faces = indices(fast), indices(owned)
        self.slow, self.outer = indices(~fast), indices(~owned)
        self.halo = indices(~fast | endpoints)
        interface = self.interface = _Interface()
        interface.cells, interface.faces = indices(endpoints & ~fast), indices(crossing)
        left, right = a[crossing], b[crossing]
        owner = np.where(fast[left], left, right)
        axis = s.grid.axis[crossing[: s.graph.m]]
        width = s.grid.widths[left + right - owner, axis]
        interface.fast = wp.array(owner, dtype=wp.int32, device=device)
        interface.slow_width = wp.array(width, dtype=wp.float64, device=device)
        interface.crossing = wp.array(
            crossing.astype(np.int32), dtype=wp.int32, device=device
        )
        interface.available = wp.empty(
            interface.cells.size, dtype=wp.float64, device=device
        )
        interface.flux = wp.empty(interface.faces.size, dtype=wp.vec3d, device=device)
        interface.pressure = wp.empty(
            interface.faces.size, dtype=wp.vec2d, device=device
        )
        self.ctrl = wp.zeros(12, dtype=wp.float64, device=device)
        # Accepted inner steps, rejected trials, last accepted face bound.
        self.steps = wp.zeros(3, dtype=wp.float64, device=device)
        self.again = wp.zeros(1, dtype=wp.int32, device=device)
        self.q = wp.empty(self.cells.size, dtype=wp.vec3d, device=device)
        self.totals = wp.empty(self.cells.size, dtype=wp.vec4d, device=device)
        self.graph = None

    def limit(self, s):
        wp.launch(
            _limit,
            dim=self.interface.cells.size,
            device=s.device,
            inputs=[self.interface, s.faces, s.cells, self.ctrl],
        )

    def accumulate(self, s):
        wp.launch(
            _accumulate,
            dim=self.interface.faces.size,
            device=s.device,
            inputs=[self.interface, s.faces, self.ctrl],
        )

    def schedule(self, s):
        if not s.device.is_cuda:
            def run():
                self.enqueue(s)
            return run
        if self.graph is None:
            wp.load_module(module=__name__, device=s.device)
            with wp.ScopedCapture(device=s.device) as capture:
                self.enqueue(s)
            self.graph = capture.graph
        def replay():
            wp.capture_launch(self.graph)
        return replay

    def enqueue(self, s):
        def launch(kernel, n, *args, block_dim=256):
            if n:
                wp.launch(
                    kernel, dim=n, inputs=args, device=s.device, block_dim=block_dim
                )

        ctrl, c, f, geom = s.ctrl, s.cells, s.faces, s._geometry
        g, dry, base = s.gravity, s.dry_depth, s._base
        slow, outer, interface = self.slow, self.outer, self.interface
        launch(_begin, 1, ctrl, s.maximum_dt)
        size, lanes = reduction_size(slow.size, s.device)
        launch(
            fv._propose,
            size,
            c,
            geom.width,
            ctrl,
            g,
            s.cfl,
            dry,
            lanes,
            slow,
            slow.size,
            block_dim=lanes,
        )
        launch(
            _interface_limit,
            interface.faces.size,
            interface,
            f,
            c,
            ctrl,
            2,
            g,
            dry,
            0.45 * s.cfl,
        )
        launch(fv._start, self.halo.size, c, base, ctrl, g, dry, self.halo, geom.primitive, 0)
        launch(
            fv._reconstruct,
            slow.size,
            s.graph.conn,
            f.axis,
            geom,
            c.bed,
            base,
            ctrl,
            g,
            dry,
            s._rule,
            1,
            slow,
        )
        size, lanes = reduction_size(outer.size, s.device)
        launch(
            fv._riemann,
            size,
            c,
            f,
            geom,
            ctrl,
            g,
            dry,
            s.cfl,
            lanes,
            outer,
            outer.size,
            s._all_ids,
            block_dim=lanes,
        )
        launch(fv._check, 1, ctrl, 0)
        launch(_clear, interface.faces.size, interface, f)
        launch(_draining, slow.size, c, f, ctrl, base, slow)
        launch(fv._accept, outer.size, c, f, ctrl, 0, f.volume, outer)
        launch(_reserve, interface.cells.size, interface, f, c, base, ctrl)

        def step():
            s._enqueue((self.cells, self.faces, s._all_ids), subcycle=self)
            launch(
                _interface_limit,
                interface.faces.size,
                interface,
                f,
                c,
                ctrl,
                6,
                g,
                dry,
                0.5 * s.cfl,
            )
            launch(_next, 1, ctrl, self.ctrl, self.again, self.steps)

        # A front can reach a previously dry interface mid-interval.
        # Retry from the pre-subcycle state if its signal is too fast.
        launch(
            _transaction, self.cells.size, c, self.cells, self.q, self.totals, ctrl, 1
        )
        launch(_start_clock, 1, ctrl, self.ctrl, self.again, self.steps)
        wp.capture_while(self.again, while_body=step)
        launch(fv._check, 1, ctrl, 1)
        launch(
            _transaction, self.cells.size, c, self.cells, self.q, self.totals, ctrl, 0
        )
        launch(_mean, interface.faces.size, interface, f, ctrl)
        launch(
            fv._advance,
            slow.size,
            c,
            f,
            base,
            base,
            ctrl,
            s.graph.m,
            0,
            g,
            dry,
            slow,
            s._all_ids,
            geom.width,
            s.cfl,
            0,
        )
        launch(_finish, 1, ctrl, s.minimum_dt)
