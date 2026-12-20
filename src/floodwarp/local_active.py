"""Device work lists for single-stage local Hancock water steps."""

import warp as wp

from .leaf_transport import Connections, reduction_size
from .local_fv1 import Cells, Faces, _begin
from .local_fv2 import Reconstruction, _propose

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _seed(c: Cells, live: wp.array(dtype=wp.int32)):
    i = wp.tid()
    q = c.q[i]
    # Include arbitrarily thin films and any initial momentum on dry land.
    z = wp.float64(0.0)
    live[i] = 2 * int(q[0] != z or q[1] != z or q[2] != z or c.rain[i] != z)


@wp.kernel
def _exterior(f: Faces, interior: int, live: wp.array(dtype=wp.int32)):
    k = interior + wp.tid()
    if f.kind[k] == 3 or f.kind[k] == 4:  # Stage and discharge can wet a dry cell.
        wp.atomic_max(live, wp.max(f.conn.left[k], f.conn.right[k]), 2)


@wp.kernel
def _grow(
    conn: Connections,
    live: wp.array(dtype=wp.int32),
    target: wp.array(dtype=wp.int32),
    c: Cells,
    predict: int,
):
    i = wp.tid()
    active = live[i]
    if active == 0:
        for p in range(conn.offsets[i], conn.offsets[i + 1]):
            e = conn.edges[p]
            k = wp.abs(e) - 1
            j = wp.where(e > 0, conn.right[k], conn.left[k])
            if live[j] != 0:
                active = 1
                if predict == 0:
                    break
                # Include likely receivers on the first pass. The extra
                # 10% only avoids retries. Face fluxes decide acceptance.
                if c.bed[i] - c.bed[j] <= wp.float64(1.1) * c.q[j][0]:
                    active = 2
                    break
    target[i] = active


@wp.kernel
def _pack_cells(
    live: wp.array(dtype=wp.int32),
    ids: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    guarded: int,
    base: wp.array(dtype=wp.vec3d),
    geom: Reconstruction,
    c: Cells,
):
    i = wp.tid()
    if live[i] != 0:
        if guarded == 0 or live[i] == 2:
            ids[wp.atomic_add(counts, 0, 1)] = i
            if guarded != 0 and geom.neighbours[i][0] < 0:
                wp.atomic_max(counts, 3, 1)
        else:
            wp.atomic_add(counts, 2, 1)
            # These cells have exactly zero state and no wetting sources.
            # Clear the stencil once, even after a wet or rejected step.
            # Match the wide update's positive zero on dry cells, including
            # any initial -0.0 in momentum. The interval backup covers q.
            c.q[i] = wp.vec3d(wp.float64(0.0))
            base[i] = wp.vec3d(wp.float64(0.0))
            geom.trace[i] = wp.vec3d(wp.float64(0.0))
            geom.primitive[i] = wp.vec4d(wp.float64(0.0))
            geom.sx[i] = wp.vec4d(wp.float64(0.0))
            geom.sy[i] = wp.vec4d(wp.float64(0.0))
            # A zero mass flux uses the left donor's factor for momentum.
            # A skipped dry donor has zero outflow and hence factor one.
            c.theta[i] = wp.float64(1.0)


@wp.kernel
def _pack_faces(
    f: Faces,
    core: wp.array(dtype=wp.int32),
    ids: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    max_cells: int,
    guarded: int,
):
    # The cell pass has finished. A full pass will overwrite every
    # face, so avoid all of the face-list atomics for a wet floodplain.
    if counts[0] == 0 or counts[0] + counts[2] > max_cells:
        return
    k = wp.tid()
    i, j = f.conn.left[k], f.conn.right[k]
    if (i >= 0 and core[i] > guarded) or (j >= 0 and core[j] > guarded):
        ids[wp.atomic_add(counts, 1, 1)] = k
    elif guarded == 0:
        # The outer dry ring still gathers every incident face. Clear old
        # values once, including any from an earlier dense or failed step.
        f.flux[k] = wp.vec3d(wp.float64(0.0))
        f.pressure[k] = wp.vec2d(wp.float64(0.0))


class ActiveLeaves:
    """Keep original IDs, incidence order and face geometry on both devices.

    Both schedules count two rings for the switch decision. The guarded
    schedule advances only the seeds and likely receivers (mask 2).
    Other stencil members (mask 1) stay dry. Any mass flux across this
    cut cancels the trial. The wide schedule then advances both rings
    and rebuilds after a step wets the outer ring.
    """

    def __init__(self, model):
        n, m = model.graph.n, model.faces.axis.size

        def empty(length):
            return wp.empty(length, dtype=wp.int32, device=model.device)

        self.cells, self.faces = empty(n), empty(m)
        self.core, self.live, self.counts = empty(n), empty(n), empty(4)
        self.guarded = self.regular = False
        self.graph = self.graph_key = None
        model._geometry.primitive = wp.empty(n, dtype=wp.vec4d, device=model.device)

    def pack(self, model, max_cells, guarded):
        g, f = model.graph, model.faces
        n, m = g.n, f.axis.size

        def launch(kernel, size, *args):
            if size:
                wp.launch(kernel, dim=size, device=model.device, inputs=args)

        self.counts.zero_()
        launch(_seed, n, model.cells, self.live)
        launch(_exterior, m - g.m, f, g.m, self.live)
        # One ring for modest front motion without rebuilding, another to
        # receive water and signal when the subsequent step needs more room.
        launch(_grow, n, g.conn, self.live, self.core, model.cells, int(guarded))
        launch(_grow, n, g.conn, self.core, self.live, model.cells, 0)
        launch(
            _pack_cells,
            n,
            self.live,
            self.cells,
            self.counts,
            int(guarded),
            model._base,
            model._geometry,
            model.cells,
        )
        launch(
            _pack_faces,
            m,
            f,
            self.core,
            self.faces,
            self.counts,
            max_cells,
            int(guarded),
        )
        nc, nf, skipped, irregular = map(int, self.counts.numpy())
        footprint = nc + skipped
        self.guarded = self.regular = False
        if not nc or not nf or footprint > max_cells:
            return footprint, None
        self.guarded = guarded
        self.regular = guarded and not irregular
        if guarded:
            # Subsequent proposals are computed by the previous update.
            size, lanes = reduction_size(nc, model.device)
            launch(_begin, 1, model.ctrl, model.maximum_dt)
            wp.launch(
                _propose,
                dim=size,
                block_dim=lanes,
                device=model.device,
                inputs=[
                    model.cells,
                    model._geometry.width,
                    model.ctrl,
                    model.gravity,
                    model.cfl,
                    model.dry_depth,
                    lanes,
                    self.cells[:nc],
                    nc,
                ],
            )
        return footprint, (self.cells[:nc], self.faces[:nf], self.core)

    def captured_explicit(self, model, packed, empty):
        # IDs are written into the same arrays on every build. A new
        # graph is only needed if dimensions or captured scalars change.
        shape = (0, 0) if empty else None
        if packed is not None:
            shape = (packed[0].size, packed[1].size)
        key = (
            shape,
            self.guarded,
            self.regular,
            model.maximum_dt,
            model.minimum_dt,
            model.gravity,
            model.cfl,
            model.dry_depth,
            model._rule,
        )
        if self.graph is None or key != self.graph_key:
            with wp.ScopedCapture(device=model.device) as capture:
                model._enqueue(packed, explicit=True, empty=empty, guarded=self.guarded)
            self.graph = capture.graph
            self.graph_key = key
        return lambda: wp.capture_launch(self.graph)

    def explicit(self, model, packed, empty):
        """Replay explicit Hancock on the current IDs, bypassing PCG."""
        if model.device.is_cuda:
            return self.captured_explicit(model, packed, empty)
        commands = []
        model._enqueue(
            packed, commands, explicit=True, empty=empty, guarded=self.guarded
        )

        def replay():
            for command in commands:
                command.launch()

        return replay


class ActiveSchedule:
    """Choose a schedule only at committed common times in one water call."""

    def __init__(self, model):
        self.model = model
        self.packs = 0
        self.trim_at = None
        self.modes = []

    def __call__(self, steps, elapsed):
        s = self.model
        n = s.grid.n
        # At a new forcing interval start from the current fields alone.
        # Within an interval allow a gap between expansion and recession.
        limit = (n - 1) // 2
        if s.auto_switch:
            receding = self.modes and self.modes[-1]["mode"] == "implicit"
            limit = n // (10 if receding else 8)
        if s.auto_switch and s._rain_everywhere:
            count, packed = n, None
        else:
            # An escaping flux needs both rings. Scheduled trims and
            # returns from implicit can try the narrow list again.
            guarded = (
                not self.modes
                or self.modes[-1]["mode"] == "implicit"
                or steps == self.trim_at
            )
            count, packed = s._active.pack(s, limit, guarded)
            self.packs += 1

        empty = s.auto_switch and count == 0
        if s.auto_switch and count > limit:
            mode = "implicit"
        else:
            mode = "compact" if packed is not None or empty else "explicit"
        if not self.modes or self.modes[-1]["mode"] != mode:
            self.modes.append(
                {"mode": mode, "step": steps, "elapsed_s": elapsed, "list_cells": count}
            )
        self.cells, self.faces = n, s.faces.axis.size
        if empty:
            self.cells = self.faces = 0
        elif packed is not None:
            self.cells, self.faces = packed[0].size, packed[1].size
        if mode != "implicit":
            # A moving front resets the timer on each outer-ring signal.
            # Once it settles, try the guarded path again. Also trim large
            # receding lists even when no water has reached the outer ring.
            trim = (packed is not None and not s._active.guarded) or (
                s.auto_switch and count > n // 10
            )
            self.trim_at = steps + 128 if trim else None
            return s._active.explicit(s, packed, empty), self.trim_at

        # With rain everywhere the list cannot shrink until forcing changes.
        # Otherwise poll once per CUDA batch, never inside a subcycle.
        review = None if s._rain_everywhere else steps + 32
        sub = s._subcycle
        return (sub.schedule(s) if sub is not None else s._full_schedule()), review

    def report(self):
        stats = {
            "packs": self.packs,
            "active_cells": self.cells,
            "active_faces": self.faces,
        }
        if self.model.auto_switch:
            stats["schedules"] = self.modes
        return stats
