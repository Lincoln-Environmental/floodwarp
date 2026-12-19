"""Device work lists for single-stage local Hancock water steps."""

import warp as wp

from .leaf_transport import Connections
from .local_fv1 import Cells, Faces

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _seed(c: Cells, live: wp.array(dtype=wp.int32)):
    i = wp.tid()
    q = c.q[i]
    # Include arbitrarily thin films and any initial momentum on dry land.
    z = wp.float64(0.0)
    live[i] = int(q[0] != z or q[1] != z or q[2] != z or c.rain[i] != z)


@wp.kernel
def _exterior(f: Faces, interior: int, live: wp.array(dtype=wp.int32)):
    k = interior + wp.tid()
    if f.kind[k] == 3 or f.kind[k] == 4:  # Stage and discharge can wet a dry cell.
        wp.atomic_max(live, wp.max(f.conn.left[k], f.conn.right[k]), 1)


@wp.kernel
def _grow(
    conn: Connections, live: wp.array(dtype=wp.int32), target: wp.array(dtype=wp.int32)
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
                break
    target[i] = active


@wp.kernel
def _pack_cells(
    live: wp.array(dtype=wp.int32),
    ids: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if live[i] != 0:
        ids[wp.atomic_add(counts, 0, 1)] = i


@wp.kernel
def _pack_faces(
    f: Faces,
    core: wp.array(dtype=wp.int32),
    ids: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
):
    k = wp.tid()
    i, j = f.conn.left[k], f.conn.right[k]
    if (i >= 0 and core[i] != 0) or (j >= 0 and core[j] != 0):
        ids[wp.atomic_add(counts, 1, 1)] = k
    else:
        # The outer dry ring still gathers every incident face. Clear old
        # values once, including any from an earlier dense or failed step.
        f.flux[k] = wp.vec3d(wp.float64(0.0))
        f.pressure[k] = wp.vec2d(wp.float64(0.0))


class ActiveLeaves:
    """Keep original IDs, incidence order and face geometry on both devices.

    A single Hancock step can move water across one face. A wet cell has
    all its neighbours available for reconstruction and all its fluxes
    are gathered by both endpoints. The outer ring has zero slopes until
    water arrives. Rebuild before another step can use a wet outer cell.
    """

    def __init__(self, model):
        n, m = model.graph.n, model.faces.axis.size

        def empty(length):
            return wp.empty(length, dtype=wp.int32, device=model.device)

        self.cells, self.faces = empty(n), empty(m)
        self.core, self.live, self.counts = empty(n), empty(n), empty(2)

    def pack(self, model):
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
        launch(_grow, n, g.conn, self.live, self.core)
        launch(_grow, n, g.conn, self.core, self.live)
        launch(_pack_cells, n, self.live, self.cells, self.counts)
        launch(_pack_faces, m, f, self.core, self.faces, self.counts)
        nc, nf = map(int, self.counts.numpy())
        if not nc or not nf or 2 * nc >= n:
            return None
        return self.cells[:nc], self.faces[:nf], self.core
