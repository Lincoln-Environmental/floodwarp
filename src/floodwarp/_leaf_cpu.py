"""Serial Warp CPU implementation of the conservative upwind iteration."""
import warp as wp

from .leaf_transport import Connections

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _solve(g: Connections, q: wp.array(dtype=wp.float64), back: wp.array(dtype=wp.float64),
           rhs: wp.array(dtype=wp.float64), diag: wp.array(dtype=wp.float64),
           candidate: wp.array(dtype=wp.float64), work: wp.array(dtype=wp.float64),
           offsets: wp.array(dtype=int), donors: wp.array(dtype=int), weights: wp.array(dtype=wp.float64),
           rtol: wp.float64, atol: wp.float64, limit: int, report: wp.array(dtype=wp.float64)):
    # Compact positive inflows once per interval. The order matches the device
    # kernel even when a face carries both a forward and a reverse volume.
    n = rhs.shape[0]
    count = int(0)
    offsets[0] = 0
    for i in range(n):
        for p in range(g.offsets[i], g.offsets[i+1]):
            k = g.edges[p]
            e = wp.abs(k)-1
            volume = wp.max(wp.float64(0.), wp.where(k > 0, -q[e], q[e]))
            if back.shape[0] > 0:
                volume += back[e]
            if volume > wp.float64(0.):
                donors[count] = wp.where(k > 0, g.right[e], g.left[e])
                weights[count] = volume
                count += 1
        offsets[i+1] = count

    report[0] = wp.float64(-1.)
    for sweep in range(limit):
        check = (sweep+1) % 4 == 0 or sweep+1 == limit
        change, magnitude = wp.float64(0.), wp.float64(0.)
        old = wp.where(sweep % 2 == 0, candidate, work)
        new = wp.where(sweep % 2 == 0, work, candidate)
        for i in range(n):
            mass = rhs[i]
            for p in range(offsets[i], offsets[i+1]):
                mass += weights[p]*old[donors[p]]
            value = mass/diag[i]
            new[i] = value
            if check:
                change = wp.max(change, wp.abs(value-old[i]))
                magnitude = wp.max(magnitude, wp.abs(value))
        if check and change <= atol+rtol*magnitude:
            report[0] = wp.float64(sweep+1)
            break


class CpuMixture:
    """One CPU launch per solve with reusable scratch space."""

    def __init__(self, graph):
        self.offsets = wp.empty(graph.n+1, dtype=wp.int32, device="cpu")
        self.donors = wp.empty(2*graph.m, dtype=wp.int32, device="cpu")
        self.weights = graph.empty(2*graph.m)

    def solve(self, tracer, normal, rtol, atol, limit):
        wp.launch(_solve, dim=1, device="cpu", inputs=[
            tracer.graph.conn, tracer._adv, normal, tracer.rhs, tracer._diag, tracer._candidate,
            tracer._work, self.offsets, self.donors, self.weights, rtol, atol, limit, tracer._progress])
        sweeps = int(tracer._progress.numpy()[0])
        if sweeps < 0:
            raise ArithmeticError("Local upwind solve failed. Reduce the interval or increase maxiter.")
        if sweeps % 2:
            wp.copy(tracer._candidate, tracer._work)
        return sweeps
