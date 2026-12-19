"""Serial Warp CPU implementation of the conservative upwind iteration."""
import numpy as np
from scipy import sparse
import warp as wp

from .leaf_transport import Connections
from ._transport_core.transport.packed_cpu import from_links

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
    """Bounded upwind sweeps with optional packed defect correction."""

    def __init__(self, graph):
        self.offsets = wp.empty(graph.n+1, dtype=wp.int32, device="cpu")
        self.donors = wp.empty(2*graph.m, dtype=wp.int32, device="cpu")
        self.weights = graph.empty(2*graph.m)

        self._packed = None

    def _prepare(self, tracer):
        # Use the exact positive transfers already assembled by the sweeps,
        # including counterflow and the limiter's normal-dispersion fallback.
        n = tracer.graph.n
        ptr = np.asarray(self.offsets)
        nnz = int(ptr[-1])
        cols = np.asarray(self.donors)[:nnz]
        rates = np.asarray(self.weights)[:nnz]
        self._packed = from_links(
            np.asarray(tracer._diag), np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr)),
            cols, rates, previous=self._packed,
        )
        return sparse.csr_matrix((rates, cols, ptr), shape=(n, n))

    def _correct(self, tracer, links):
        if self._packed is None:
            return False
        diag, rhs = np.asarray(tracer._diag), np.asarray(tracer.rhs)
        current = np.asarray(tracer._candidate)
        residual = rhs + links @ current - diag * current
        trial = current + self._packed.numpy(residual)
        if not np.isfinite(trial).all() or (not tracer.signed and np.any(trial < 0.)):
            return False
        # The exact fixed-point defect must decrease. A subsequent ordinary
        # sweep still owns the concentration convergence and positivity check.
        after = rhs + links @ trial - diag * trial
        if not np.max(np.abs(after / diag)) < np.max(np.abs(residual / diag)):
            return False
        current[:] = trial
        return True

    def solve(self, tracer, normal, rtol, atol, limit):
        # Most small-CFL transfers finish within the first four sweeps.
        # Construct levels only for a system that still needs iteration.
        accelerate = tracer.linear_preconditioner != "diagonal" and tracer.graph.m > 0
        links = None
        done = 0
        while done < limit:
            count = min(4, limit-done) if accelerate else limit-done
            wp.launch(_solve, dim=1, device="cpu", inputs=[
                tracer.graph.conn, tracer._adv, normal, tracer.rhs, tracer._diag, tracer._candidate,
                tracer._work, self.offsets, self.donors, self.weights, rtol, atol, count, tracer._progress])
            sweeps = int(tracer._progress.numpy()[0])
            if sweeps >= 0:
                if sweeps % 2:
                    wp.copy(tracer._candidate, tracer._work)
                return done + sweeps
            done += count
            if accelerate and limit-done >= 2:
                if links is None:
                    links = self._prepare(tracer)
                accelerate = self._correct(tracer, links)
                done += int(accelerate)
        raise ArithmeticError("Local upwind solve failed. Reduce the interval or increase maxiter.")
