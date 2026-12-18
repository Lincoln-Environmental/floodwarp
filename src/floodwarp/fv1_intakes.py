"""Finite-volume withdrawals at the start of an FV1 forcing interval."""
import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def withdraw(q: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=wp.int32),
             areas: wp.array(dtype=wp.float64), request: wp.array(dtype=wp.float64),
             reserve: wp.array(dtype=wp.float64), dry: wp.float64,
             total: wp.array(dtype=wp.float64), receipt: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    cell = cells[i]
    state = q[cell]
    h = state[0]
    after = h
    removed = wp.float64(0.)
    if h > reserve[i] and request[i] > wp.float64(0.):
        area = areas[i]
        after = wp.max(reserve[i], h-request[i]/area)
        removed = (h-after)*area
        # If subtraction rounded the remaining depth down, keep the next
        # representable depth. A sub-ulp request cannot fund a delivery.
        if removed > request[i]:
            after = wp.cast(wp.cast(after, wp.uint64)+wp.uint64(1), wp.float64)
            removed = (h-after)*area
        if removed > request[i]:
            # Division can also round up near complete depletion. Leave
            # four FP64 epsilons of margin for the division and product.
            after = wp.max(reserve[i], h-(request[i]/area)*wp.float64(0.9999999999999991))
            removed = (h-after)*area
        if removed > wp.float64(0.) and removed <= request[i]:
            fraction = wp.float64(0.)
            if after > dry:
                fraction = after/h
            q[cell] = wp.vec3d(after, state[1]*fraction, state[2]*fraction)
            total[i] += removed
        else:
            after = h
            removed = wp.float64(0.)
    receipt[i] = wp.vec3d(h, after, removed)


class FV1Intakes:
    """One thread per distinct intake cell. The solver owns the cumulative ledger."""

    def __init__(self, *, solver, cells):
        pairs = []
        for rc in cells:
            if (not isinstance(rc, (tuple, list, np.ndarray)) or np.shape(rc) != (2,)
                    or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in rc)
                    or not 0 <= rc[0] < solver.ny or not 0 <= rc[1] < solver.nx
                    or not solver._active[tuple(rc)]):
                raise ValueError("Each FV1 intake requires an active [row, column] cell")
            pairs.append(tuple(map(int, rc)))
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Supply a nonempty list of unique FV1 intake cells")
        self.cells = tuple(pairs)
        row, col = np.asarray(pairs).T
        device = solver.device
        area = np.broadcast_to(solver.dy, solver.ny)[row]*np.broadcast_to(solver.dx, solver.nx)[col]
        if not np.isfinite(area).all() or np.any(area <= 0.):
            raise ValueError("Intakes require finite positive cell areas")
        self.index = wp.array(row*solver.nx+col, dtype=wp.int32, device=device)
        self.area = wp.array(area, dtype=wp.float64, device=device)
        self.request = wp.empty_like(self.area)
        self.reserve = wp.empty_like(self.area)
        self.receipt = wp.empty(len(pairs), dtype=wp.vec3d, device=device)
        solver._fields["abstraction_m3"] = wp.zeros_like(self.area)

    def apply(self, *, solver, requested_m3, min_depth_m):
        for target, values in ((self.request, requested_m3), (self.reserve, min_depth_m)):
            values = np.asarray(values)
            if (values.shape != (len(self.cells),) or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all() or np.any(values < 0.)):
                raise ValueError("Supply one finite nonnegative request and reserve per intake")
            target.assign(src=np.ascontiguousarray(values, dtype=np.float64))
        wp.launch(withdraw, dim=len(self.cells), device=solver.device,
                  inputs=[solver.q, self.index, self.area, self.request, self.reserve, wp.float64(solver.dry_depth),
                          solver._fields["abstraction_m3"], self.receipt])
        before, after, volume = self.receipt.numpy().copy().T
        return {"initial_depth_m": before, "remaining_depth_m": after, "withdrawn_m3": volume}
