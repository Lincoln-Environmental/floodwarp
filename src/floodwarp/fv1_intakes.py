"""Finite-volume pulse withdrawals and rate-limited transfers on the FV1 clock."""
import hashlib

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.func
def debit(q: wp.array(dtype=wp.vec3d), cell: int, area: wp.float64, request: wp.float64,
          reserve: wp.float64, dry: wp.float64):
    state = q[cell]
    h = state[0]
    after = h
    removed = wp.float64(0.)
    if h > reserve and request > wp.float64(0.):
        after = wp.max(reserve, h-request/area)
        removed = (h-after)*area
        # If subtraction rounded the remaining depth down, keep the next
        # representable depth. A sub-ulp request cannot fund a delivery.
        if removed > request:
            after = wp.cast(wp.cast(after, wp.uint64)+wp.uint64(1), wp.float64)
            removed = (h-after)*area
        if removed > request:
            # Division can also round up near complete depletion. Leave
            # four FP64 epsilons of margin for the division and product.
            after = wp.max(reserve, h-(request/area)*wp.float64(0.9999999999999991))
            removed = (h-after)*area
        if removed > wp.float64(0.) and removed <= request:
            fraction = wp.float64(0.)
            if after > dry:
                fraction = after/h
            q[cell] = wp.vec3d(after, state[1]*fraction, state[2]*fraction)
        else:
            after = h
            removed = wp.float64(0.)
    return wp.vec3d(h, after, removed)


@wp.kernel
def withdraw(q: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=wp.int32),
             areas: wp.array(dtype=wp.float64), request: wp.array(dtype=wp.float64),
             reserve: wp.array(dtype=wp.float64), dry: wp.float64,
             total: wp.array(dtype=wp.float64), receipt: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    result = debit(q, cells[i], areas[i], request[i], reserve[i], dry)
    total[i] += result[2]
    receipt[i] = result


@wp.func
def accumulate(values: wp.array2d(dtype=wp.float64), row: int, col: int, increment: wp.float64):
    # Many short steps may be needed even during one forcing interval.
    corrected = increment-values[row, col+1]
    previous = values[row, col]
    updated = previous+corrected
    values[row, col+1] = (updated-previous)-corrected
    values[row, col] = updated


@wp.kernel
def bound_delivery_step(ctrl: wp.array(dtype=wp.float64), limit: wp.array(dtype=wp.float64)):
    # Resolve the wetting of initially dry cells even when all hydraulic
    # wave speeds are zero. Keep the untruncated CFL diagnostic in sync.
    ctrl[2] = wp.min(ctrl[2], limit[0])
    ctrl[14] = wp.min(ctrl[14], limit[0])


@wp.kernel
def meter(q: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=wp.int32), areas: wp.array(dtype=wp.float64),
          order: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
          limits: wp.array2d(dtype=wp.float64), demand: wp.array2d(dtype=wp.float64),
          ctrl: wp.array(dtype=wp.float64), dry: wp.float64, entry: wp.array(dtype=wp.float64),
          total: wp.array(dtype=wp.float64), records: wp.array2d(dtype=wp.float64),
          supply: wp.array2d(dtype=wp.float64)):
    # One thread owns each group. Its distinct intakes have no competing
    # writers and share the instantaneous capacity in a deterministic order.
    group = wp.tid()
    dt = ctrl[2]
    if ctrl[7] != wp.float64(0.) or dt <= wp.float64(0.):
        return
    required = demand[group, 0]*dt
    available = wp.float64(0.)
    for j in range(offsets[group], offsets[group+1]):
        i = order[j]
        storage = wp.max(q[cells[i]][0]-limits[i, 1], wp.float64(0.))*areas[i]
        available += wp.min(storage, limits[i, 0]*dt)
    fraction = wp.float64(1.)
    if available > required:
        fraction = required/available
    taken = wp.float64(0.)
    for j in range(offsets[group], offsets[group+1]):
        i = order[j]
        storage = wp.max(q[cells[i]][0]-limits[i, 1], wp.float64(0.))*areas[i]
        request = wp.min(storage, limits[i, 0]*dt)*fraction
        r = debit(q, cells[i], areas[i], request, limits[i, 1], dry)
        if r[2] > wp.float64(0.):
            if records[i, 0] == wp.float64(0.) or r[1] < records[i, 4]:
                records[i, 4] = r[1]
            records[i, 5] = wp.max(records[i, 5], r[2]/dt)
            accumulate(records, i, 0, r[2])
            accumulate(records, i, 2, r[0]-r[1])
            total[i] = entry[i]+records[i, 0]
            taken += r[2]
    extra = wp.min(wp.max(wp.float64(0.), required-taken), demand[group, 1]*dt)
    accumulate(supply, group, 0, extra)
    supply[group, 2] = taken+extra


@wp.kernel
def deliver(q: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=wp.int32), areas: wp.array(dtype=wp.float64),
            groups: wp.array(dtype=wp.int32), shares: wp.array(dtype=wp.float64),
            supply: wp.array2d(dtype=wp.float64), maximum: wp.array(dtype=wp.float64),
            rain_sum: wp.array(dtype=wp.float64), ctrl: wp.array(dtype=wp.float64)):
    # Add the transfer at zero horizontal momentum after the hydraulic step.
    # It can only be withdrawn or routed starting with the next step.
    i = wp.tid()
    amount = supply[groups[i], 2]*shares[i]/areas[i]
    if ctrl[7] == wp.float64(0.) and ctrl[2] > wp.float64(0.) and amount > wp.float64(0.):
        cell = cells[i]
        v = q[cell]
        q[cell] = wp.vec3d(v[0]+amount, v[1], v[2])
        rain_sum[cell] += amount
        maximum[cell] = wp.max(maximum[cell], v[0]+amount)


def _nonnegative(values, size):
    array = np.asarray(values)
    if (array.shape != (size,) or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all() or np.any(array < 0.)):
        raise ValueError("Expected a finite nonnegative vector in the configured order")
    return np.ascontiguousarray(array, dtype=np.float64)


class IntakeDistribution:
    """Meter groups of intakes and distribute their supply over distinct outlets.

    The external owner stages rate limits and backs any supplemental source.
    All dynamic state is part of the solver checkpoint. The two kernels use
    persistent storage, including under CUDA graph replay.
    """

    def __init__(self, *, solver, intake_groups, delivery_cells, delivery_groups):
        ids = np.asarray(intake_groups)
        groups = np.asarray(delivery_groups)
        rc = np.asarray(delivery_cells)
        self.count = len(solver.intake_cells)
        if (ids.shape != (self.count,) or groups.ndim != 1 or not groups.size
                or any(a.dtype.kind not in "iu" for a in (ids, groups, rc))
                or rc.shape != (groups.size, 2) or np.any(rc < 0) or np.any(rc >= solver._shape)
                or not solver._active[tuple(rc.T)].all() or len(np.unique(rc, axis=0)) != groups.size):
            raise ValueError("Supply unique active delivery cells and integer group IDs for intakes and outlets")
        n = len(np.unique(groups))
        if (not np.array_equal(np.unique(groups), np.arange(n)) or np.any(ids < 0) or np.any(ids >= n)):
            raise ValueError("Use consecutive zero-based groups with at least one delivery cell per group")
        self.groups = groups.astype(np.int32, copy=True)
        self.intake_groups = ids.astype(np.int32, copy=True)
        self.ngroups = n
        identity = np.column_stack((rc, groups)).astype("<i8").tobytes()+ids.astype("<i8").tobytes()
        self.identity = hashlib.sha256(identity).hexdigest()
        device = solver.device
        self.order = wp.array(np.argsort(ids, kind="stable"), dtype=int, device=device)
        self.offsets = wp.array(np.r_[0, np.bincount(ids.astype(int), minlength=n).cumsum()], dtype=int, device=device)
        self.outlets = wp.array(np.ravel_multi_index(rc.T, solver._shape), dtype=int, device=device)
        self.zone = wp.array(self.groups, dtype=int, device=device)
        dy = np.broadcast_to(solver.dy, solver.ny)[rc[:, 0]]
        dx = np.broadcast_to(solver.dx, solver.nx)[rc[:, 1]]
        area = dy*dx
        if not np.isfinite(area).all() or np.any(area <= 0.):
            raise ValueError("Deliveries require finite positive cell areas")
        # A depth rate r can introduce a wave speed sqrt(g*r*dt).
        # dt * sqrt(g*r*dt) * (1/dx + 1/dy) <= CFL.
        self.clock_factor = solver.gravity*((1./dx+1./dy)/solver.cfl)**2/area
        self.area = wp.array(area, dtype=wp.float64, device=device)
        f = solver._fields
        self.limit = f["intake_dt"] = wp.array([np.finfo(float).max], dtype=wp.float64, device=device)
        self.entry = f["intake_entry"] = wp.zeros(self.count, dtype=wp.float64, device=device)
        self.limits = f["intake_limits"] = wp.zeros((self.count, 2), dtype=wp.float64, device=device)
        self.demand = f["intake_demand"] = wp.zeros((n, 2), dtype=wp.float64, device=device)
        self.shares = f["intake_shares"] = wp.zeros(groups.size, dtype=wp.float64, device=device)
        self.records = f["intake_records"] = wp.zeros((self.count, 6), dtype=wp.float64, device=device)
        self.supply = f["intake_supply"] = wp.zeros((n, 3), dtype=wp.float64, device=device)
        self.total = f["abstraction_m3"]

    def _step_limit(self, limits, demand, weights):
        available = np.bincount(self.intake_groups, weights=limits[:, 0], minlength=self.ngroups)+demand[:, 1]
        gross = np.minimum(available, demand[:, 0])
        inverse_cube = np.max(self.clock_factor*weights*gross[self.groups])
        return 1./np.cbrt(inverse_cube) if inverse_cube > 0. else np.finfo(float).max

    def stage(self, *, rate_m3_s, min_depth_m, demand_m3_s, supplement_m3_s, shares):
        """Begin a new receipt window. Shares include any conveyance losses."""
        limits = np.column_stack([_nonnegative(v, self.count) for v in (rate_m3_s, min_depth_m)])
        demand = np.column_stack([_nonnegative(v, self.ngroups) for v in (demand_m3_s, supplement_m3_s)])
        weights = _nonnegative(shares, len(self.groups))
        if np.any(np.bincount(self.groups, weights=weights) > 1.+1.e-13):
            raise ValueError("Delivery shares exceed the available supply")
        self.limit.fill_(float(self._step_limit(limits, demand, weights)))
        self.limits.assign(limits)
        self.demand.assign(demand)
        self.shares.assign(weights)
        wp.copy(self.entry, self.total)
        self.records.zero_()
        self.supply.zero_()

    def bound_step(self, solver):
        wp.launch(bound_delivery_step, dim=1, device=solver.device, inputs=[solver.ctrl, self.limit])

    def draw(self, solver):
        points = solver._intakes
        wp.launch(meter, dim=self.ngroups, device=solver.device,
                  inputs=[solver.q, points.index, points.area, self.order, self.offsets, self.limits,
                          self.demand, solver.ctrl, solver.dry_depth, self.entry, self.total, self.records, self.supply])

    def distribute(self, solver):
        f = solver._fields
        wp.launch(deliver, dim=self.outlets.size, device=solver.device,
                  inputs=[solver.q, self.outlets, self.area, self.zone, self.shares, self.supply,
                          f["maximum"], f["rain_sum"], solver.ctrl])

    def receipt(self):
        records = self.records.numpy().copy()
        return dict(withdrawn_m3=records[:, 0], removed_depth_m=records[:, 2],
                    minimum_depth_m=records[:, 4], peak_m3_s=records[:, 5],
                    supplement_m3=self.supply.numpy()[:, 0].copy())

    def validate(self, arrays):
        records = arrays["intake_records"]
        if (any(np.any(arrays[k] < 0.) for k in ("intake_limits", "intake_demand", "intake_shares", "intake_entry"))
                or np.any(records[:, [0, 2, 4, 5]] < 0.) or np.any(arrays["intake_supply"][:, [0, 2]] < 0.)
                or np.any(np.bincount(self.groups, weights=arrays["intake_shares"]) > 1.+1.e-13)
                or not np.isclose(arrays["intake_dt"][0], self._step_limit(
                    arrays["intake_limits"], arrays["intake_demand"], arrays["intake_shares"]), rtol=1.e-14, atol=0.)
                or not np.array_equal(arrays["intake_entry"]+records[:, 0], arrays["abstraction_m3"])):
            raise ValueError("Invalid metered intake checkpoint")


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
