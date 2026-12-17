"""Conservative accepted-volume transport and device face operators for local grids."""
from dataclasses import dataclass
import math

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, bicgstab

from ._leaf_faces import LeafFaces

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


def reduction_size(n, device):
    # Tile collectives need every lane, even in a partially occupied final block.
    lanes = 256 if device.is_cuda else 1
    return ((n+lanes-1)//lanes)*lanes, lanes


def field(value, shape, name, *, nonnegative=False):
    a = np.broadcast_to(np.asarray(value, dtype=np.float64), shape)
    if not np.all(np.isfinite(a)) or (nonnegative and np.any(a < 0)):
        raise ValueError(f"Invalid {name}")
    return np.ascontiguousarray(a).ravel()


@wp.struct
class Connections:
    left: wp.array(dtype=wp.int32)
    right: wp.array(dtype=wp.int32)
    offsets: wp.array(dtype=wp.int32)
    edges: wp.array(dtype=wp.int32)


@wp.struct
class Stencil:
    offsets: wp.array(dtype=wp.int32)
    index: wp.array(dtype=wp.int32)
    weight: wp.array(dtype=wp.float64)
    primary: wp.array(dtype=wp.float64)


@wp.func
def face_drop(g: Connections, w: Stencil, x: wp.array(dtype=wp.float64), face: int):
    # Use pairwise differences before summation, even on a split interface.
    first, last = w.offsets[face], w.offsets[face+1]
    if last-first == 1:
        return w.primary[face] * (x[g.left[face]] - x[g.right[face]])
    value = wp.float64(0.)
    for p in range(first, last):
        k = w.index[p]
        value += w.weight[p] * (x[g.left[k]] - x[g.right[k]])
    return value


@wp.func
def divergence(g: Connections, q: wp.array(dtype=wp.float64), cell: int):
    total = wp.float64(0.)
    for p in range(g.offsets[cell], g.offsets[cell+1]):
        e = g.edges[p]
        value = q[wp.abs(e)-1]
        total += wp.where(e > 0, value, -value)
    return total


def connections(left, right, n, device):
    """One signed incidence list per cell. Negative endpoints are exterior ghosts."""
    if max(n, 2*len(left)) >= 2**31:
        raise ValueError("Local graph exceeds int32 indexing")
    cells = np.r_[left, right]
    ids = np.arange(1, len(left)+1)
    signs = np.r_[ids, -ids][cells >= 0]
    cells = cells[cells >= 0]
    offsets = np.r_[0, np.cumsum(np.bincount(cells, minlength=n))]
    result = Connections()
    for key, values in (("left", left), ("right", right), ("offsets", offsets),
                        ("edges", signs[np.argsort(cells, kind="stable")])):
        setattr(result, key, wp.array(values, dtype=wp.int32, device=device))
    return result


class LeafGraph:
    """Fixed leaf ordering and extruded connectivity, including flat vertical layers."""

    def __init__(self, grid, thickness, device):
        self.grid = grid
        self.device = wp.get_device(device)
        self.thickness = np.broadcast_to(np.asarray(thickness)[:, None], (len(thickness), grid.n))
        self.n = self.thickness.size
        self.volumes = self.upload(self.thickness * grid.areas)
        self._unit = None
        levels = np.arange(len(thickness))[:, None] * grid.n
        vertical = np.arange(self.n-grid.n)
        self.left = np.r_[(levels+grid.left).ravel(), vertical]
        self.right = np.r_[(levels+grid.right).ravel(), vertical+grid.n]
        self.m = len(self.left)
        self.conn = connections(self.left, self.right, self.n, self.device)

    def upload(self, values):
        return wp.array(np.asarray(values).ravel(), dtype=wp.float64, device=self.device)

    def empty(self, size=None):
        return wp.empty(self.n if size is None else size, dtype=wp.float64, device=self.device)

    def stencil(self, conductivities=None):
        if conductivities is None and self._unit is not None:
            return self._unit
        unit = conductivities is None
        if unit:
            conductivities = (np.broadcast_to(1., self.thickness.shape),)*3
        faces = LeafFaces(self.grid, self.thickness, *conductivities, unit_stencil=unit)
        if not (np.array_equal(faces.left, self.left) and np.array_equal(faces.right, self.right)):
            raise RuntimeError("Inconsistent local face ordering")
        a = faces.weights
        a.sort_indices()
        if a.nnz >= 2**31:
            raise ValueError("Face stencil exceeds int32 indexing")
        w = Stencil()
        w.offsets = wp.array(a.indptr, dtype=wp.int32, device=self.device)
        w.index = wp.array(a.indices, dtype=wp.int32, device=self.device)
        w.weight = self.upload(a.data)
        w.primary = self.upload(a.diagonal())
        if unit:
            self._unit = w
            self.fraction = self.upload(faces.fraction)
        return w


@wp.kernel
def _face_action(g: Connections, w: Stencil, x: wp.array(dtype=wp.float64),
                 scale: wp.array(dtype=wp.float64), adv: wp.array(dtype=wp.float64),
                 flux: wp.array(dtype=wp.float64)):
    e = wp.tid()
    donor = wp.where(adv[e] >= wp.float64(0.), g.left[e], g.right[e])
    v = adv[e] * x[donor]
    if scale[e] != wp.float64(0.):
        v += scale[e] * face_drop(g, w, x, e)
    flux[e] = v


@wp.kernel
def _cell_action(g: Connections, flux: wp.array(dtype=wp.float64),
                 diagonal: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
                 y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64),
                 alpha: wp.float64, beta: wp.float64):
    i = wp.tid()
    v = alpha * (diagonal[i]*x[i] + divergence(g, flux, i))
    if beta != wp.float64(0.):
        v += beta*y[i]
    z[i] = v


@wp.kernel
def _jacobi(g: Connections, w: Stencil, diag: wp.array(dtype=wp.float64),
            scale: wp.array(dtype=wp.float64), adv: wp.array(dtype=wp.float64),
            inverse: wp.array(dtype=wp.float64)):
    i = wp.tid()
    d = diag[i]
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        d += scale[e]*w.primary[e] + wp.max(wp.float64(0.), wp.where(k > 0, adv[e], -adv[e]))
    inverse[i] = wp.float64(1.) / wp.max(wp.float64(1.e-30), d)


class FaceOperator:
    """Matrix-free application of accumulation, upwind drift and normal flux."""

    def __init__(self, graph, stencil, *, diag=None, adv=None):
        self.graph, self.stencil = graph, stencil
        self.diag = graph.empty() if diag is None else diag
        self.adv = graph.empty(graph.m) if adv is None else adv
        self.inverse = graph.empty()
        self.scale, self.flux = graph.empty(graph.m), graph.empty(graph.m)
        # One explicit CPU batch selects Warp's direct dot products. CUDA
        # uses parallel tiled reductions over the full vector.
        offsets = None
        if graph.device.is_cpu:
            offsets = wp.array([0, graph.n], dtype=wp.int32, device=graph.device)
        self.operator = LinearOperator((graph.n, graph.n), wp.float64, graph.device,
                                       self.apply, batch_offsets=offsets)

    def apply(self, x, y, z, alpha, beta):
        g = self.graph
        if g.m:
            wp.launch(_face_action, dim=g.m, device=g.device, inputs=[
                g.conn, self.stencil, x, self.scale, self.adv, self.flux])
        wp.launch(_cell_action, dim=g.n, device=g.device, inputs=[
            g.conn, self.flux, self.diag, x, y, z, wp.float64(alpha), wp.float64(beta)])

    def solve(self, rhs, result, *, rtol, atol, maxiter):
        if (not isinstance(maxiter, int) or maxiter < 1 or not math.isfinite(rtol)
                or not math.isfinite(atol) or rtol < 0. or atol < 0. or max(rtol, atol) == 0.):
            raise ValueError("Invalid linear solver controls")
        g = self.graph
        wp.launch(_jacobi, dim=g.n, device=g.device, inputs=[
            g.conn, self.stencil, self.diag, self.scale, self.adv, self.inverse])
        it, error, tolerance = bicgstab(self.operator, rhs, result, M=self.inverse, tol=rtol,
                                        atol=atol, maxiter=maxiter, check_every=4,
                                        use_cuda_graph=g.device.is_cuda)
        if not math.isfinite(error) or error > tolerance:
            raise ArithmeticError(f"Local linear solve failed after {it} iterations (residual {error:g})")
        return it


@dataclass(frozen=True)
class LeafWaterReceipt:
    """Committed interval in seconds. Volumes are m³ and positive east, north or down."""
    graph: LeafGraph
    start_time_s: float
    duration_s: float
    water_start: wp.array
    water_end: wp.array
    face_volumes: wp.array
    injection: wp.array
    extraction: wp.array

    def defect(self):
        """Water closure per leaf in m³, exported for diagnostics only."""
        g = self.graph
        q = self.face_volumes.numpy()
        return (self.water_end.numpy() - self.water_start.numpy()
                + self.extraction.numpy() - self.injection.numpy()
                + np.bincount(g.left, q, minlength=g.n) - np.bincount(g.right, q, minlength=g.n))


@wp.kernel
def _coeff(g: Connections, fraction: wp.array(dtype=wp.float64),
           volume: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
           extra: wp.array(dtype=wp.float64), dt_d: wp.float64,
           scale: wp.array(dtype=wp.float64)):
    e = wp.tid()
    a, b = g.left[e], g.right[e]
    l = (water[a]+extra[a])/volume[a]
    r = (water[b]+extra[b])/volume[b]
    scale[e] = wp.float64(0.)
    if l > wp.float64(0.) and r > wp.float64(0.):
        scale[e] = dt_d/(fraction[e]/l + (wp.float64(1.)-fraction[e])/r)


@wp.kernel
def _normal(scale: wp.array(dtype=wp.float64), primary: wp.array(dtype=wp.float64),
            conductance: wp.array(dtype=wp.float64)):
    e = wp.tid()
    conductance[e] = scale[e]*primary[e]


@wp.kernel
def _load(g: Connections, transfer: wp.array(dtype=wp.float64),
          start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
          incoming: wp.array(dtype=wp.float64), outgoing: wp.array(dtype=wp.float64),
          extra: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
          old: wp.array(dtype=wp.float64), carry: wp.array(dtype=wp.float64),
          rhs: wp.array(dtype=wp.float64), diag: wp.array(dtype=wp.float64),
          retained: wp.array(dtype=wp.float64), mixture: int, normal: wp.array(dtype=wp.float64)):
    i = wp.tid()
    rhs[i] = (start[i]+extra[i])*old[i] + carry[i] + source[i]*incoming[i]
    diag[i] = end[i]+extra[i]+outgoing[i]
    retained[i] = wp.float64(0.)
    if mixture != 0 or diag[i] == wp.float64(0.):
        exported = wp.float64(0.)
        for p in range(g.offsets[i], g.offsets[i+1]):
            k = g.edges[p]
            if normal.shape[0] > 0:
                exported += normal[wp.abs(k)-1]
            q = transfer[wp.abs(k)-1]
            exported += wp.max(wp.float64(0.), wp.where(k > 0, q, -q))
        if diag[i]+exported == wp.float64(0.):
            # A dry sink has zero concentration and stores incoming mass.
            diag[i] = wp.float64(1.)
            retained[i] = wp.float64(1.)
        elif mixture != 0:
            diag[i] += exported


@wp.kernel
def _upwind(g: Connections, q: wp.array(dtype=wp.float64), normal: wp.array(dtype=wp.float64),
            rhs: wp.array(dtype=wp.float64), diag: wp.array(dtype=wp.float64),
            old: wp.array(dtype=wp.float64), updated: wp.array(dtype=wp.float64),
            report: wp.array(dtype=wp.float64), check: int, lanes: int):
    # Each iterate is a nonnegative mixture for a nonnegative tracer.
    # Test concentration directly, including in nearly dry receivers.
    i = wp.tid()
    change, size = wp.float64(0.), wp.float64(0.)
    if i < rhs.shape[0]:
        mass = rhs[i]
        for p in range(g.offsets[i], g.offsets[i+1]):
            k = g.edges[p]
            e = wp.abs(k)-1
            incoming = wp.max(wp.float64(0.), wp.where(k > 0, -q[e], q[e]))
            if normal.shape[0] > 0:
                incoming += normal[e]
            if incoming > wp.float64(0.):
                mass += incoming*old[wp.where(k > 0, g.right[e], g.left[e])]
        updated[i] = mass/diag[i]
        change = wp.abs(updated[i]-old[i])
        size = wp.abs(updated[i])
    if check != 0:
        if lanes > 1:
            change = wp.tile_max(wp.tile(change))[0]
            size = wp.tile_max(wp.tile(size))[0]
        if i % lanes == 0:
            wp.atomic_max(report, 0, change)
            wp.atomic_max(report, 1, size)


@wp.kernel
def _ledger(c: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
            outgoing: wp.array(dtype=wp.float64), extra: wp.array(dtype=wp.float64),
            rhs: wp.array(dtype=wp.float64), retained: wp.array(dtype=wp.float64),
            old: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
            injected: wp.array(dtype=wp.float64), report: wp.array(dtype=wp.float64), lanes: int):
    i = wp.tid()
    inventory = wp.float64(0.)
    export = wp.float64(0.)
    supplied = wp.float64(0.)
    low = wp.float64(0.)
    high = wp.float64(0.)
    bound = wp.float64(0.)
    if i < c.shape[0]:
        if retained[i] > wp.float64(0.):
            retained[i] = c[i]
            c[i] = wp.float64(0.)
        inventory = c[i]*(end[i]+extra[i]) + retained[i]
        export = c[i]*outgoing[i]
        supplied = rhs[i]
        low = c[i]
        high = c[i]
        bound = old[i]
        if injected[i] > wp.float64(0.):
            bound = wp.max(bound, source[i])
    if lanes > 1:
        inventory = wp.tile_sum(wp.tile(inventory))[0]
        export = wp.tile_sum(wp.tile(export))[0]
        supplied = wp.tile_sum(wp.tile(supplied))[0]
        low = wp.tile_min(wp.tile(low))[0]
        high = wp.tile_max(wp.tile(high))[0]
        bound = wp.tile_max(wp.tile(bound))[0]
    if i % lanes == 0:
        wp.atomic_add(report, 0, inventory)
        wp.atomic_add(report, 1, export)
        wp.atomic_add(report, 2, supplied)
        wp.atomic_min(report, 3, low)
        wp.atomic_max(report, 4, high)
        wp.atomic_max(report, 5, bound)


class LeafTransport:
    """Implicit upwind advection and scalar dispersion using accepted leaf transfers.

    An additional immobile capacity in water-equivalent m³ allows passive heat
    with a shared temperature. Dispersion is in m²/s. State stays on the device.
    """

    def __init__(self, graph, shape, initial, time_s, *, capacity_m3=0., signed=False):
        self.graph, self.shape, self.time_s = graph, shape, time_s
        self.signed = signed
        self.values = graph.upload(field(initial, shape, "initial concentration", nonnegative=not signed))
        self.extra = graph.upload(field(capacity_m3, shape, "capacity", nonnegative=True))
        self.retained = wp.zeros_like(self.values)
        self.op = None
        self._graphs = {}
        self._diag, self._work = graph.empty(), graph.empty()
        self._adv = graph.empty(graph.m)
        self._zero = graph.empty(0)
        self.rhs, self.source, self._candidate, self._next_retained = (graph.empty() for _ in range(4))
        self.totals = wp.zeros(6, dtype=wp.float64, device=graph.device)

    def concentration(self):
        return self.values.numpy().reshape(self.shape).copy()

    def advance(self, receipt, *, inflow=0., dispersion=0., rtol=1.e-12, atol=1.e-14, maxiter=1000):
        """Apply one receipt once. Supply the volume-weighted incoming value per cell."""
        g = self.graph
        if receipt.graph is not g or receipt.start_time_s != self.time_s:
            raise ValueError("Receipt grid or start time differs from transport state")
        if not math.isfinite(dispersion) or dispersion < 0.:
            raise ValueError("Expected nonnegative scalar dispersion")
        if np.isscalar(inflow):
            if not math.isfinite(inflow) or (not self.signed and inflow < 0.):
                raise ValueError("Invalid inflow")
            self.source.fill_(float(inflow))
        else:
            self.source.assign(field(inflow, self.shape, "inflow", nonnegative=not self.signed))
        return self._advance_prepared(receipt, dispersion, rtol, atol, maxiter)

    def _sweeps(self, count, normal):
        g = self.graph
        size, lanes = reduction_size(g.n, g.device)
        old, new = self._candidate, self._work
        for i in range(count):
            wp.launch(_upwind, dim=size, block_dim=lanes, device=g.device, inputs=[
                g.conn, self._adv, normal, self.rhs, self._diag, old, new,
                self.totals, int(i == count-1), lanes])
            old, new = new, old
        if count % 2:
            wp.copy(self._candidate, old)

    def _solve_upwind(self, rtol, atol, maxiter, normal):
        device = self.graph.device
        for start in range(0, maxiter, 4):
            count = min(4, maxiter-start)
            self.totals.zero_()
            if device.is_cuda and count == 4:
                # The two candidate buffers alternate after each committed step.
                key = self._candidate.ptr, normal.size
                if key not in self._graphs:
                    with wp.ScopedCapture(device=device) as capture:
                        self._sweeps(count, normal)
                    self._graphs[key] = capture.graph
                wp.capture_launch(self._graphs[key])
            else:
                self._sweeps(count, normal)
            change, magnitude = self.totals.numpy()[:2]
            if change <= atol+rtol*magnitude:
                return start+count
        raise ArithmeticError("Local upwind solve failed. Reduce the interval or increase maxiter.")

    def _advance_prepared(self, receipt, dispersion, rtol, atol, maxiter):
        """Advance after validation and preparation of the inflow field on device."""
        if (not isinstance(maxiter, int) or maxiter < 1 or not math.isfinite(rtol)
                or not math.isfinite(atol) or rtol < 0. or atol < 0. or max(rtol, atol) == 0.):
            raise ValueError("Invalid linear solver controls")
        g = self.graph
        candidate, retained = self._candidate, self._next_retained
        wp.copy(self._adv, receipt.face_volumes)
        diffuse = bool(dispersion and g.m)
        if diffuse:
            if self.op is None:
                self.op = FaceOperator(g, g.stencil(), adv=self._adv, diag=self._diag)
                self.fraction = g.fraction
            wp.launch(_coeff, dim=g.m, device=g.device, inputs=[
                g.conn, self.fraction, g.volumes, receipt.water_end, self.extra,
                receipt.duration_s*dispersion, self.op.scale])

        size, lanes = reduction_size(g.n, g.device)
        it, limited, normal = 0, False, self._zero
        while True:
            wp.copy(candidate, self.values)
            mixture = limited or not diffuse
            wp.launch(_load, dim=g.n, device=g.device, inputs=[
                g.conn, self._adv, receipt.water_start, receipt.water_end, receipt.injection,
                receipt.extraction, self.extra, self.source, self.values, self.retained,
                self.rhs, self._diag, retained, int(mixture), normal])
            if mixture:
                it += self._solve_upwind(rtol, atol, maxiter, normal)
            else:
                it += self.op.solve(self.rhs, candidate, rtol=rtol, atol=atol, maxiter=maxiter)
            self.totals.zero_()
            wp.launch(_ledger, dim=size, block_dim=lanes, device=g.device, inputs=[
                candidate, receipt.water_end, receipt.extraction, self.extra, self.rhs,
                retained, self.values, self.source, receipt.injection, self.totals, lanes])
            total, exported, supplied, minimum, maximum, bound = self.totals.numpy()
            error = float(total+exported-supplied)
            if not np.isfinite(error):
                raise ArithmeticError("Nonfinite transport budget")
            if mixture or self.signed or (minimum >= 0. and maximum <= bound+10.*(atol+rtol*bound)):
                break
            # Tangential corrections can create extrema at a sharp front.
            # Re-solve with the positive primary pair on each face. Clipping
            # the concentrations directly would introduce a mass defect.
            limited, normal = True, self.op.flux
            wp.launch(_normal, dim=g.m, device=g.device, inputs=[
                self.op.scale, self.op.stencil.primary, normal])
        self._candidate, self._next_retained = self.values, self.retained
        self.values, self.retained = candidate, retained
        self.time_s += receipt.duration_s
        return dict(mass_error=error, inventory=float(total), exported=float(exported), iterations=it,
                    limited_dispersion=limited)


class LeafHeat(LeafTransport):
    """Passive sensible heat in water-equivalent units, including immobile capacity."""

    def __init__(self, graph, shape, initial, time_s, *, solid_capacity_m3=0.):
        super().__init__(graph, shape, initial, time_s, capacity_m3=solid_capacity_m3, signed=True)

    def temperature(self):
        return self.concentration()
