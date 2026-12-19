"""Conservative accepted-volume transport and device face operators for local grids."""
from dataclasses import dataclass
import math

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, bicgstab

from ._leaf_faces import LeafFaces
from ._transport_core.transport.packed_cpu import enabled, from_links

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


DEFAULT_LOCAL_ADVECTION = "muscl"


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
    """Fixed leaf ordering and extruded connectivity, including vertical layers."""

    def __init__(self, grid, thickness, device, *, surface=None):
        self.grid = grid
        self.surface = surface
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

    def boundary(self, side):
        """Exterior leaf IDs and exposed lengths in ascending leaf order."""
        if side not in ("west", "east", "south", "north"):
            raise ValueError("Expected west, east, south or north")
        grid = self.grid
        if hasattr(grid, "boundary_spans"):
            return grid.boundary_cells(side), grid.boundary_spans(side)
        # DarcyWarp's original LocalGrid exposes interior subfaces only.
        # Subtract the full list of matching spans, including split faces.
        axis = int(side in ("south", "north"))
        owner = grid.left if side in ("north", "east") else grid.right
        matched = grid.axis == axis
        width = grid.widths[:, 1-axis]
        exposed = width - np.bincount(owner[matched], grid.span[matched], minlength=grid.n)
        ids = np.flatnonzero(exposed > 1.e-13*width)
        return ids, exposed[ids]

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
        faces = LeafFaces(self.grid, self.thickness, *conductivities,
                          unit_stencil=unit, surface=self.surface)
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
                 counter: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.float64)):
    e = wp.tid()
    donor = wp.where(adv[e] >= wp.float64(0.), g.left[e], g.right[e])
    v = adv[e] * x[donor]
    if counter.shape[0] > 0:
        v += counter[e]*(x[g.left[e]]-x[g.right[e]])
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
            counter: wp.array(dtype=wp.float64), inverse: wp.array(dtype=wp.float64)):
    i = wp.tid()
    d = diag[i]
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        if counter.shape[0] > 0:
            d += counter[e]
        d += scale[e]*w.primary[e] + wp.max(wp.float64(0.), wp.where(k > 0, adv[e], -adv[e]))
    inverse[i] = wp.float64(1.) / wp.max(wp.float64(1.e-30), d)


class FaceOperator:
    """Matrix-free application of accumulation, upwind drift and normal flux."""

    def __init__(self, graph, stencil, *, diag=None, adv=None, linear_preconditioner="auto"):
        self.packed_enabled = enabled(linear_preconditioner, graph.device)
        self._packed = None
        self.graph, self.stencil = graph, stencil
        self.diag = graph.empty() if diag is None else diag
        self.adv = graph.empty(graph.m) if adv is None else adv
        self.inverse = graph.empty()
        self.scale, self.flux = graph.empty(graph.m), graph.empty(graph.m)
        self.counter = graph.empty(0)
        # One explicit CPU batch selects Warp's direct dot products. CUDA
        # uses parallel tiled reductions over the full vector.
        offsets = None
        if graph.device.is_cpu:
            offsets = wp.array([0, graph.n], dtype=wp.int32, device=graph.device)
        self.operator = LinearOperator((graph.n, graph.n), wp.float64, graph.device,
                                       self.apply, batch_offsets=offsets)

        if self.packed_enabled:
            self._cycle_operator = LinearOperator((graph.n, graph.n), wp.float64, graph.device,
                                                  self._apply_cycle, batch_offsets=offsets)

    def _apply_cycle(self, x, y, z, alpha, beta):
        # BiCGSTAB uses the direct branch. Honour LinearOperator's general
        # update convention too, including the y == z alias.
        if alpha == 1. and beta == 0.:
            self._packed.apply(x, z)
        else:
            values = alpha * self._packed.numpy(np.asarray(x))
            if beta != 0.:
                values += beta * np.asarray(y)
            np.asarray(z)[:] = values

    def _prepare_cycle(self):
        g = self.graph
        left, right = np.asarray(g.conn.left), np.asarray(g.conn.right)
        diffusion = np.asarray(self.scale) * np.asarray(self.stencil.primary)
        if self.counter.size:
            diffusion += np.asarray(self.counter)
        flow = np.asarray(self.adv)
        self._packed = from_links(
            1. / np.asarray(self.inverse), np.concatenate((right, left)),
            np.concatenate((left, right)), np.concatenate((diffusion + np.maximum(flow, 0.),
                                                            diffusion + np.maximum(-flow, 0.))),
            previous=self._packed,
        )

    def apply(self, x, y, z, alpha, beta):
        g = self.graph
        if g.m:
            wp.launch(_face_action, dim=g.m, device=g.device, inputs=[
                g.conn, self.stencil, x, self.scale, self.adv, self.counter, self.flux])
        wp.launch(_cell_action, dim=g.n, device=g.device, inputs=[
            g.conn, self.flux, self.diag, x, y, z, wp.float64(alpha), wp.float64(beta)])

    def solve(self, rhs, result, *, rtol, atol, maxiter):
        if (isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not math.isfinite(rtol)
                or not math.isfinite(atol) or rtol < 0. or atol < 0. or max(rtol, atol) == 0.):
            raise ValueError("Invalid linear solver controls")
        g = self.graph
        wp.launch(_jacobi, dim=g.n, device=g.device, inputs=[
            g.conn, self.stencil, self.diag, self.scale, self.adv, self.counter, self.inverse])
        if self.packed_enabled and g.m:
            self._prepare_cycle()
        preconditioner = self._cycle_operator if self._packed is not None else self.inverse
        it, error, tolerance = bicgstab(self.operator, rhs, result, M=preconditioner, tol=rtol,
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
    tolerance_m3: float = 0.
    interface_m3: wp.array | None = None
    rainfall_m3: wp.array | None = None
    bed_shear_pa: wp.array | None = None

    # Gross transfers are max(+/-face_volumes, 0) + counterflow_m3.
    counterflow_m3: wp.array | None = None

    def __post_init__(self):
        end = self.start_time_s+self.duration_s
        if (not math.isfinite(end) or not 0. <= self.start_time_s < end
                or not math.isfinite(self.tolerance_m3) or self.tolerance_m3 < 0.):
            raise ValueError("Invalid water receipt duration, clock or tolerance")
        g = self.graph
        for name in ("water_start", "water_end", "injection", "extraction", "face_volumes", "counterflow_m3",
                     "interface_m3", "rainfall_m3", "bed_shear_pa"):
            value = getattr(self, name)
            if name == "counterflow_m3" and value is None:
                continue
            size = g.m if name in ("face_volumes", "counterflow_m3") else g.n
            if name in ("interface_m3", "rainfall_m3", "bed_shear_pa"):
                if value is None:
                    continue
                size = g.grid.n
            if (not isinstance(value, wp.array) or value.shape != (size,)
                    or value.device != g.device or value.dtype != wp.float64):
                raise ValueError(f"Invalid water receipt {name} array")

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
            counter: wp.array(dtype=wp.float64), conductance: wp.array(dtype=wp.float64)):
    e = wp.tid()
    value = scale[e]*primary[e]
    if counter.shape[0] > 0:
        value += counter[e]
    conductance[e] = value


def _boundary_faces(graph, shape, side):
    """Owner IDs, side array shape, physical area and half-width distance."""
    grid = graph.grid
    if side in ("top", "bottom"):
        if len(shape) != 2:
            raise ValueError("A surface grid has only lateral dispersion boundaries")
        k = 0 if side == "top" else shape[0]-1
        return (k*grid.n+np.arange(grid.n), (grid.n,), grid.areas, .5*graph.thickness[k])
    ids, span = graph.boundary(side)
    axis = int(side in ("south", "north"))
    owner = ids+grid.n*np.arange(len(graph.thickness))[:, None]
    shape = owner.shape if len(shape) == 2 else ids.shape
    area = span*graph.thickness[:, ids]
    distance = .5*np.broadcast_to(grid.widths[ids, axis], owner.shape)
    return owner.ravel(), shape, area.ravel(), distance.ravel()


@wp.kernel
def _load(g: Connections, transfer: wp.array(dtype=wp.float64),
          start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
          incoming: wp.array(dtype=wp.float64), outgoing: wp.array(dtype=wp.float64),
          extra: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
          old: wp.array(dtype=wp.float64), carry: wp.array(dtype=wp.float64),
          rhs: wp.array(dtype=wp.float64), diag: wp.array(dtype=wp.float64),
          retained: wp.array(dtype=wp.float64), mixture: int, normal: wp.array(dtype=wp.float64),
          tolerance: wp.float64, invalid: wp.array(dtype=wp.int32),
          forcing: wp.array(dtype=wp.vec4d), bulk: wp.array(dtype=wp.float64),
          transmitted: wp.array(dtype=wp.float64), sink: wp.array(dtype=wp.float64),
          capacities: wp.array(dtype=wp.vec4d), candidate: wp.array(dtype=wp.float64)):
    i = wp.tid()
    # Validate the exact arrays consumed by this launch. A receipt may be
    # shared by several tracers and its device buffers remain mutable.
    available = start[i]+incoming[i]
    removed = end[i]+outgoing[i]
    residual = (end[i]-start[i])+(outgoing[i]-incoming[i])
    # Accumulate the diagonal during the same CSR walk as validation.
    exported = wp.float64(0.)
    traffic = available+removed
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        q = transfer[wp.abs(k)-1]
        out = wp.where(k > 0, q, -q)
        residual += out
        traffic += wp.abs(q)
        if normal.shape[0] > 0:
            back = normal[wp.abs(k)-1]
            if not wp.isfinite(back) or back < wp.float64(0.):
                wp.atomic_max(invalid, 0, 1)
            exported += back
        exported += wp.max(wp.float64(0.), out)
    if (not wp.isfinite(traffic) or not wp.isfinite(residual)
            or wp.min(wp.min(start[i], end[i]), wp.min(incoming[i], outgoing[i])) < wp.float64(0.)
            or wp.abs(residual) > tolerance+wp.float64(3.e-14)*traffic):
        wp.atomic_max(invalid, 0, 1)
    candidate[i] = old[i]
    rhs[i] = (start[i]+extra[i])*old[i] + carry[i] + source[i]*incoming[i]
    volume = end[i]+extra[i]
    removal = outgoing[i]
    if transmitted.shape[0] > 0:
        removal = transmitted[i]
    if capacities.shape[0] > 0:
        capacities[i] = wp.vec4d(start[i]+extra[i], volume, incoming[i], removal)
    if forcing.shape[0] > 0:
        # Independent load, conductance and conductance times exterior value.
        f = forcing[i]
        density = volume/bulk[i]
        # f[3] is depth-integrated only after obtaining the accepted
        # water elevation above the bed. Exclude solid thermal capacity.
        rhs[i] += f[0]+density*f[2]+end[i]/bulk[i]*f[3]
        removal += density*f[1]
    sink[i] = removal
    diag[i] = volume+removal
    retained[i] = wp.float64(0.)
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
        if check != 0:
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
def _begin_sweeps(repeat: wp.array(dtype=wp.int32), progress: wp.array(dtype=wp.float64),
                  rtol: wp.float64, atol: wp.float64, maxiter: wp.float64):
    # Per-call values must not be baked into the cached graph.
    repeat[0] = 1
    progress[0] = wp.float64(0.)
    progress[1] = wp.float64(0.)
    progress[2] = rtol
    progress[3] = atol
    progress[4] = maxiter


@wp.kernel
def _check_sweeps(repeat: wp.array(dtype=wp.int32), progress: wp.array(dtype=wp.float64),
                  report: wp.array(dtype=wp.float64)):
    count = report[7]+wp.float64(4.)
    converged = progress[0] <= progress[3]+progress[2]*progress[1]
    exhausted = count >= progress[4]
    report[7] = wp.where(exhausted and not converged, wp.float64(-1.), count)
    repeat[0] = wp.where(converged or exhausted, 0, 1)
    progress[0] = wp.float64(0.)
    progress[1] = wp.float64(0.)


@wp.func
def _limited_mass(g: Connections, i: int, flux: wp.array(dtype=wp.float64),
                  ratios: wp.array(dtype=wp.vec2d), withdrawal: wp.float64):
    change = -withdrawal
    r = ratios[i]
    for p in range(g.offsets[i], g.offsets[i+1]):
        k = g.edges[p]
        e = wp.abs(k)-1
        j = wp.where(k > 0, g.right[e], g.left[e])
        out = wp.where(k > 0, flux[e], -flux[e])
        other = ratios[j]
        fraction = wp.where(out > wp.float64(0.), wp.min(r[1], other[0]), wp.min(r[0], other[1]))
        change -= fraction*out
    return change


@wp.kernel
def _ledger(c: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
            outgoing: wp.array(dtype=wp.float64), extra: wp.array(dtype=wp.float64),
            rhs: wp.array(dtype=wp.float64), retained: wp.array(dtype=wp.float64),
            old: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
            injected: wp.array(dtype=wp.float64), report: wp.array(dtype=wp.float64), lanes: int,
            invalid: wp.array(dtype=wp.int32), g: Connections, flux: wp.array(dtype=wp.float64),
            ratios: wp.array(dtype=wp.vec2d), withdrawal: wp.array(dtype=wp.float64), check_bounds: int):
    i = wp.tid()
    if i == 0:
        report[6] = wp.float64(invalid[0])
    inventory = wp.float64(0.)
    export = wp.float64(0.)
    supplied = wp.float64(0.)
    low = wp.float64(0.)
    high = wp.float64(0.)
    bound = wp.float64(0.)
    if i < c.shape[0]:
        capacity = end[i]+extra[i]
        predictor = c[i]
        value = predictor
        if retained[i] > wp.float64(0.):
            retained[i] = predictor
            value = wp.float64(0.)
        export = value*outgoing[i]
        if ratios.shape[0] > 0:
            # The limiter reads only frozen face and ratio data, so the
            # final update and accounting can share this cell pass.
            export += withdrawal[i]
            if capacity > wp.float64(0.):
                value += _limited_mass(g, i, flux, ratios, withdrawal[i])/capacity
            else:
                value = wp.float64(0.)
        c[i] = value
        outgoing[i] = export
        inventory = value*capacity+retained[i]
        supplied = rhs[i]
        if check_bounds != 0:
            # Check both the dispersive predictor and the corrected value
            # without a second copy of the entire concentration field.
            low, high = value, value
            if capacity > wp.float64(0.):
                low, high = wp.min(value, predictor), wp.max(value, predictor)
            bound = old[i]
            if injected[i] > wp.float64(0.):
                bound = wp.max(bound, source[i])
    if lanes > 1:
        inventory = wp.tile_sum(wp.tile(inventory))[0]
        export = wp.tile_sum(wp.tile(export))[0]
        supplied = wp.tile_sum(wp.tile(supplied))[0]
        if check_bounds != 0:
            low = wp.tile_min(wp.tile(low))[0]
            high = wp.tile_max(wp.tile(high))[0]
            bound = wp.tile_max(wp.tile(bound))[0]
    if i % lanes == 0:
        wp.atomic_add(report, 0, inventory)
        wp.atomic_add(report, 1, export)
        wp.atomic_add(report, 2, supplied)
        if check_bounds != 0:
            wp.atomic_min(report, 3, low)
            wp.atomic_max(report, 4, high)
            wp.atomic_max(report, 5, bound)


class LeafTransport:
    """Conservative advection and scalar dispersion using accepted leaf transfers.

    The default MUSCL scheme applies a bounded second-order midpoint
    correction in wet cells. Select "upwind" for the implicit donor mixture.

    An additional immobile capacity in water-equivalent m³ allows passive heat
    with a shared temperature. Dispersion is in m²/s. State stays on the device.
    """

    def __init__(self, graph, shape, initial, time_s, *, capacity_m3=0., signed=False,
                 advection=DEFAULT_LOCAL_ADVECTION, linear_preconditioner="auto"):
        enabled(linear_preconditioner, graph.device)
        self.linear_preconditioner = linear_preconditioner
        self.advection = advection
        self._muscl = None
        self._empty_limits = wp.empty(0, dtype=wp.vec2d, device=graph.device)
        self._empty_capacities = wp.empty(0, dtype=wp.vec4d, device=graph.device)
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
        self._counter = None
        self._empty_forcing = wp.empty(0, dtype=wp.vec4d, device=graph.device)
        self._sink = graph.empty()
        self._exported = wp.zeros_like(self.values)
        self.rhs, self.source, self._candidate, self._next_retained = (graph.empty() for _ in range(4))
        self.totals = wp.zeros(8, dtype=wp.float64, device=graph.device)
        self._cpu_mixture = None
        self._progress = graph.empty(5)
        self._repeat = wp.empty(1, dtype=wp.int32, device=graph.device)
        self._device_loop = graph.device.is_cuda and wp.is_conditional_graph_supported()
        self._invalid = wp.zeros(1, dtype=wp.int32, device=graph.device)

    @property
    def advection(self):
        return self._advection

    @advection.setter
    def advection(self, scheme):
        if scheme not in ("upwind", "muscl"):
            raise ValueError("Choose advection='upwind' or 'muscl'")
        self._advection = scheme

    def exported_mass(self):
        """Last accepted external exports per cell, in mass or heat budget units."""
        return self._exported.numpy().reshape(self.shape).copy()

    def concentration(self):
        return self.values.numpy().reshape(self.shape).copy()

    def advance(self, receipt, *, inflow=0., dispersion=0., mass_loading=None,
                dispersion_boundaries=None, rtol=1.e-12, atol=1.e-14, maxiter=1000):
        """Replay a receipt with mixed inflow values and optional mass per cell.

        dispersion_boundaries maps cardinal sides to exterior concentrations.
        A missing side has zero dispersive flux.
        """
        return self._advance(receipt, inflow, dispersion, mass_loading, dispersion_boundaries,
                             rtol, atol, maxiter)

    def _advance(self, receipt, inflow, dispersion, mass_loading, dispersion_boundaries,
                 rtol, atol, maxiter, edge_loading=None):
        g = self.graph
        if (not isinstance(receipt, LeafWaterReceipt) or receipt.graph is not g
                or receipt.start_time_s != self.time_s):
            raise ValueError("Receipt grid or start time differs from transport state")
        if not math.isfinite(dispersion) or dispersion < 0.:
            raise ValueError("Expected nonnegative scalar dispersion")
        self._set_inflow(inflow)
        forcing = self._empty_forcing
        if mass_loading is not None or dispersion_boundaries or edge_loading is not None:
            data = np.zeros((g.n, 4))
            if edge_loading is not None:
                data[:, 3] = edge_loading
            if mass_loading is not None:
                data[:, 0] = field(mass_loading, self.shape, "loading", nonnegative=not self.signed)
            for side, value in (dispersion_boundaries or {}).items():
                if dispersion == 0.:
                    raise ValueError("Boundary values require positive dispersion")
                ids, shape, area, distance = _boundary_faces(g, self.shape, side)
                exterior = field(value, shape, "boundary value", nonnegative=not self.signed)
                weight = dispersion*receipt.duration_s*area/distance
                data[ids, 1] += weight
                data[ids, 2] += weight*exterior
            forcing = wp.array(data, dtype=wp.vec4d, device=g.device)
        return self._advance_prepared(receipt, dispersion, rtol, atol, maxiter, forcing=forcing)

    def _set_inflow(self, inflow):
        if np.isscalar(inflow):
            if not math.isfinite(inflow) or (not self.signed and inflow < 0.):
                raise ValueError("Invalid inflow")
            self.source.fill_(float(inflow))
        else:
            self.source.assign(field(inflow, self.shape, "inflow", nonnegative=not self.signed))

    def _sweeps(self, count, normal):
        g = self.graph
        size, lanes = reduction_size(g.n, g.device)
        old, new = self._candidate, self._work
        for i in range(count):
            wp.launch(_upwind, dim=size, block_dim=lanes, device=g.device, inputs=[
                g.conn, self._adv, normal, self.rhs, self._diag, old, new,
                self._progress, int(i == count-1), lanes])
            old, new = new, old
        if count % 2:
            wp.copy(self._candidate, old)

    def _iteration_batch(self, normal):
        self._sweeps(4, normal)
        wp.launch(_check_sweeps, dim=1, device=self.graph.device,
                  inputs=[self._repeat, self._progress, self.totals])

    def _solve_upwind(self, rtol, atol, maxiter, normal):
        device = self.graph.device
        if self._device_loop and maxiter % 4 == 0:
            # Read the iteration count with the final ledger. A failed solve
            # only touches candidate buffers and cannot commit a tracer.
            wp.launch(_begin_sweeps, dim=1, device=device,
                      inputs=[self._repeat, self._progress, rtol, atol, float(maxiter)])
            key = self._candidate.ptr, normal.ptr, "loop"
            if key not in self._graphs:
                with wp.ScopedCapture(device=device) as capture:
                    wp.capture_while(self._repeat, self._iteration_batch, normal=normal)
                self._graphs[key] = capture.graph
            wp.capture_launch(self._graphs[key])
            return 0

        if not device.is_cuda:
            if self._cpu_mixture is None:
                from ._leaf_cpu import CpuMixture
                self._cpu_mixture = CpuMixture(self.graph)
            return self._cpu_mixture.solve(self, normal, rtol, atol, maxiter)

        # Older drivers and a final partial batch retain the same
        # four-sweep convergence check and exact user iteration cap.
        for start in range(0, maxiter, 4):
            count = min(4, maxiter-start)
            self._progress.zero_()
            if count == 4:
                # The two candidate buffers alternate after each committed step.
                key = self._candidate.ptr, normal.ptr
                if key not in self._graphs:
                    with wp.ScopedCapture(device=device) as capture:
                        self._sweeps(count, normal)
                    self._graphs[key] = capture.graph
                wp.capture_launch(self._graphs[key])
            else:
                self._sweeps(count, normal)
            change, magnitude = self._progress.numpy()[:2]
            if change <= atol+rtol*magnitude:
                return start+count
        raise ArithmeticError("Local upwind solve failed. Reduce the interval or increase maxiter.")

    def _advance_prepared(self, receipt, dispersion, rtol, atol, maxiter, *,
                          forcing=None, transmitted=None):
        """Advance after validation and preparation of the inflow field on device."""
        if (isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not math.isfinite(rtol)
                or not math.isfinite(atol) or rtol < 0. or atol < 0. or max(rtol, atol) == 0.):
            raise ValueError("Invalid linear solver controls")
        g = self.graph
        if forcing is None:
            forcing = self._empty_forcing
        if transmitted is None:
            transmitted = self._zero
        corrected = self.advection == "muscl"
        if corrected and self._muscl is None:
            from ._leaf_muscl import MidpointMUSCL
            self._muscl = MidpointMUSCL(g)
        capacities = self._muscl.volume if corrected else self._empty_capacities
        candidate, retained = self._candidate, self._next_retained
        if self._adv is not receipt.face_volumes:
            wp.copy(self._adv, receipt.face_volumes)
        counter = self._zero
        if receipt.counterflow_m3 is not None and g.m:
            # Reuse a stable address for captured upwind sweeps. Two
            # opposing donor fluxes are a net flux plus symmetric mixing.
            if self._counter is None:
                self._counter = g.empty(g.m)
            counter = self._counter
            if counter is not receipt.counterflow_m3:
                wp.copy(counter, receipt.counterflow_m3)
        diffuse = bool(dispersion and g.m)
        if diffuse:
            if self.op is None:
                self.op = FaceOperator(g, g.stencil(), adv=self._adv, diag=self._diag,
                                       linear_preconditioner=self.linear_preconditioner)
                self.fraction = g.fraction
            self.op.counter = counter
            wp.launch(_coeff, dim=g.m, device=g.device, inputs=[
                g.conn, self.fraction, g.volumes, receipt.water_end, self.extra,
                receipt.duration_s*dispersion, self.op.scale])

        size, lanes = reduction_size(g.n, g.device)
        self._invalid.zero_()
        it, limited, normal = 0, False, counter
        while True:
            self.totals.zero_()
            mixture = limited or not diffuse
            wp.launch(_load, dim=g.n, device=g.device, inputs=[
                g.conn, self._adv, receipt.water_start, receipt.water_end, receipt.injection,
                receipt.extraction, self.extra, self.source, self.values, self.retained,
                self.rhs, self._diag, retained, int(mixture), normal, receipt.tolerance_m3, self._invalid,
                forcing, g.volumes, transmitted, self._sink, capacities, candidate])
            if mixture:
                it += self._solve_upwind(rtol, atol, maxiter, normal)
            else:
                it += self.op.solve(self.rhs, candidate, rtol=rtol, atol=atol, maxiter=maxiter)
            if corrected:
                # Only hydraulic counterflow is advected. The fallback
                # dispersion conductance in normal is already implicit.
                self._muscl.apply(self, counter)
            wp.launch(_ledger, dim=size, block_dim=lanes, device=g.device, inputs=[
                candidate, receipt.water_end, self._sink, self.extra, self.rhs,
                retained, self.values, self.source, receipt.injection, self.totals, lanes, self._invalid,
                g.conn, self._muscl.correction if corrected else self._zero,
                self._muscl.bounds if corrected else self._empty_limits, self._work,
                int(not mixture and not self.signed)])
            total, exported, supplied, minimum, maximum, bound, invalid, sweeps = self.totals.numpy()
            if invalid:
                raise ArithmeticError("Invalid or unbalanced water receipt")
            if sweeps < 0:
                raise ArithmeticError("Local upwind solve failed. Reduce the interval or increase maxiter.")
            it += int(sweeps)
            error = float(total+exported-supplied)
            if not np.isfinite(error):
                raise ArithmeticError("Nonfinite transport budget")
            if (mixture or self.signed or (minimum >= 0. and
                    (forcing.size or transmitted.size or maximum <= bound+10.*(atol+rtol*bound)))):
                break
            # Tangential corrections can create extrema at a sharp front.
            # Re-solve with the positive primary pair on each face. Clipping
            # the concentrations directly would introduce a mass defect.
            limited, normal = True, self.op.flux
            wp.launch(_normal, dim=g.m, device=g.device, inputs=[
                self.op.scale, self.op.stencil.primary, counter, normal])
        self._commit_candidate(receipt.duration_s)
        return dict(mass_error=error, inventory=float(total), supplied=float(supplied),
                    exported=float(exported), iterations=it,
                    limited_dispersion=limited)


    def _commit_candidate(self, duration_s):
        self._exported, self._sink = self._sink, self._exported
        self.values, self._candidate = self._candidate, self.values
        self.retained, self._next_retained = self._next_retained, self.retained
        self.time_s += duration_s


class LeafHeat(LeafTransport):
    """Passive sensible heat in water-equivalent units, including immobile capacity."""

    def __init__(self, graph, shape, initial, time_s, *, solid_capacity_m3=0.,
                 advection=DEFAULT_LOCAL_ADVECTION, linear_preconditioner="auto"):
        super().__init__(graph, shape, initial, time_s, capacity_m3=solid_capacity_m3,
                         signed=True, advection=advection, linear_preconditioner=linear_preconditioner)

    def temperature(self):
        return self.concentration()

    def advance(self, receipt, *, inflow=0., dispersion=0., power_w=None,
                temperature_boundaries=None, heat_flux=None, water_capacity=4.18e6,
                rtol=1.e-12, atol=1.e-14, maxiter=1000):
        """Add cell power in W and inward boundary heat flux in W/m².

        water_capacity is the volumetric heat capacity in J/(m³ K).
        """
        if not math.isfinite(water_capacity) or water_capacity <= 0.:
            raise ValueError("Expected positive volumetric water heat capacity")
        if not isinstance(receipt, LeafWaterReceipt):
            raise ValueError("Expected a water receipt")
        power, edge = None, None
        factor = receipt.duration_s/water_capacity
        if power_w is not None:
            power = field(power_w, self.shape, "power")*factor
        for side, value in (heat_flux or {}).items():
            if side in (temperature_boundaries or {}):
                raise ValueError("Choose a temperature or heat flux per side")
            if side in ("top", "bottom"):
                if power is None:
                    power = np.zeros(self.shape)
                power += self.graph.grid.areas*factor*field(value, self.shape, "heat flux")
            else:
                if edge is None:
                    edge = np.zeros(self.shape)
                ids, shape, span, _ = _boundary_faces(self.graph, self.shape, side)
                edge[ids] += factor*span*field(value, shape, "heat flux")
        return self._advance(receipt, inflow, dispersion, power, temperature_boundaries,
                             rtol, atol, maxiter, edge)
