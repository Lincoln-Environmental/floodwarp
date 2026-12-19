"""Suspended load and finite bed stock on accepted local surface intervals."""

import numpy as np
import warp as wp

from ._transport_core.sediment.warp_backend import _exchange, _manning_shear_value
from .leaf_transport import DEFAULT_LOCAL_ADVECTION, LeafTransport, LeafWaterReceipt, field, reduction_size

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _endpoint_shear(first: wp.array(dtype=wp.vec3d), last: wp.array(dtype=wp.vec3d),
                    roughness: wp.array(dtype=wp.float64), gravity: wp.float64, dry: wp.float64,
                    shear: wp.array(dtype=wp.float64)):
    i = wp.tid()
    rho = wp.float64(1000.)
    shear[i] = wp.float64(.5)*(
        _manning_shear_value(first[i], roughness[i], rho, gravity, dry)
        + _manning_shear_value(last[i], roughness[i], rho, gravity, dry))


def endpoint_shear(solver):
    """Mean Manning bed shear at the two accepted endpoints, in Pa."""
    g = solver.graph
    shear = g.empty()
    wp.launch(_endpoint_shear, dim=g.n, device=g.device, inputs=[
        solver._backup[0], solver.cells.q, solver.cells.roughness, solver.gravity, solver.dry_depth, shear])
    return shear


@wp.kernel
def _prepare(concentration: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
             shear: wp.array(dtype=wp.float64), erosion: wp.array(dtype=wp.float64),
             critical: wp.array(dtype=wp.float64), outgoing: wp.array(dtype=wp.float64),
             down: wp.array(dtype=wp.float64), transmission: wp.array(dtype=wp.float64),
             mass: wp.array(dtype=wp.float64), potential: wp.array(dtype=wp.float64),
             sink: wp.array(dtype=wp.float64)):
    i = wp.tid()
    mass[i] = concentration[i]*water[i]
    potential[i] = erosion[i]*wp.max(wp.float64(0.), shear[i]/critical[i]-wp.float64(1.))
    infiltration = wp.max(down[i], wp.float64(0.))
    sink[i] = (outgoing[i]-infiltration)+transmission[i]*infiltration


@wp.kernel
def _divide(mass: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
            concentration: wp.array(dtype=wp.float64)):
    i = wp.tid()
    concentration[i] = wp.float64(0.)
    if water[i] > wp.float64(0.):
        concentration[i] = mass[i]/water[i]


@wp.kernel
def _recover(c: wp.array(dtype=wp.float64), water: wp.array(dtype=wp.float64),
             residue: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64)):
    i = wp.tid()
    mass[i] = c[i]*water[i]+residue[i]


@wp.kernel
def _sum_mass(suspended: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
              inflow: wp.array(dtype=wp.float64), injection: wp.array(dtype=wp.float64),
              totals: wp.array(dtype=wp.float64), offset: int, lanes: int):
    i = wp.tid()
    a, b = wp.float64(0.), wp.float64(0.)
    if i < suspended.shape[0]:
        a = suspended[i]
        b = bed[i]
        if offset == 0:
            a += inflow[i]*injection[i]
    if lanes > 1:
        a = wp.tile_sum(wp.tile(a))[0]
        b = wp.tile_sum(wp.tile(b))[0]
    if i % lanes == 0:
        wp.atomic_add(totals, offset, a)
        wp.atomic_add(totals, offset+1, b)


class LocalSediment:
    """Exact half-step bed exchanges around conservative upwind or MUSCL transport.

    Concentrations are kg/m³. The bed is in kg/m². The potential erosion
    rate is the excess-shear coefficient in kg/m²/s times max(tau/tau_c-1, 0).
    Hydraulic bed elevations remain fixed.
    """

    def __init__(self, solver, initial_concentration=0., *, bed_inventory=0.,
                 settling_velocity=0., near_bed_factor=1., erosion_coefficient=0.,
                 critical_shear_stress=1., advection=DEFAULT_LOCAL_ADVECTION,
                 linear_preconditioner="auto"):
        g = self.graph = solver.graph
        self.time_s = solver.time

        def parameter(x, name):
            return field(x, g.n, name, nonnegative=True)

        area = g.grid.areas
        critical = parameter(critical_shear_stress, "critical shear")
        if np.any(critical <= 0.):
            raise ValueError("Expected positive critical shear")
        self.critical = g.upload(critical)
        self.erosion = g.upload(area*parameter(erosion_coefficient, "erosion coefficient"))
        self.settling = g.upload(area*parameter(settling_velocity, "settling velocity")
                                 * parameter(near_bed_factor, "near-bed factor"))
        self.values = g.upload(parameter(initial_concentration, "initial concentration"))
        self._bed = g.upload(area*parameter(bed_inventory, "bed inventory"))
        self._advect = LeafTransport(g, (g.n,), 0., self.time_s, advection=advection,
                        linear_preconditioner=linear_preconditioner)
        self._mass, self._mobile, self._intermediate, self._candidate = (g.empty() for _ in range(4))
        self._potential, self._sink, self._fraction = (g.empty() for _ in range(3))
        self._eroded, self._deposited, self._next = (g.empty() for _ in range(3))
        self._totals = g.empty(6)
        solver._record_shear = True

    def concentration(self):
        return self.values.numpy().copy()

    def bed_inventory(self):
        return self._bed.numpy()/self.graph.grid.areas

    def advance(self, receipt, *, inflow=0., dispersion=0., bed_shear_pa=None,
                infiltration_transmission=0., maxiter=1000):
        g, t = self.graph, self._advect
        if (not isinstance(receipt, LeafWaterReceipt) or receipt.graph is not g
                or receipt.start_time_s != self.time_s or receipt.interface_m3 is None):
            raise ValueError("Expected the next surface receipt for this sediment state")
        if not np.isfinite(dispersion) or dispersion < 0.:
            raise ValueError("Expected nonnegative dispersion")
        fraction = np.asarray(infiltration_transmission, dtype=float)
        if not np.all((fraction >= 0.) & (fraction <= 1.)):
            raise ValueError("Infiltration transmission must lie in [0, 1]")
        if fraction.ndim == 0:
            self._fraction.fill_(float(fraction))
        else:
            self._fraction.assign(field(fraction, g.n, "transmission"))
        shear = receipt.bed_shear_pa
        if bed_shear_pa is not None:
            shear = g.upload(field(bed_shear_pa, g.n, "bed shear", nonnegative=True))
        if shear is None:
            raise ValueError("Create sediment before taking the step or supply bed_shear_pa")

        def launch(kernel, *args):
            wp.launch(kernel, dim=g.n, device=g.device, inputs=list(args))

        self._totals.zero_()
        size, lanes = reduction_size(g.n, g.device)

        def accumulate(a, b, offset):
            wp.launch(_sum_mass, dim=size, block_dim=lanes, device=g.device, inputs=[
                a, b, t.source, receipt.injection, self._totals, offset, lanes])

        dt = receipt.duration_s
        start, end = receipt.water_start, receipt.water_end
        t._set_inflow(inflow)
        launch(_prepare, self.values, start, shear, self.erosion, self.critical, receipt.extraction,
               receipt.interface_m3, self._fraction, self._mass, self._potential, self._sink)
        accumulate(self._mass, self._bed, 0)
        launch(_exchange, self._mass, self._bed, start, self.settling, self._potential, .5*dt,
               self._mobile, self._intermediate, self._eroded, self._deposited)
        accumulate(self._eroded, self._deposited, 2)
        launch(_divide, self._mobile, start, t.values)
        t.time_s = self.time_s
        t.retained.zero_()
        report = t._advance_prepared(receipt, dispersion, 1.e-12, 1.e-14, maxiter, transmitted=self._sink)
        launch(_recover, t.values, end, t.retained, self._mass)
        launch(_exchange, self._mass, self._intermediate, end, self.settling, self._potential, .5*dt,
               self._mobile, self._candidate, self._eroded, self._deposited)
        accumulate(self._eroded, self._deposited, 2)
        launch(_divide, self._mobile, end, self._next)
        accumulate(self._mobile, self._candidate, 4)
        supplied, original_bed, erosion, deposition, suspended, bed = self._totals.numpy()
        error = suspended+bed+report["exported"]-supplied-original_bed
        if not np.isfinite(error+erosion+deposition):
            raise ArithmeticError("Nonfinite sediment exchange")
        self.values, self._next = self._next, self.values
        self._bed, self._candidate = self._candidate, self._bed
        self.time_s += dt
        return dict(suspended_mass=float(suspended), bed_mass=float(bed),
                    erosion=float(erosion), deposition=float(deposition),
                    exported=report["exported"], mass_error=float(error))
