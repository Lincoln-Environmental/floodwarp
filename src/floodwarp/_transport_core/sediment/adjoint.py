# SPDX-License-Identifier: AGPL-3.0-only
"""Fixed-step differential for conservative finite-bed sediment transport."""

from __future__ import annotations

from ..transport.adjoint import TransportStep
from ..transport.warp_transient import _implicit_inventory, _mass_blend
from .warp_backend import (
    WarpSedimentBackend, _exchange, _expm1, _log1p, wp,
)


@wp.kernel
def _erosion(
    shear: wp.array(dtype=wp.float64), coefficient: wp.array(dtype=wp.float64),
    critical: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    dtau: wp.array(dtype=wp.float64), dc: wp.array(dtype=wp.float64),
    dcritical: wp.array(dtype=wp.float64), output: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    result = wp.float64(0.0)
    if active[i] != 0 and shear[i] > critical[i]:
        ratio = shear[i] / critical[i]
        dratio = (dtau[i] - ratio * dcritical[i]) / critical[i]
        result = area[i] * ((ratio - wp.float64(1.0)) * dc[i] + coefficient[i] * dratio)
    output[i] = result


@wp.func
def _response(k: wp.float64, t: wp.float64):
    # f = integral_0^t exp(-k*s) ds. Its continuous derivative avoids the
    # cancellation of (t*exp(-k*t) - f)/k in the vanishing-settling limit.
    x = k * t
    a = wp.exp(-x)
    f = t
    if k > wp.float64(0.0):
        f = -_expm1(-x) / k
    derivative = wp.float64(0.0)
    if x < wp.float64(1.0e-3):
        derivative = t * t * (
            wp.float64(-0.5) + x * (
                wp.float64(1.0 / 3.0) + x * (
                    wp.float64(-1.0 / 8.0) + x * (
                        wp.float64(1.0 / 30.0) - x / wp.float64(144.0)
                    )
                )
            )
        )
    else:
        derivative = (a * t - f) / k
    return a, f, derivative


@wp.kernel
def _exchange_direction(
    suspended: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64), settling: wp.array(dtype=wp.float64),
    potential: wp.array(dtype=wp.float64), duration: wp.float64,
    ds: wp.array(dtype=wp.float64), db: wp.array(dtype=wp.float64),
    dw: wp.array(dtype=wp.float64), dv: wp.array(dtype=wp.float64),
    de: wp.array(dtype=wp.float64),
    suspended_out: wp.array(dtype=wp.float64), bed_out: wp.array(dtype=wp.float64),
    eroded_out: wp.array(dtype=wp.float64), deposited_out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    zero = wp.float64(0.0)
    inventory = suspended[i] + bed[i]
    total = ds[i] + db[i]
    eroded = zero
    value = zero
    if water[i] > zero:
        rate = potential[i]
        k = settling[i] / water[i]
        dk = (dv[i] - k * dw[i]) / water[i]
        exhausted = False
        t = duration
        if rate > k * inventory:
            hit = wp.float64(0.0)
            if k == zero:
                hit = bed[i] / rate
            else:
                hit = _log1p(k * bed[i] / (rate - k * inventory)) / k
            if hit <= duration:
                t = hit
                exhausted = True
        a, f, df = _response(k, t)
        free = a * ds[i] + f * de[i] + (rate * df - t * a * suspended[i]) * dk
        eroded = t * de[i]
        value = free
        if exhausted:
            # S(hit) = inventory implies (rate-k*inventory)*d_hit =
            # d_inventory - dS_fixed_time. This form never divides by a
            # nearly stationary net rate at exhaustion.
            value = total
            eroded = eroded + total - free + (duration - t) * (inventory * dk + k * total)
    suspended_out[i] = value
    bed_out[i] = total - value
    eroded_out[i] = eroded
    deposited_out[i] = ds[i] + eroded - value


@wp.kernel
def _sum(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
         output: wp.array(dtype=wp.float64)):
    i = wp.tid()
    output[i] = a[i] + b[i]


class SedimentStep(TransportStep):
    """Differentiate the settling/erosion half-steps and interposed transport.

    The settling control is velocity times near-bed factor times horizontal
    area. Bed inventory is cell mass. Erosion uses the prescribed shear law,
    with zero response below and at the erosion threshold.
    """

    backend_type = WarpSedimentBackend

    @classmethod
    def from_interval(cls, solver, interval, *, bed_shear_stress=0.0):
        if solver.backend_name != "warp" or not isinstance(solver.backend, cls.backend_type):
            raise TypeError("Initialise the native Warp sediment solver first")
        solver.backend.save_shear()
        try:
            solver.backend.set_shear(bed_shear_stress)
            return super().from_interval(solver, interval)
        finally:
            solver.backend.restore_shear()

    def _before(self, b, water, dm, dw):
        mass = wp.clone(b.mass)
        bed = wp.clone(b.bed_mass)
        self._settling = wp.clone(b.settling_volume_rate)
        self._potential = wp.clone(b.potential_erosion_rate)
        self._duration = wp.float64(0.5 * float(self.dt))
        self._dv = self._input("settling_volume_rate", self._settling)
        self._de = self._op(
            _erosion, self.n,
            [wp.clone(b.bed_shear), wp.clone(b.erosion_coefficient),
             wp.clone(b.critical_shear_stress), b.area, b.active],
            [self._input("bed_shear", b.bed_shear),
             self._input("erosion_coefficient", b.erosion_coefficient),
             self._input("critical_shear_stress", b.critical_shear_stress)],
        )
        args = [mass, bed, water, self._settling, self._potential, self._duration]
        before = wp.empty_like(mass)
        wp.launch(_exchange, dim=self.n, device=self.device, inputs=args,
                  outputs=[before, wp.empty_like(bed), wp.empty_like(bed), wp.empty_like(bed)])
        concentration = wp.empty_like(mass)
        b._concentration(before, water, concentration)
        ds, self._db, self._eroded, self._deposited = self._op(
            _exchange_direction, self.n, args,
            [dm, self._input("bed_mass", bed), dw, self._dv, self._de], 4,
        )
        return before, concentration, ds

    def _after(self, b, mass, water, dm, dw):
        before = wp.empty_like(mass)
        if self.method == "backward_euler":
            # The exchange kernel overwrote candidate mass. Reapply only
            # the production inventory extraction, with the solved auxiliary.
            wp.launch(_implicit_inventory, dim=self.n, device=self.device,
                      inputs=[b._krylov.solution, mass, water, b.active, b.retained_rows,
                              b.cell_faces, b.source, b.extraction, b.flux, b.timestep],
                      outputs=[before])
        else:
            wp.launch(_mass_blend, dim=self.n, device=self.device,
                      inputs=[mass, b.stage_two_mass], outputs=[before])
        ds, db, eroded, deposited = self._op(
            _exchange_direction, self.n,
            [before, wp.clone(b.intermediate_bed), water,
             self._settling, self._potential, self._duration],
            [dm, self._db, dw, self._dv, self._de], 4,
        )
        self.values["bed_mass"] = wp.clone(b.candidate_bed)
        self.outputs["bed_mass"] = db
        for name, a, z, da, dz in (
            ("erosion", b.first_erosion, b.last_erosion, self._eroded, eroded),
            ("deposition", b.first_deposition, b.last_deposition, self._deposited, deposited),
        ):
            self.values[name] = wp.empty_like(a)
            wp.launch(_sum, dim=self.n, device=self.device, inputs=[a, z], outputs=[self.values[name]])
            self.outputs[name] = self._op(_sum, self.n, [], [da, dz])
        return ds
