"""Suspended and bed inventories around the existing NumPy transport stages."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..transport.cpu_transient import NumpyTransientTransportBackend
from ..transport.solver import _CompensatedSum
from .exchange import local_exchange


class NumpySedimentBackend(NumpyTransientTransportBackend):
    """Conservative finite-bed exchange with existing shared-face transport.

    :param problem: Initial transient transport problem.
    :param area: Horizontal cell areas, m2.
    :param settling_volume_rate: Settling velocity times factor times area, m3/s.
    """

    def __init__(
        self, problem: Any, area: np.ndarray, settling_volume_rate: np.ndarray
    ) -> None:
        super().__init__(problem)
        self.area = area.copy()
        self.settling_volume_rate = settling_volume_rate.copy()
        self.potential_erosion_rate = np.zeros(problem.size)
        self.bed_mass = np.zeros(problem.size)
        self.candidate_bed = np.zeros(problem.size)
        self.erosion_mass = np.zeros(problem.size)
        self.deposition_mass = np.zeros(problem.size)
        self._trial_erosion = np.zeros(problem.size)
        self._trial_deposition = np.zeros(problem.size)
        self._erosion_total = _CompensatedSum()
        self._deposition_total = _CompensatedSum()
        self.suspended_total = 0.0
        self.bed_total = 0.0
        self._trial_totals = None

    def initialise_bed(self, values: np.ndarray) -> None:
        self.bed_mass[:] = values
        self.candidate_bed[:] = values
        self.suspended_total = float(np.sum(self.mass, dtype=np.float64))
        self.bed_total = float(np.sum(values, dtype=np.float64))

    def set_erosion(self, rate: np.ndarray) -> None:
        self.potential_erosion_rate[:] = rate

    def checkpoint(self) -> dict[str, Any]:
        saved = super().checkpoint()
        saved.update(
            bed_mass=self.bed_mass.copy(),
            erosion_mass=self.erosion_mass.copy(),
            deposition_mass=self.deposition_mass.copy(),
            sediment_totals=(
                self.suspended_total,
                self.bed_total,
                self._erosion_total.total,
                self._erosion_total.compensation,
                self._deposition_total.total,
                self._deposition_total.compensation,
            ),
        )
        return saved

    def restore(self, checkpoint: dict[str, Any]) -> None:
        super().restore(checkpoint)
        self.bed_mass[:] = checkpoint["bed_mass"]
        self.erosion_mass[:] = checkpoint["erosion_mass"]
        self.deposition_mass[:] = checkpoint["deposition_mass"]
        (
            self.suspended_total,
            self.bed_total,
            self._erosion_total.total,
            self._erosion_total.compensation,
            self._deposition_total.total,
            self._deposition_total.compensation,
        ) = checkpoint["sediment_totals"]
        self._trial_totals = None

    def snapshot(self) -> dict[str, np.ndarray]:
        result = super().snapshot()
        result.update(
            suspended_mass=result["solute_mass"].copy(),
            bed_mass=self.bed_mass.reshape(self.problem.shape).copy(),
            bed_inventory=(self.bed_mass / self.area).reshape(self.problem.shape),
            eroded_mass=self.erosion_mass.reshape(self.problem.shape).copy(),
            deposited_mass=self.deposition_mass.reshape(self.problem.shape).copy(),
        )
        return result

    def trial_step(self, dt: float, **options: Any) -> dict[str, Any]:
        original_mass = self.mass.copy()
        original_concentration = self.state.copy()
        before = float(np.sum(original_mass + self.bed_mass, dtype=np.float64))
        self._trial_totals = None
        try:
            first_mass, intermediate_bed, first_erosion, first_deposition = (
                local_exchange(
                    original_mass,
                    self.bed_mass,
                    self.water_volume,
                    self.settling_volume_rate,
                    self.potential_erosion_rate,
                    0.5 * dt,
                )
            )
            self.mass[:] = first_mass
            self.state[:] = self._concentration(first_mass, self.water_volume)
            metrics = super().trial_step(dt, **options)
            suspended, bed, last_erosion, last_deposition = local_exchange(
                self.candidate_mass,
                intermediate_bed,
                self.candidate_water,
                self.settling_volume_rate,
                self.potential_erosion_rate,
                0.5 * dt,
            )
            self.candidate_mass[:] = suspended
            self.candidate_bed[:] = bed
            self.candidate[:] = self._concentration(suspended, self.candidate_water)
            self._trial_erosion[:] = first_erosion + last_erosion
            self._trial_deposition[:] = first_deposition + last_deposition
            active = self.problem.active
            metrics["finite"] = metrics["finite"] and bool(
                np.all(np.isfinite(suspended))
                and np.all(np.isfinite(bed))
                and np.all(np.isfinite(self._trial_erosion))
                and np.all(np.isfinite(self._trial_deposition))
            )
            metrics["minimum"] = min(
                metrics["minimum"], float(np.min(self.candidate[active]))
            )
            metrics["maximum"] = max(
                metrics["maximum"], float(np.max(self.candidate[active]))
            )
            metrics["minimum_mass"] = min(
                metrics["minimum_mass"],
                float(np.min(suspended[active])),
                float(np.min(bed[active])),
            )
            metrics["mass_before"] = before
            metrics["mass_after"] = float(np.sum(suspended + bed, dtype=np.float64))
            metrics["dry_mass_after"] = 0.0
            self._trial_totals = (
                float(np.sum(suspended, dtype=np.float64)),
                float(np.sum(bed, dtype=np.float64)),
                float(np.sum(self._trial_erosion, dtype=np.float64)),
                float(np.sum(self._trial_deposition, dtype=np.float64)),
            )
            return metrics
        finally:
            self.mass[:] = original_mass
            self.state[:] = original_concentration

    def accept(self) -> None:
        if self._trial_totals is None:
            raise RuntimeError("No sediment trial is pending acceptance.")
        super().accept()
        self.bed_mass[:] = self.candidate_bed
        self.erosion_mass += self._trial_erosion
        self.deposition_mass += self._trial_deposition
        self.suspended_total, self.bed_total, eroded, deposited = self._trial_totals
        self._erosion_total.add(eroded)
        self._deposition_total.add(deposited)
        self._trial_totals = None
