# SPDX-License-Identifier: AGPL-3.0-only
"""Device-resident sediment exchange around the existing Warp transport stages.

This extends the transport Warp components with their component licences and
provenance unchanged; see THIRD_PARTY_NOTICES.md. Exchange formulas are derived
directly from the stated local sediment mass equations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..transport.solver import _CompensatedSum
from ..particles.warp_backend import _expm1, _log1p
from ..transport.warp_transient import (
    WarpTransientTransportBackend,
    _concentration_from_mass,
    wp,
)

_CHUNK = 256
_COUNT = 10


@wp.kernel
def _exchange(
    suspended: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    water: wp.array(dtype=wp.float64),
    settling: wp.array(dtype=wp.float64),
    potential: wp.array(dtype=wp.float64),
    duration: wp.float64,
    output_suspended: wp.array(dtype=wp.float64),
    output_bed: wp.array(dtype=wp.float64),
    erosion: wp.array(dtype=wp.float64),
    deposition: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    s0 = suspended[cell]
    b0 = bed[cell]
    inventory = s0 + b0
    s1 = s0
    b1 = b0
    eroded = wp.float64(0.0)
    deposited = wp.float64(0.0)
    if water[cell] == wp.float64(0.0):
        s1 = wp.float64(0.0)
        b1 = inventory
        deposited = s0
    else:
        k = settling[cell] / water[cell]
        rate = potential[cell]
        if k == wp.float64(0.0):
            eroded = wp.min(rate * duration, b0)
            s1 = s0 + eroded
            b1 = b0 - eroded
        else:
            argument = k * duration
            removed = -_expm1(-argument)
            response = removed / k
            s1 = s0 * wp.exp(-argument) + rate * response
            eroded = rate * duration
            hit = wp.float64(0.0)
            exhausted = False
            if rate > k * inventory:
                hit = _log1p(k * b0 / (rate - k * inventory)) / k
                exhausted = hit <= duration
            if exhausted:
                eroded = rate * hit + k * inventory * (duration - hit)
                s1 = inventory
            s1 = wp.min(s1, inventory)
            remainder = duration - response
            if argument < wp.float64(1.0e-3):
                x = argument
                remainder = (
                    duration
                    * x
                    * (
                        wp.float64(0.5)
                        + x
                        * (
                            wp.float64(-1.0 / 6.0)
                            + x
                            * (
                                wp.float64(1.0 / 24.0)
                                + x * (wp.float64(-1.0 / 120.0) + x / wp.float64(720.0))
                            )
                        )
                    )
                )
            deposited = s0 * removed + rate * remainder
            if exhausted:
                deposited = eroded - b0
            b1 = inventory - s1
    output_suspended[cell] = s1
    output_bed[cell] = b1
    erosion[cell] = eroded
    deposition[cell] = deposited


@wp.kernel
def _exchange_partials(
    original: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64),
    suspended: wp.array(dtype=wp.float64),
    next_bed: wp.array(dtype=wp.float64),
    concentration: wp.array(dtype=Any),
    first_erosion: wp.array(dtype=wp.float64),
    last_erosion: wp.array(dtype=wp.float64),
    first_deposition: wp.array(dtype=wp.float64),
    last_deposition: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    count: int,
    partials: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    value = wp.float64(0.0)
    if column == 2 or column == 3:
        value = wp.float64(1.0e300)
    for cell in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        if active[cell] != 0:
            if column == 0:
                value += original[cell] + bed[cell]
            elif column == 1:
                value += suspended[cell] + next_bed[cell]
            elif column == 2:
                value = wp.min(value, wp.min(suspended[cell], next_bed[cell]))
            elif column == 3:
                value = wp.min(value, wp.float64(concentration[cell]))
            elif column == 4:
                value = wp.max(value, wp.float64(concentration[cell]))
            elif column == 5:
                value += first_erosion[cell] + last_erosion[cell]
            elif column == 6:
                value += first_deposition[cell] + last_deposition[cell]
            elif column == 7:
                value += suspended[cell]
            elif column == 8:
                value += next_bed[cell]
            else:
                if (
                    not wp.isfinite(suspended[cell])
                    or not wp.isfinite(next_bed[cell])
                    or not wp.isfinite(first_erosion[cell])
                    or not wp.isfinite(last_erosion[cell])
                    or not wp.isfinite(first_deposition[cell])
                    or not wp.isfinite(last_deposition[cell])
                ):
                    value += wp.float64(1.0)
    partials[block, column] = value


@wp.kernel
def _reduce_exchange(
    source: wp.array2d(dtype=wp.float64),
    count: int,
    output: wp.array2d(dtype=wp.float64),
):
    block, column = wp.tid()
    value = wp.float64(0.0)
    if column == 2 or column == 3:
        value = wp.float64(1.0e300)
    for row in range(block * _CHUNK, wp.min((block + 1) * _CHUNK, count)):
        if column == 2 or column == 3:
            value = wp.min(value, source[row, column])
        elif column == 4:
            value = wp.max(value, source[row, column])
        else:
            value += source[row, column]
    output[block, column] = value


@wp.kernel
def _copy_exchange(
    source: wp.array2d(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    column = wp.tid()
    output[column] = source[0, column]


@wp.kernel
def _accumulate_exchange(
    first: wp.array(dtype=wp.float64),
    last: wp.array(dtype=wp.float64),
    cumulative: wp.array(dtype=wp.float64),
):
    cell = wp.tid()
    cumulative[cell] += first[cell] + last[cell]


class WarpSedimentBackend(WarpTransientTransportBackend):
    """Persistent device inventories with compact sediment diagnostics.

    :param problem: Initial transient transport problem.
    :param area: Horizontal cell areas, m2.
    :param settling_volume_rate: Settling velocity times factor times area, m3/s.
    :param device: Warp execution device.
    :param use_cuda_graphs: Retain eligible transport graph replay by default.
    """

    def __init__(
        self,
        problem: Any,
        area: np.ndarray,
        settling_volume_rate: np.ndarray,
        device: str = "cpu",
        use_cuda_graphs: bool = True,
    ) -> None:
        super().__init__(problem, device=device, use_cuda_graphs=use_cuda_graphs)
        self.area_host = area.copy()
        self.settling_volume_rate = self._upload(settling_volume_rate, wp.float64)
        for name in (
            "potential_erosion_rate",
            "bed_mass",
            "candidate_bed",
            "intermediate_bed",
            "erosion_mass",
            "deposition_mass",
            "first_erosion",
            "last_erosion",
            "first_deposition",
            "last_deposition",
            "original_mass",
        ):
            setattr(
                self, name, wp.zeros(self.size, dtype=wp.float64, device=self._device)
            )
        self.original_concentration = wp.empty_like(self.accepted)
        self._exchange_blocks = (self.size + _CHUNK - 1) // _CHUNK
        self._exchange_partials_a = wp.zeros(
            (self._exchange_blocks, _COUNT), dtype=wp.float64, device=self._device
        )
        self._exchange_partials_b = wp.empty_like(self._exchange_partials_a)
        self._exchange_statistics = wp.zeros(
            _COUNT, dtype=wp.float64, device=self._device
        )
        self._erosion_total = _CompensatedSum()
        self._deposition_total = _CompensatedSum()
        self.suspended_total = 0.0
        self.bed_total = 0.0
        self._trial_totals = None

    def initialise_bed(self, values: np.ndarray, suspended_total: float) -> None:
        self.bed_mass.assign(values)
        wp.copy(self.candidate_bed, self.bed_mass)
        self.bed_total = float(np.sum(values, dtype=np.float64))
        self.suspended_total = float(suspended_total)

    def set_erosion(self, rate: np.ndarray) -> None:
        self.potential_erosion_rate.assign(rate)

    def checkpoint(self) -> dict[str, Any]:
        saved = super().checkpoint()
        saved.update(
            bed_mass=wp.clone(self.bed_mass),
            erosion_mass=wp.clone(self.erosion_mass),
            deposition_mass=wp.clone(self.deposition_mass),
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
        for name in ("bed_mass", "erosion_mass", "deposition_mass"):
            wp.copy(getattr(self, name), checkpoint[name])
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
        bed = self.bed_mass.numpy().copy()
        result.update(
            suspended_mass=result["solute_mass"].copy(),
            bed_mass=bed.reshape(self.shape),
            bed_inventory=(bed / self.area_host).reshape(self.shape),
            eroded_mass=self.erosion_mass.numpy().copy().reshape(self.shape),
            deposited_mass=self.deposition_mass.numpy().copy().reshape(self.shape),
        )
        return result

    def _concentration(self, mass: Any, water: Any, output: Any) -> None:
        wp.launch(
            _concentration_from_mass,
            dim=self.size,
            inputs=[mass, water, self.active, output],
            device=self._device,
        )

    def _exchange_metrics(self) -> np.ndarray:
        wp.launch(
            _exchange_partials,
            dim=(self._exchange_blocks, _COUNT),
            inputs=[
                self.original_mass,
                self.bed_mass,
                self.candidate_mass,
                self.candidate_bed,
                self.candidate,
                self.first_erosion,
                self.last_erosion,
                self.first_deposition,
                self.last_deposition,
                self.active,
                self.size,
                self._exchange_partials_a,
            ],
            device=self._device,
        )
        source = self._exchange_partials_a
        output = self._exchange_partials_b
        count = self._exchange_blocks
        while count > 1:
            next_count = (count + _CHUNK - 1) // _CHUNK
            wp.launch(
                _reduce_exchange,
                dim=(next_count, _COUNT),
                inputs=[source, count, output],
                device=self._device,
            )
            source, output = output, source
            count = next_count
        wp.launch(
            _copy_exchange,
            dim=_COUNT,
            inputs=[source, self._exchange_statistics],
            device=self._device,
        )
        return self._exchange_statistics.numpy()

    def trial_step(self, dt: float, **options: Any) -> dict[str, Any]:
        wp.copy(self.original_mass, self.mass)
        wp.copy(self.original_concentration, self.accepted)
        self._trial_totals = None
        try:
            wp.launch(
                _exchange,
                dim=self.size,
                inputs=[
                    self.original_mass,
                    self.bed_mass,
                    self.water,
                    self.settling_volume_rate,
                    self.potential_erosion_rate,
                    wp.float64(0.5 * dt),
                    self.mass,
                    self.intermediate_bed,
                    self.first_erosion,
                    self.first_deposition,
                ],
                device=self._device,
            )
            self._concentration(self.mass, self.water, self.accepted)
            metrics = super().trial_step(dt, **options)
            wp.launch(
                _exchange,
                dim=self.size,
                inputs=[
                    self.candidate_mass,
                    self.intermediate_bed,
                    self.candidate_water,
                    self.settling_volume_rate,
                    self.potential_erosion_rate,
                    wp.float64(0.5 * dt),
                    self.candidate_mass,
                    self.candidate_bed,
                    self.last_erosion,
                    self.last_deposition,
                ],
                device=self._device,
            )
            self._concentration(
                self.candidate_mass, self.candidate_water, self.candidate
            )
            values = self._exchange_metrics()
            metrics["finite"] = metrics["finite"] and bool(
                values[9] == 0.0 and np.all(np.isfinite(values))
            )
            metrics["mass_before"] = float(values[0])
            metrics["mass_after"] = float(values[1])
            metrics["minimum_mass"] = min(metrics["minimum_mass"], float(values[2]))
            metrics["minimum"] = min(metrics["minimum"], float(values[3]))
            metrics["maximum"] = max(metrics["maximum"], float(values[4]))
            metrics["dry_mass_after"] = 0.0
            self._trial_totals = (
                float(values[7]),
                float(values[8]),
                float(values[5]),
                float(values[6]),
            )
            return metrics
        finally:
            wp.copy(self.mass, self.original_mass)
            wp.copy(self.accepted, self.original_concentration)

    def accept(self) -> None:
        if self._trial_totals is None:
            raise RuntimeError("No sediment trial is pending acceptance.")
        super().accept()
        wp.copy(self.bed_mass, self.candidate_bed)
        for first, last, cumulative in (
            (self.first_erosion, self.last_erosion, self.erosion_mass),
            (self.first_deposition, self.last_deposition, self.deposition_mass),
        ):
            wp.launch(
                _accumulate_exchange,
                dim=self.size,
                inputs=[first, last, cumulative],
                device=self._device,
            )
        self.suspended_total, self.bed_total, eroded, deposited = self._trial_totals
        self._erosion_total.add(eroded)
        self._deposition_total.add(deposited)
        self._trial_totals = None
