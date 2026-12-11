# SPDX-License-Identifier: AGPL-3.0-only
"""Device-resident sediment exchange around the existing Warp transport stages.

This extends the transport Warp components with their component licences and
provenance unchanged; see THIRD_PARTY_NOTICES.md. Exchange formulas are derived
directly from the stated local sediment mass equations.
"""

from __future__ import annotations

from dataclasses import replace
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
def _split_infiltration(
    extraction: wp.array(dtype=wp.float64),
    evaporation: wp.array(dtype=wp.float64),
    transmission: wp.array(dtype=wp.float64),
    scalar_transmission: wp.float64,
    use_scalar: int,
    output_extraction: wp.array(dtype=wp.float64),
    output_evaporation: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    fraction = scalar_transmission
    if use_scalar == 0:
        fraction = transmission[cell]
    if not wp.isfinite(fraction) or fraction < wp.float64(0.0) or fraction > wp.float64(1.0):
        wp.atomic_or(invalid, 0, 1)
    output_extraction[cell] = fraction * extraction[cell]
    output_evaporation[cell] = evaporation[cell] + (wp.float64(1.0) - fraction) * extraction[cell]


def split_infiltration_device(packet: Any, transmission: Any, *, workspace: Any = None) -> Any:
    """Split filtration into owned fields or a caller's private solver workspace."""
    device = packet.extraction_volume.device
    size = packet.extraction_volume.size
    if workspace is not None and (workspace._device != device or workspace.size != size):
        raise ValueError("Filtration workspace must match the sediment packet device and size.")
    scalar = 0.0
    use_scalar = 0
    if isinstance(transmission, wp.array):
        if transmission.dtype != wp.float64 or transmission.device != device or transmission.size != size:
            raise ValueError("infiltration_transmission must match the packet's FP64 device field.")
        field = transmission.flatten()
    else:
        host = np.asarray(transmission, dtype=np.float64)
        if host.ndim == 0:
            scalar = float(host)
            use_scalar = 1
            field = packet.extraction_volume
        else:
            try:
                values = np.broadcast_to(host, packet.grid.shape)
            except ValueError as error:
                raise ValueError("infiltration_transmission must be scalar or surface shaped.") from error
            if workspace is None:
                field = wp.array(np.ascontiguousarray(values.reshape(-1)), dtype=wp.float64, device=device)
            else:
                field = workspace._transmission_input
                field.assign(np.ascontiguousarray(values.reshape(-1)))
    if workspace is None:
        extraction = wp.empty_like(packet.extraction_volume)
        evaporation = wp.empty_like(packet.evaporation_volume)
        invalid = wp.zeros(1, dtype=wp.int32, device=device)
    else:
        extraction, evaporation = workspace._filtration_extraction, workspace._filtration_evaporation
        invalid = workspace._forcing_invalid
        invalid.zero_()
    wp.launch(
        _split_infiltration, dim=size,
        inputs=[packet.extraction_volume, packet.evaporation_volume, field,
            wp.float64(scalar), use_scalar, extraction, evaporation, invalid], device=device,
    )
    if int(invalid.numpy()[0]):
        raise ValueError("infiltration_transmission must be finite and in [0,1].")
    return replace(packet, extraction_volume=extraction, evaporation_volume=evaporation)


@wp.kernel
def _erosion_from_shear(
    shear: wp.array(dtype=wp.float64),
    coefficient: wp.array(dtype=wp.float64),
    critical: wp.array(dtype=wp.float64),
    area: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    output_shear: wp.array(dtype=wp.float64),
    output_rate: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    tau = shear[cell]
    rate = wp.float64(0.0)
    if not wp.isfinite(tau) or tau < wp.float64(0.0):
        wp.atomic_or(invalid, 0, 1)
    elif active[cell] != 0:
        rate = coefficient[cell] * wp.max(tau / critical[cell] - wp.float64(1.0), wp.float64(0.0)) * area[cell]
        if not wp.isfinite(rate):
            wp.atomic_or(invalid, 0, 2)
    output_shear[cell] = tau
    output_rate[cell] = rate


@wp.func
def _manning_shear_value(state: wp.vec3d, roughness: wp.float64,
        density: wp.float64, gravity: wp.float64, dry_depth: wp.float64):
    shear = wp.float64(0.0)
    if state[0] > dry_depth:
        u = state[1] / state[0]
        v = state[2] / state[0]
        shear = density * gravity * roughness * roughness * (u * u + v * v) / wp.cbrt(state[0])
    return shear


@wp.kernel
def _manning_endpoint_shear(
    first: wp.array(dtype=wp.vec3d),
    last: wp.array(dtype=wp.vec3d),
    roughness: wp.array(dtype=wp.float64),
    density: wp.float64,
    gravity: wp.float64,
    dry_depth: wp.float64,
    output: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
):
    cell = wp.tid()
    begin = first[cell]
    end = last[cell]
    n = roughness[cell]
    valid = wp.isfinite(n) and n >= wp.float64(0.0)
    for component in range(3):
        valid = valid and wp.isfinite(begin[component]) and wp.isfinite(end[component])
    valid = valid and begin[0] >= wp.float64(0.0) and end[0] >= wp.float64(0.0)
    shear = wp.float64(0.0)
    if valid:
        shear = wp.float64(0.5) * (
            _manning_shear_value(begin, n, density, gravity, dry_depth)
            + _manning_shear_value(end, n, density, gravity, dry_depth)
        )
        valid = wp.isfinite(shear)
    if not valid:
        wp.atomic_or(invalid, 0, 1)
    output[cell] = shear


@wp.kernel
def _horizontal_dispersion(source: wp.array3d(dtype=wp.float64), output: wp.array3d(dtype=wp.float64)):
    cell = wp.tid()
    for row in range(3):
        for column in range(3):
            value = wp.float64(0.0)
            if row < 2 and column < 2:
                value = source[cell, row, column]
            output[cell, row, column] = value


@wp.kernel
def _validate_surface_forcing(
    vertical: wp.array(dtype=wp.float64),
    dispersion: wp.array3d(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
):
    item = wp.tid()
    if item < vertical.shape[0] and vertical[item] != wp.float64(0.0):
        wp.atomic_or(invalid, 0, 1)
    if item < dispersion.shape[0]:
        for axis in range(3):
            if dispersion[item, axis, 2] != wp.float64(0.0) or dispersion[item, 2, axis] != wp.float64(0.0):
                wp.atomic_or(invalid, 0, 2)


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
        erosion_coefficient: Any = 0.0,
        critical_shear_stress: Any = 1.0,
    ) -> None:
        super().__init__(problem, device=device, use_cuda_graphs=use_cuda_graphs)
        self.area_host = area.copy()
        self.area = self._upload(area, wp.float64)
        self.erosion_coefficient = self._upload(
            np.broadcast_to(erosion_coefficient, (self.size,)), wp.float64
        )
        self.critical_shear_stress = self._upload(
            np.broadcast_to(critical_shear_stress, (self.size,)), wp.float64
        )
        self.settling_volume_rate = self._upload(settling_volume_rate, wp.float64)
        for name in (
            "bed_shear",
            "candidate_shear",
            "candidate_erosion_rate",
            "manning_shear",
            "_previous_shear",
            "_previous_erosion_rate",
            "_shear_input",
            "_roughness_input",
            "_transmission_input",
            "_filtration_extraction",
            "_filtration_evaporation",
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
        self._forcing_invalid = wp.zeros(1, dtype=wp.int32, device=self._device)
        self._horizontal_dispersion = wp.empty((self.size, 3, 3), dtype=wp.float64, device=self._device)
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
        self._sediment_checkpoint_slots = {}

    def initialise_bed(self, values: np.ndarray, suspended_total: float) -> None:
        self.bed_mass.assign(values)
        wp.copy(self.candidate_bed, self.bed_mass)
        self.bed_total = float(np.sum(values, dtype=np.float64))
        self.suspended_total = float(suspended_total)

    def set_erosion(self, rate: np.ndarray) -> None:
        self.potential_erosion_rate.assign(rate)

    def _device_field(self, values: Any, buffer: Any, name: str) -> Any:
        if isinstance(values, wp.array):
            if values.dtype != wp.float64 or values.device != self._device or values.size != self.size:
                raise ValueError(f"{name} must be a matching FP64 Warp field on the sediment device.")
            return values.flatten()
        host = np.asarray(values, dtype=np.float64)
        if host.ndim == 0:
            buffer.fill_(host.item())
        else:
            if host.shape not in (self.shape, self.shape[1:], (self.size,)):
                raise ValueError(f"{name} must be scalar or a matching surface field.")
            buffer.assign(np.ascontiguousarray(host.reshape(-1)))
        return buffer

    def set_shear(self, values: Any) -> None:
        """Validate shear and derive erosion on device, committing both atomically."""
        shear = self._device_field(values, self._shear_input, "bed_shear_stress")
        self._forcing_invalid.zero_()
        wp.launch(
            _erosion_from_shear, dim=self.size,
            inputs=[shear, self.erosion_coefficient, self.critical_shear_stress,
                self.area, self.active, self.candidate_shear,
                self.candidate_erosion_rate, self._forcing_invalid],
            device=self._device,
        )
        invalid = int(self._forcing_invalid.numpy()[0])
        if invalid & 1:
            raise ValueError("bed_shear_stress must be finite and nonnegative.")
        if invalid & 2:
            raise ValueError("The potential erosion rate must be finite.")
        wp.copy(self.bed_shear, self.candidate_shear)
        wp.copy(self.potential_erosion_rate, self.candidate_erosion_rate)

    def save_shear(self) -> None:
        """Retain pre-request shear in persistent device rollback buffers."""
        wp.copy(self._previous_shear, self.bed_shear)
        wp.copy(self._previous_erosion_rate, self.potential_erosion_rate)

    def restore_shear(self) -> None:
        wp.copy(self.bed_shear, self._previous_shear)
        wp.copy(self.potential_erosion_rate, self._previous_erosion_rate)

    def endpoint_manning_shear(self, first: Any, last: Any, roughness: Any,
            *, water_density: float, gravity: float, dry_depth: float) -> Any:
        """Compute endpoint-average native Manning shear without field readback."""
        for state in (first, last):
            if (not isinstance(state, wp.array) or state.dtype != wp.vec3d
                    or state.device != self._device or state.shape != (self.size,)):
                raise ValueError("Native Manning states must be matching Warp vec3d arrays.")
        for name, value in (("water_density", water_density), ("gravity", gravity)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(dry_depth) or dry_depth < 0.0:
            raise ValueError("dry_depth must be finite and nonnegative.")
        field = self._device_field(roughness, self._roughness_input, "manning_n")
        self._forcing_invalid.zero_()
        wp.launch(
            _manning_endpoint_shear, dim=self.size,
            inputs=[first, last, field, wp.float64(water_density), wp.float64(gravity),
                wp.float64(dry_depth), self.manning_shear, self._forcing_invalid],
            device=self._device,
        )
        if int(self._forcing_invalid.numpy()[0]):
            raise ValueError("Native Manning fields must be valid and produce finite shear.")
        return self.manning_shear

    def validate_surface_interval(self, interval: Any) -> None:
        """Validate surface-only device forcing using one compact error word."""
        self._forcing_invalid.zero_()
        wp.launch(
            _validate_surface_forcing,
            dim=max(interval.qz_volume.size, self.size),
            inputs=[interval.qz_volume, interval.dispersion, self._forcing_invalid],
            device=self._device,
        )
        invalid = int(self._forcing_invalid.numpy()[0])
        if invalid & 1:
            raise ValueError("Surface sediment requires zero vertical face transfers.")
        if invalid & 2:
            raise ValueError("Surface sediment dispersion must contain horizontal components only.")

    def surface_interval(self, interval: Any) -> Any:
        """Keep scalar cell mixing horizontal, matching the host sediment contract."""
        configuration = interval.dispersion_configuration
        if configuration is None:
            return interval
        if configuration.ndim != 0 and configuration.shape != self.shape:
            return interval
        if configuration.ndim == 0 and float(configuration) == 0.0:
            return interval
        wp.launch(_horizontal_dispersion, dim=self.size,
            inputs=[interval.dispersion, self._horizontal_dispersion], device=self._device)
        return replace(interval, dispersion=self._horizontal_dispersion)

    def checkpoint(self, *, slot: Any = None) -> dict[str, Any]:
        saved = super().checkpoint() if slot is None else super().checkpoint(slot=slot)
        arrays = None if slot is None else self._sediment_checkpoint_slots.get(slot)
        if arrays is None:
            arrays = {
                name: wp.empty_like(getattr(self, name))
                for name in ("bed_mass", "erosion_mass", "deposition_mass", "bed_shear", "potential_erosion_rate")
            }
            if slot is not None:
                self._sediment_checkpoint_slots[slot] = arrays
        for name, destination in arrays.items():
            wp.copy(destination, getattr(self, name))
        saved.update(arrays)
        saved["sediment_totals"] = (
                self.suspended_total,
                self.bed_total,
                self._erosion_total.total,
                self._erosion_total.compensation,
                self._deposition_total.total,
                self._deposition_total.compensation,
        )
        return saved

    def restore(self, checkpoint: dict[str, Any]) -> None:
        super().restore(checkpoint)
        for name in ("bed_mass", "erosion_mass", "deposition_mass", "bed_shear", "potential_erosion_rate"):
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
