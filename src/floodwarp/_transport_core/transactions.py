"""One accepted native surface-water step shared by explicit transport consumers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .particles import ParticleTracker
from .particles.native import floodwarp_particle_interval
from .random_walk import RandomWalkTransportSolver
from .sediment import SedimentTransportSolver
from .sediment.native import (
    _native_device_shear,
    _native_shear,
    _surface_field,
    floodwarp_sediment_interval,
)
from .transport.native_floodwarp import (
    _resident_transport,
    _stage_reversal,
    _validate_native_geometry,
    _validate_receipt,
    floodwarp_receipt_interval,
)
from .transport.transient import TransientTransportSolver


_MASS_OPTIONS = (
    "dispersion",
    "inflow_concentrations",
    "dispersion_boundaries",
    "injection_concentration",
    "mass_loading_rate",
)


def _options(values, name, consumer, allowed):
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping of explicit consumer options.")
    copied = dict(values)
    if consumer is None and copied:
        raise ValueError(f"{name} requires its corresponding consumer.")
    unknown = set(copied).difference(allowed)
    if unknown:
        raise TypeError(f"Unsupported {name}: {', '.join(sorted(unknown))}.")
    return copied


def _clock(consumer):
    if isinstance(consumer, ParticleTracker):
        return consumer.time
    return consumer.current_time


@dataclass(frozen=True, slots=True)
class FloodWarpTransactionAdvance:
    """Accepted water receipt and the named reports produced from that receipt.

    Missing consumers have ``None`` reports. Every present consumer reaches the
    exact receipt end time. Sediment shear is either prescribed or the same
    endpoint Manning approximation used by the native sediment-only wrapper.
    """

    receipt: Any
    solute: Any
    particles: Any
    random_walk: Any
    sediment: Any
    reversal_retries: int
    bed_shear_stress: Any


class FloodWarpTransportTransaction:
    """Advance native water once and commit all selected consumers together.

    Consumers must already be initialised on the matching native coarse grid
    and clock. The fixed, explicit consumers remain independent inventories;
    they share the actual accepted water history, not one another's mass.
    Numerical advancement stays in each consumer's configured backend.

    A late failure restores native water and forcing, every consumer's full
    checkpoint (including random counters/IDs and sediment stock), and receipt
    history. FV2 internal flux reversals retain the native shorter-step retry.
    """

    def __init__(
        self,
        hydraulics,
        *,
        solute=None,
        particles=None,
        random_walk=None,
        sediment=None,
        device_resident=None,
    ):
        if solute is not None and (
            not isinstance(solute, TransientTransportSolver)
            or isinstance(solute, SedimentTransportSolver)
        ):
            raise TypeError("solute must be a TransientTransportSolver.")
        if particles is not None and not isinstance(particles, ParticleTracker):
            raise TypeError("particles must be a ParticleTracker.")
        if particles is not None and particles.direction != "forward":
            raise ValueError("Live water transactions require forward particles.")
        if random_walk is not None and not isinstance(
            random_walk, RandomWalkTransportSolver
        ):
            raise TypeError("random_walk must be a RandomWalkTransportSolver.")
        if sediment is not None and not isinstance(sediment, SedimentTransportSolver):
            raise TypeError("sediment must be a SedimentTransportSolver.")
        self._hydraulics = hydraulics
        self._solute = solute
        self._particles = particles
        self._random_walk = random_walk
        self._sediment = sediment
        self._consumers = tuple(
            item for item in (solute, particles, random_walk, sediment) if item is not None
        )
        if not self._consumers:
            raise ValueError("Select at least one transport consumer.")
        if len({id(item) for item in self._consumers}) != len(self._consumers):
            raise ValueError("Each consumer must be a distinct solver.")
        self._device_resident = _resident_transport(
            self._consumers, device_resident, hydraulics.device
        )
        if self._device_resident and not callable(getattr(hydraulics, "step_with_device_receipt", None)):
            raise ValueError("Resident native transactions require device water receipts.")
        self._native_geometry = hydraulics.transport_geometry() if self._device_resident else None
        self.current_time = float(hydraulics.time)
        self.receipts: tuple[Any, ...] = ()
        self.last_report: FloodWarpTransactionAdvance | None = None
        self._validate()

    @property
    def hydraulics(self):
        return self._hydraulics

    @property
    def solute(self):
        return self._solute

    @property
    def particles(self):
        return self._particles

    @property
    def random_walk(self):
        return self._random_walk

    @property
    def sediment(self):
        return self._sediment

    @property
    def device_resident(self):
        return self._device_resident

    def _validate(self):
        _resident_transport(self._consumers, self.device_resident, self.hydraulics.device)
        for consumer in self._consumers:
            _validate_native_geometry(self.hydraulics, consumer, geometry=self._native_geometry)
        if self.hydraulics.time != self.current_time:
            raise ValueError("Native water and transaction clocks must agree.")

    def checkpoint(self, *, slot=None):
        """Capture independent water, forcing, consumer and chronology states."""
        self._validate()
        return {
            "owner": id(self),
            "device_resident": self.device_resident,
            "native": (self.hydraulics.capture_device_state(slot=slot)
                if self.device_resident else self.hydraulics.capture_state()),
            "consumers": tuple(item.checkpoint(slot=slot) if self.device_resident
                else item.checkpoint() for item in self._consumers),
            "time": self.current_time,
            "receipts": self.receipts,
            "last_report": self.last_report,
        }

    def restore(self, checkpoint):
        """Restore a checkpoint from this transaction, including all consumers."""
        if not isinstance(checkpoint, dict) or checkpoint.get("owner") != id(self):
            raise ValueError("Checkpoint belongs to a different transport transaction.")
        errors = []
        try:
            if checkpoint.get("device_resident", False):
                self.hydraulics.restore_device_state(state=checkpoint["native"])
            else:
                self.hydraulics.restore_state(state=checkpoint["native"])
        except BaseException as error:
            errors.append(error)
        for consumer, saved in zip(self._consumers, checkpoint["consumers"]):
            try:
                consumer.restore(saved)
            except BaseException as error:
                errors.append(error)
        self.current_time = checkpoint["time"]
        self.receipts = checkpoint["receipts"]
        self.last_report = checkpoint["last_report"]
        if errors:
            raise errors[0]

    def advance(
        self,
        *,
        remaining_time=None,
        fixed_dt=None,
        solute_options=None,
        particle_options=None,
        random_walk_options=None,
        sediment_options=None,
        maximum_retries=16,
        minimum_time_step=None,
    ) -> FloodWarpTransactionAdvance:
        """Commit one native step and all consumer updates, or restore them all.

        ``solute_options`` and ``random_walk_options`` accept the native receipt
        conversion's dispersion, inflow/dispersion boundaries, source-water
        concentration and mass-loading fields. Solute also accepts
        ``observation_cells``. ``sediment_options`` additionally accepts
        ``infiltration_transmission``, ``observation_cells`` and either
        ``bed_shear_stress`` (including zero) or ``manning_n`` with optional
        ``water_density``. Ordinary markers need no per-step options.

        All water-balance tolerances come from the individual consumer; callers
        cannot weaken them through the option mappings. Native CFL limits and
        the strictest participating reversal check remain in force.
        """
        self._validate()
        solute = _options(
            solute_options, "solute_options", self.solute,
            _MASS_OPTIONS + ("observation_cells",),
        )
        _options(particle_options, "particle_options", self.particles, ())
        walk = _options(
            random_walk_options, "random_walk_options", self.random_walk, _MASS_OPTIONS
        )
        sediment = _options(
            sediment_options, "sediment_options", self.sediment,
            _MASS_OPTIONS + (
                "infiltration_transmission", "observation_cells",
                "bed_shear_stress", "manning_n", "water_density",
            ),
        )
        solute_observations = solute.pop("observation_cells", None)
        sediment_observations = sediment.pop("observation_cells", None)
        prescribed = sediment.pop("bed_shear_stress", None)
        roughness = sediment.pop("manning_n", None)
        density = sediment.pop("water_density", 1000.0)
        shear_start = None
        if self.sediment is not None:
            if (prescribed is None) == (roughness is None):
                raise ValueError("Specify bed_shear_stress or manning_n for sediment.")
            if prescribed is not None and not self.device_resident:
                prescribed = _surface_field(
                    prescribed, self.sediment.grid, "bed_shear_stress"
                )
            elif prescribed is None and not self.device_resident:
                shear_start = _native_shear(self.hydraulics, roughness, density)
        if int(maximum_retries) != maximum_retries or maximum_retries < 0:
            raise ValueError("maximum_retries must be a nonnegative integer.")
        minimum = minimum_time_step
        if minimum is None:
            minimum = max(
                getattr(item, "minimum_time_step", 1.0e-12)
                for item in self._consumers
            )
        if not np.isfinite(minimum) or minimum <= 0.0:
            raise ValueError("minimum_time_step must be finite and positive.")
        cap = float(self.hydraulics.maximum_dt)
        for name, value in (("remaining_time", remaining_time), ("fixed_dt", fixed_dt)):
            if value is not None:
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{name} must be finite and positive.")
                cap = min(cap, float(value))
        saved = self.checkpoint(slot=("native_transaction", id(self)))
        try:
            for attempt in range(int(maximum_retries) + 1):
                if self.device_resident:
                    receipt = self.hydraulics.step_with_device_receipt(
                        remaining_time=cap, fixed_dt=cap, checkpoint=saved["native"]
                    )
                else:
                    receipt = self.hydraulics.step_with_receipt(
                        remaining_time=cap, fixed_dt=cap
                    )
                _validate_receipt(receipt)
                if any(
                    _stage_reversal(
                        receipt, item.water_balance_atol, item.water_balance_rtol
                    )
                    for item in self._consumers
                ):
                    self.restore(saved)
                    cap = 0.5 * receipt.duration
                    if (
                        attempt == maximum_retries
                        or cap < minimum
                        or self.current_time + cap <= self.current_time
                    ):
                        raise RuntimeError(
                            "Native stage reversal exceeded the shared transport retry limit."
                        )
                    continue
                if receipt.start_time != self.current_time:
                    raise ValueError("Accepted water receipt does not begin at the shared clock.")
                reports = self._advance_consumers(
                    receipt, solute, walk, sediment, solute_observations,
                    sediment_observations, prescribed, roughness, density, shear_start,
                )
                if self.hydraulics.time != receipt.end_time or any(
                    _clock(item) != receipt.end_time for item in self._consumers
                ):
                    raise RuntimeError("A consumer did not reach the accepted water end time.")
                report = FloodWarpTransactionAdvance(
                    receipt, *reports[:4], attempt, reports[4]
                )
                self.current_time = receipt.end_time
                self.receipts += (receipt,)
                self.last_report = report
                return report
            raise RuntimeError("Native transaction did not produce an accepted water receipt.")
        except BaseException:
            self.restore(saved)
            raise

    def _advance_consumers(
        self, receipt, solute_options, walk_options, sediment_options,
        solute_observations, sediment_observations, prescribed, roughness,
        density, shear_start,
    ):
        solute_packet = particle_packet = walk_packet = sediment_packet = None
        shear = None
        if self.solute is not None:
            solute_packet = floodwarp_receipt_interval(
                self.solute.grid, receipt,
                water_balance_atol=self.solute.water_balance_atol,
                water_balance_rtol=self.solute.water_balance_rtol,
                **solute_options,
            )
        if self.particles is not None:
            particle_packet = floodwarp_particle_interval(
                self.particles.grid, receipt,
                water_balance_atol=self.particles.water_balance_atol,
                water_balance_rtol=self.particles.water_balance_rtol,
            )
        if self.random_walk is not None:
            walk_packet = floodwarp_receipt_interval(
                self.random_walk.grid, receipt,
                water_balance_atol=self.random_walk.water_balance_atol,
                water_balance_rtol=self.random_walk.water_balance_rtol,
                **walk_options,
            )
        if self.sediment is not None:
            sediment_packet = floodwarp_sediment_interval(
                self.sediment.grid, receipt,
                _device_workspace=self.sediment.backend if self.device_resident else None,
                water_balance_atol=self.sediment.water_balance_atol,
                water_balance_rtol=self.sediment.water_balance_rtol,
                **sediment_options,
            )
            if prescribed is None:
                if self.device_resident:
                    shear = _native_device_shear(self.hydraulics, self.sediment, receipt, roughness, density)
                else:
                    shear_end = _native_shear(self.hydraulics, roughness, density)
                    shear = _surface_field(
                        0.5 * (shear_start + shear_end), self.sediment.grid, "bed shear"
                    )
            else:
                shear = prescribed if self.device_resident else prescribed.copy()
            if not self.device_resident:
                shear.flags.writeable = False
        solute_report = particle_report = walk_report = sediment_report = None
        if self.solute is not None:
            solute_report = self.solute.advance(
                solute_packet, observation_cells=solute_observations
            )
        if self.particles is not None:
            particle_report = self.particles.advance(particle_packet)
        if self.random_walk is not None:
            walk_report = self.random_walk.advance(walk_packet)
        if self.sediment is not None:
            sediment_report = self.sediment.advance(
                sediment_packet, bed_shear_stress=shear,
                observation_cells=sediment_observations,
            )
            if self.device_resident:
                import warp as wp

                shear = wp.clone(self.sediment.backend.bed_shear).reshape(self.sediment.grid.shape)
        return solute_report, particle_report, walk_report, sediment_report, shear


__all__ = ["FloodWarpTransactionAdvance", "FloodWarpTransportTransaction"]
