"""Depth-averaged suspended sediment and a finite, fixed-geometry bed inventory."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.flow import FlowInterval
from ..transport.model import TransportProblem, _dispersion_tensor
from ..transport.solver import _CompensatedSum, _make_budget
from ..transport.transient import TransientAdvanceReport, TransientTransportSolver
from .cpu_backend import NumpySedimentBackend
from .exchange import cell_field
from .result import SedimentResult


@dataclass
class SedimentAdvanceReport(TransientAdvanceReport):
    """Accepted sediment state and the complete cumulative mass account.

    The inherited budget and mass history include both suspended and bed mass.
    Erosion and deposition are gross internal transfers, never external sources.

    :param suspended_mass: Current suspended mass, kg.
    :param bed_mass: Current finite bed stock, kg.
    :param cumulative_erosion: Gross bed-to-suspension transfer since reset, kg.
    :param cumulative_deposition: Gross suspension-to-bed transfer since reset, kg.
    """

    suspended_mass: float
    bed_mass: float
    cumulative_erosion: float
    cumulative_deposition: float


class SedimentTransportSolver(TransientTransportSolver):
    """One named suspended sediment class with conservative finite-bed exchange.

    The grid must have one layer. Horizontal transport uses the existing
    conservative transient solver. Each transport substep is bracketed by exact
    half-duration exchange solves at its initial and final water depth. This
    Strang split is second order for smooth wet states with SSPRK2; backward
    Euler and wet/dry event transport retain their first-order time accuracy.
    Dry suspended residue deposits immediately. Deposited sediment only returns
    through the explicit erosion law, never simply because water returns.

    Potential erosion is M * max(tau/tau_c - 1, 0), bounded by the finite stock
    during the simultaneous settling/erosion solve. This is an excess-shear
    closure for cohesive material, not a universal sand/bedload law. The water
    solver's bed elevation remains prescribed. Use separate named instances for
    independently transported grain classes; their joint transaction belongs to
    the caller. Scalar dispersion means horizontal isotropic mixing.

    :param grid: One-layer orthogonal surface grid.
    :param settling_velocity: Nonnegative scalar or surface field, m/s.
    :param erosion_coefficient: Nonnegative excess-shear coefficient M, kg/m2/s.
    :param critical_shear_stress: Strictly positive erosion threshold, Pa.
    :param near_bed_factor: Near-bed to depth-average concentration ratio.
    :param name: Nonempty sediment class identifier.
    :param transport_options: Keyword options accepted by TransientTransportSolver,
        including backend, device, method, advection, timestep and tolerances.
    """

    def __init__(
        self,
        grid: StructuredGrid3D,
        *,
        settling_velocity: Any = 0.0,
        erosion_coefficient: Any = 0.0,
        critical_shear_stress: Any = 1.0,
        near_bed_factor: Any = 1.0,
        name: str = "sediment",
        **transport_options: Any,
    ) -> None:
        if not isinstance(grid, StructuredGrid3D) or grid.nz != 1:
            raise ValueError(
                "Sediment transport requires a one-layer StructuredGrid3D."
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a nonempty sediment class identifier.")
        super().__init__(grid, **transport_options)
        self.name = name
        self.area = (grid.dy[:, None] * grid.dx[None, :]).reshape(-1)
        for field_name, values in (
            ("settling_velocity", settling_velocity),
            ("erosion_coefficient", erosion_coefficient),
            ("critical_shear_stress", critical_shear_stress),
            ("near_bed_factor", near_bed_factor),
        ):
            field = cell_field(values, grid.shape, field_name)
            if field_name == "critical_shear_stress" and np.any(field <= 0.0):
                raise ValueError("critical_shear_stress must be strictly positive.")
            field.flags.writeable = False
            setattr(self, field_name, field)
        self.area.flags.writeable = False
        self._settling_volume_rate = (
            self.settling_velocity * self.near_bed_factor * self.area
        )
        if np.any(~np.isfinite(self._settling_volume_rate)):
            raise ValueError(
                "Settling velocity, factor and cell area product must be finite."
            )
        self._bed_shear = np.zeros(grid.size)

    def reset(
        self,
        initial_concentration: Any,
        *,
        water_volume: Any,
        bed_inventory: Any = 0.0,
        start_time: float = 0.0,
    ) -> None:
        """Start a sediment session with suspended and bed inventories.

        Validation and backend construction finish before replacing accepted state.

        :param initial_concentration: Initial suspended concentration, kg/m3.
        :param water_volume: Initial physical surface water volumes, m3.
        :param bed_inventory: Initial erodible bed mass per horizontal area, kg/m2.
        :param start_time: Finite initial time in seconds.
        """
        if not np.isfinite(start_time):
            raise ValueError("start_time must be finite.")
        water = cell_field(water_volume, self.grid.shape, "water_volume")
        concentration = cell_field(
            initial_concentration, self.grid.shape, "initial_concentration"
        )
        bed = cell_field(bed_inventory, self.grid.shape, "bed_inventory") * self.area
        active = self.grid.active.reshape(-1)
        if np.any(bed[~active] != 0.0):
            raise ValueError("Bed inventory must vanish in inactive cells.")
        problem = TransportProblem(
            self.grid,
            water,
            0.0,
            0.0,
            0.0,
            allow_dry=True,
            precision_policy=self.precision_policy,
        )
        concentration[~active] = 0.0
        # Match the concentration storage conversion used by the backend reset.
        stored = concentration.astype(self.precision_policy.storage_dtype).astype(
            np.float64
        )
        suspended = water * stored
        initial_mass = math.fsum(float(value) for value in suspended + bed)
        if np.any(~np.isfinite(bed)) or not np.isfinite(initial_mass):
            raise ValueError("Initial suspended and bed inventory must be finite.")
        if self.backend_name == "numpy":
            backend = NumpySedimentBackend(
                problem, self.area, self._settling_volume_rate
            )
            backend.reset(concentration.reshape(self.grid.shape))
            backend.initialise_bed(bed)
        else:
            from .warp_backend import WarpSedimentBackend

            backend = WarpSedimentBackend(
                problem,
                self.area,
                self._settling_volume_rate,
                device=self.device,
                use_cuda_graphs=self.use_cuda_graphs,
                erosion_coefficient=self.erosion_coefficient,
                critical_shear_stress=self.critical_shear_stress,
            )
            backend.reset(concentration.reshape(self.grid.shape))
            backend.initialise_bed(bed, float(np.sum(suspended, dtype=np.float64)))
        backend.packed_enabled = self.packed_enabled
        self.backend = backend
        self._water = problem.water_volume.copy()
        self.current_time = float(start_time)
        self._initial_mass = initial_mass
        self._concentration_scale = max(float(np.max(stored)), np.finfo(float).tiny)
        self._ledger = {
            key: _CompensatedSum()
            for key in (
                "boundary_in",
                "boundary_out",
                "injection",
                "extraction",
                "loading",
            )
        }
        self.last_budget = _make_budget(
            initial_mass, initial_mass, {key: 0.0 for key in self._ledger}
        )
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.dry_event_steps = 0
        self.linear_iterations = 0
        self.limited_faces = 0
        self._bed_shear = (
            backend.bed_shear if self.backend_name == "warp" else np.zeros(self.grid.size)
        )

    def _prepare_interval(self, interval: FlowInterval) -> Any:
        if not isinstance(interval, FlowInterval):
            from ..transport.device_flow import DeviceFlowInterval

            if not isinstance(interval, DeviceFlowInterval):
                raise TypeError("Sediment forcing must be supplied as a FlowInterval.")
            if self.backend_name != "warp":
                raise ValueError("Device sediment intervals require the Warp backend.")
            if self.backend is None:
                raise RuntimeError("Initialise sediment before preparing device intervals.")
            for boundary in (interval.inflow_concentrations, interval.dispersion_boundaries):
                if boundary is not None and any(side in boundary for side in ("zmin", "zmax")):
                    raise ValueError("Surface sediment cannot have vertical concentration boundaries.")
            interval = self.backend.surface_interval(interval)
            self.backend.validate_surface_interval(interval)
            return super()._prepare_interval(interval)
        if np.any(np.asarray(interval.qz_volume) != 0.0):
            raise ValueError(
                "Surface sediment uses horizontal face transfers; qz_volume must be zero."
            )
        for boundary in (
            interval.inflow_concentrations,
            interval.dispersion_boundaries,
        ):
            if boundary is not None and any(
                side in boundary for side in ("zmin", "zmax")
            ):
                raise ValueError(
                    "Surface sediment cannot have vertical concentration boundaries."
                )
        raw = np.asarray(interval.dispersion)
        tensor = _dispersion_tensor(raw, self.grid.shape)
        if raw.ndim == 0 or raw.shape == self.grid.shape:
            tensor[..., 2, 2] = 0.0
        elif np.any(tensor[..., 2, :] != 0.0) or np.any(tensor[..., :, 2] != 0.0):
            raise ValueError(
                "Surface sediment dispersion must contain horizontal components only."
            )
        return super()._prepare_interval(replace(interval, dispersion=tensor))

    def _set_shear(self, values: Any) -> None:
        if self.backend_name == "warp":
            self.backend.set_shear(values)
            self._bed_shear = self.backend.bed_shear
            return
        shear = cell_field(values, self.grid.shape, "bed_shear_stress")
        rate = (
            self.erosion_coefficient
            * np.maximum(shear / self.critical_shear_stress - 1.0, 0.0)
            * self.area
        )
        rate[~self.grid.active.reshape(-1)] = 0.0
        if np.any(~np.isfinite(rate)):
            raise ValueError("The potential erosion rate must be finite.")
        self.backend.set_erosion(rate)
        self._bed_shear = shear

    def checkpoint(self, *, slot: Any = None) -> dict[str, Any]:
        """Capture suspended/bed state, gross exchanges and forcing for rollback."""
        saved = super().checkpoint() if slot is None else super().checkpoint(slot=slot)
        saved["bed_shear"] = (
            saved["backend"]["bed_shear"] if self.backend_name == "warp" else self._bed_shear.copy()
        )
        return saved

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore this sediment session, including bed stock and forcing.

        :param checkpoint: Checkpoint returned by this solver after its last reset.
        """
        super().restore(checkpoint)
        if self.backend_name == "warp":
            self._bed_shear = self.backend.bed_shear
        else:
            self._set_shear(checkpoint["bed_shear"].reshape(self.grid.shape))

    def advance(
        self,
        interval: FlowInterval,
        *,
        bed_shear_stress: Any = 0.0,
        observation_cells: Any | None = None,
    ) -> SedimentAdvanceReport:
        """Advance one accepted hydraulic interval and its sediment transaction.

        :param interval: Accepted water and external sediment forcing packet.
        :param bed_shear_stress: Prescribed nonnegative bed shear for this interval, Pa.
        :param observation_cells: Flat or (z,y,x) suspended-concentration observations.
        """
        self._require_state()
        prepared = self._prepare_interval(interval)
        if self.backend_name == "warp":
            self.backend.save_shear()
        else:
            previous_shear = self._bed_shear.copy()
        self._set_shear(bed_shear_stress)
        try:
            report = self._advance_prepared(
                prepared, observation_cells=observation_cells
            )
        except BaseException:
            if self.backend_name == "warp":
                self.backend.restore_shear()
            else:
                self._set_shear(previous_shear.reshape(self.grid.shape))
            raise
        return SedimentAdvanceReport(
            **vars(report),
            suspended_mass=self.backend.suspended_total,
            bed_mass=self.backend.bed_total,
            cumulative_erosion=self.backend._erosion_total.total,
            cumulative_deposition=self.backend._deposition_total.total,
        )

    def run(
        self,
        initial_concentration: Any,
        intervals: Any,
        *,
        bed_inventory: Any = 0.0,
        bed_shear_stresses: Any | None = None,
        output_times: Any | None = None,
        observation_cells: Any | None = None,
    ) -> SedimentResult:
        """Run chronological packets and save requested physical sediment fields.

        :param initial_concentration: Initial suspended concentration, kg/m3.
        :param intervals: Nonempty chronological sequence of FlowInterval packets.
        :param bed_inventory: Initial erodible stock in kg/m2.
        :param bed_shear_stresses: One scalar or surface field per flow interval;
            omitted means zero shear throughout.
        :param output_times: Requested snapshot times, initial/final always included.
        :param observation_cells: Suspended-concentration observation cells.
        """
        packets = list(intervals)
        if not packets:
            raise ValueError("At least one flow interval is required.")
        shears = (
            [0.0] * len(packets)
            if bed_shear_stresses is None
            else list(bed_shear_stresses)
        )
        if len(shears) != len(packets):
            raise ValueError("Supply one bed shear field for each flow interval.")
        for shear in shears:
            cell_field(shear, self.grid.shape, "bed_shear_stress")
        first = self._prepare_interval(packets[0])
        beginning = first.start_time
        finish = packets[-1].end_time
        supplied = np.asarray(
            [] if output_times is None else output_times, dtype=np.float64
        )
        if supplied.ndim != 1 or np.any(~np.isfinite(supplied)):
            raise ValueError("output_times must be a one-dimensional finite sequence.")
        if np.any(supplied < beginning) or np.any(supplied > finish):
            raise ValueError("Requested output lies outside the flow sequence.")
        requested = np.unique(np.concatenate(([beginning], supplied, [finish])))
        observations = self._observations(observation_cells)
        self.reset(
            initial_concentration,
            water_volume=first.water_start.reshape(self.grid.shape),
            bed_inventory=bed_inventory,
            start_time=beginning,
        )
        snapshots = [self.snapshot()]
        snapshot_times = [beginning]
        step_times = [beginning]
        masses = [self.last_budget.final_mass]
        observed = [self.backend.sample(observations)]
        for packet, shear in zip(packets, shears):
            prepared = self._prepare_interval(packet)
            if prepared.start_time != self.current_time:
                raise ValueError("Flow intervals must be contiguous and chronological.")
            packet_checkpoint = self.checkpoint(slot="sediment_run_packet")
            try:
                self._set_shear(shear)
                targets = np.unique(
                    np.concatenate(
                        (
                            requested[
                                (requested > prepared.start_time)
                                & (requested <= prepared.end_time)
                            ],
                            [prepared.end_time],
                        )
                    )
                )
                for target in targets:
                    part = prepared.slice(self.current_time, float(target))
                    report = self._advance_prepared(
                        part, observation_cells=observations
                    )
                    step_times.extend(report.step_times[1:])
                    masses.extend(report.mass_history[1:])
                    observed.extend(report.observation_history[1:])
                    if target in requested:
                        snapshot_times.append(float(target))
                        snapshots.append(self.snapshot())
            except BaseException:
                self.restore(packet_checkpoint)
                raise
        return SedimentResult(
            times=np.asarray(snapshot_times),
            states=[snapshot["concentration"] for snapshot in snapshots],
            step_times=np.asarray(step_times),
            mass_history=np.asarray(masses),
            observation_history=np.asarray(observed).reshape(
                len(step_times), len(observations)
            ),
            observation_indices=observations,
            accepted_steps=self.accepted_steps,
            rejected_steps=self.rejected_steps,
            budget=self.last_budget,
            backend=self.backend.name,
            device=self.backend.device,
            method=self.method,
            advection=self.advection,
            precision=str(self.precision_policy.storage_dtype),
            linear_iterations=self.linear_iterations,
            limited_faces=self.limited_faces,
            tolerances={
                "mass_absolute": self.mass_absolute_tolerance,
                "mass_relative": self.mass_relative_tolerance,
            },
            name=self.name,
            snapshots=snapshots,
            cumulative_erosion=self.backend._erosion_total.total,
            cumulative_deposition=self.backend._deposition_total.total,
        )
