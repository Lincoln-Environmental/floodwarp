"""Transactional solute coupling to actual accepted native RichardsWarp steps.

RichardsWarp's native receipt API supplies physical mobile theta and
accepted internal, boundary and source water increments, including native BDF2
history. This module does not infer water transfers from pressure differences.
Structured native NMPFA terrain cells retain their physical face moments and
zero-specific-storage requirement. Resident accepted receipts feed Warp
consumers directly; host snapshots remain an explicit reference/export path.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from floodwarp.refinement import axis_edges

from ..interchange import import_transport_grid
from ..mesh.structured3d import StructuredGrid3D
from ..mesh.terrain import TerrainGrid3D
from .adapters import richardswarp_interval
from .flow import FlowInterval
from .transient import TransientAdvanceReport, TransientTransportSolver

RICHARDSWARP_RECEIPT_SCHEMA = "richardswarp.accepted_water"
RICHARDSWARP_RECEIPT_API = 2


def _validate_version(value: Any) -> None:
    if isinstance(value, Mapping):
        version, schema = value.get("api_version"), value.get("schema")
    else:
        version = getattr(value, "api_version", None)
        schema = getattr(value, "schema", None)
    if version != RICHARDSWARP_RECEIPT_API or schema != RICHARDSWARP_RECEIPT_SCHEMA:
        raise ValueError(
            "The richardswarp.accepted_water receipt schema version 2 is required."
        )


def _geometry_signature(grid: StructuredGrid3D) -> str:
    """Bind accepted native transfers to exact physical geometry and topology.

    Canonical binary data make the signature independent of package identity,
    array memory order and platform byte order. Flat grids deliberately omit
    the absolute land-surface datum, retaining their existing relative origin.
    """
    terrain = isinstance(grid, TerrainGrid3D)
    if terrain and grid._native_receipt_signature is not None:
        return grid._native_receipt_signature
    digest = hashlib.sha256()
    digest.update(b"richardswarp.transport_geometry.v1\0")
    digest.update(b"terrain\0" if terrain else b"orthogonal\0")
    fields = [
        ("shape", grid.shape, "<i8"),
        ("x_faces", grid.x_faces, "<f8"),
        ("y_faces", grid.y_faces, "<f8"),
        ("z_faces", grid.z_faces, "<f8"),
        ("active", grid.active, "u1"),
    ]
    if terrain:
        fields.extend(
            (
                ("surface_elevation", grid.surface_elevation, "<f8"),
                ("side_height", grid.side_height, "<f8"),
                ("elevation_datum", grid.elevation_datum, "<f8"),
            )
        )
    for name, values, dtype in fields:
        array = np.array(values, dtype=dtype, copy=True, order="C")
        if array.dtype.kind == "f":
            array[array == 0.0] = 0.0
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    result = digest.hexdigest()
    if terrain:
        # TerrainGrid3D owns read-only copies. Legacy StructuredGrid3D arrays
        # remain mutable, so their signatures must still be checked each time.
        object.__setattr__(grid, "_native_receipt_signature", result)
    return result


def _native_geometry_grid(geometry: Mapping[str, Any]) -> StructuredGrid3D:
    """Construct the geometry carried by a verified native system snapshot."""
    if np.any(np.asarray(geometry.get("specific_storage")) != 0.0):
        raise ValueError("Native transport requires zero specific storage.")
    parameters = {
        "x_faces": axis_edges(geometry["dx"], geometry["nx"]),
        "y_faces": axis_edges(geometry["dy"], geometry["ny"]),
        "z_faces": -np.asarray(geometry["zeta_faces"])[::-1],
        "active": np.asarray(geometry["active"], dtype=bool)[::-1],
    }
    kind = geometry.get("grid_geometry")
    if kind == "orthogonal":
        return StructuredGrid3D(
            geometry["nx"], geometry["ny"], geometry["nz"], **parameters
        )
    if kind == "terrain":
        required = ("surface_elevation", "side_height", "elevation_datum")
        if any(name not in geometry for name in required):
            raise ValueError("Native terrain geometry requires physical face metadata.")
        return TerrainGrid3D(
            geometry["nx"],
            geometry["ny"],
            geometry["nz"],
            **parameters,
            surface_elevation=geometry["surface_elevation"],
            side_height=geometry["side_height"],
            elevation_datum=geometry["elevation_datum"],
        )
    raise ValueError(
        "Native transport requires orthogonal or explicit terrain geometry."
    )


def richardswarp_transport_grid(session: Any) -> StructuredGrid3D:
    """Build accepted native geometry with an ascending logical vertical axis.

    Flat grids keep the common land surface at z=0. Terrain grids preserve
    native relative centre elevations, face moments and the elevation datum.
    Their logical z remains negative depth; physical positions follow the
    terrain geometry methods.

    :param session: Native ``WarpNmpfaSession(record_water_receipts=True)``.
    """
    if not callable(getattr(session, "transport_geometry", None)):
        raise TypeError("Native RichardsWarp must provide transport_geometry().")
    geometry = session.transport_geometry()
    _validate_version(geometry)
    grid = _native_geometry_grid(geometry)
    if geometry.get("geometry_signature") != _geometry_signature(grid):
        raise ValueError(
            "Native transport geometry does not match its accepted geometry signature."
        )
    return grid


def _native_cells(values: Any, shape: tuple[int, int, int], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(shape, result.item())
    elif result.shape == (int(np.prod(shape)),):
        result = result.reshape(shape)
    if result.shape != shape or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be finite scalar or native cell-shaped data.")
    return result


def richardswarp_receipt_interval(
    grid: StructuredGrid3D,
    receipt: Any,
    *,
    dispersion: Any = 0.0,
    injection_concentration: Any = 0.0,
    evaporation_fraction: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    linked_top_volume: Any = 0.0,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> FlowInterval:
    """Map an actual native receipt and optionally reserve top water for links.

    Complete native water balance is validated before a shared top transfer is
    removed. A packet with removed transfer must be used with the matching
    ``ExchangeLinks`` in the joint solver; it need not balance independently.
    The shared donor concentration is determined by that joint solve. External
    inflow remaining on any top face still needs its prescribed concentration.

    :param grid: Matching orthogonal or terrain transport grid, ascending logical z.
    :param receipt: Immutable native accepted water step with API version 2.
    :param dispersion: Scalar, diagonal or full physical tensor in native cell order.
    :param injection_concentration: Native cell-order concentration of positive water sources.
    :param evaporation_fraction: Fraction in [0,1] of negative native sources that removes
        water only. The remaining fraction withdraws solute at cell concentration.
    :param inflow_concentrations: Physical-side concentrations for external advective inflow.
    :param dispersion_boundaries: Independent physical-side dispersive conditions.
    :param linked_top_volume: Signed m3 into RW, scalar or (ny,nx), reserved for shared links.
    :param water_balance_atol: Absolute permitted water defect rate in m3/s.
    :param water_balance_rtol: Relative permitted water defect.
    """
    _validate_version(receipt)
    grid = import_transport_grid(grid)
    if getattr(receipt, "geometry_signature", None) != _geometry_signature(grid):
        raise ValueError("Native receipt and transport physical geometry/masks differ.")
    if receipt.has_temporal_reversal(
        absolute_rate_tolerance=water_balance_atol,
        relative_tolerance=water_balance_rtol,
    ):
        raise ValueError(
            "Native BDF2 history contains an unresolved water donor reversal. Restore the "
            "coupled checkpoint and explicitly restart temporal history before retrying."
        )
    if getattr(receipt, "device_resident", False):
        from .native_device import richardswarp_device_interval

        return richardswarp_device_interval(
            grid, receipt, dispersion=dispersion,
            injection_concentration=injection_concentration,
            evaporation_fraction=evaporation_fraction,
            inflow_concentrations=inflow_concentrations,
            dispersion_boundaries=dispersion_boundaries,
            linked_top_volume=linked_top_volume,
            water_balance_atol=water_balance_atol,
            water_balance_rtol=water_balance_rtol,
        )
    fields = receipt.logical_fields()
    if tuple(receipt.shape) != grid.shape:
        raise ValueError("Native receipt and physical transport shapes differ.")
    fraction = _native_cells(evaporation_fraction, grid.shape, "evaporation_fraction")
    if np.any(fraction < 0.0) or np.any(fraction > 1.0):
        raise ValueError("evaporation_fraction must lie in [0,1].")
    extraction = fields["extraction_volume"]
    fields["evaporation_volume"] = extraction * fraction
    fields["extraction_volume"] = extraction * (1.0 - fraction)
    linked = np.asarray(linked_top_volume, dtype=np.float64)
    if linked.ndim == 0:
        linked = np.full((grid.ny, grid.nx), linked.item())
    if linked.shape != (grid.ny, grid.nx) or np.any(~np.isfinite(linked)):
        raise ValueError(
            "linked_top_volume must be finite scalar or (ny,nx) signed m3."
        )
    actual = fields["qz_volume"][0]
    if np.any(linked * actual < 0.0) or np.any(np.abs(linked) > np.abs(actual)):
        raise ValueError(
            "A shared top link must have the actual native direction and not exceed its volume."
        )
    supplied = dict(inflow_concentrations or {})
    validation_inflow = dict(supplied)
    if np.any(linked != 0.0) and "zmax" not in supplied:
        if np.any(actual - linked > 0.0):
            raise ValueError(
                "External top inflow remaining after shared links needs zmax concentration."
            )
        # Used only while validating the complete hydraulic receipt. It never
        # becomes a shared donor concentration or survives in the returned packet.
        validation_inflow["zmax"] = 0.0
    packet = richardswarp_interval(
        grid,
        **fields,
        dispersion=dispersion,
        injection_concentration=injection_concentration,
        inflow_concentrations=validation_inflow,
        dispersion_boundaries=dispersion_boundaries,
        label=f"RichardsWarp {receipt.time_scheme} accepted water step",
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    if np.any(linked != 0.0):
        qz = packet.qz_volume.copy()
        qz[-1] += linked
        absolute = [values.copy() for values in packet.absolute_face_volumes]
        absolute[2][-1] -= np.abs(linked)
        packet = replace(
            packet,
            qz_volume=qz,
            absolute_face_volumes=tuple(absolute),
            inflow_concentrations=supplied,
        )
    return packet


@dataclass(frozen=True, slots=True)
class NativeRichardsWarpAdvance:
    """Committed native request with chronological water and solute records."""

    hydraulic_report: dict[str, Any]
    receipts: tuple[Any, ...]
    transport_reports: tuple[TransientAdvanceReport, ...]


class RichardsWarpTransportBridge:
    """Advance native RichardsWarp and passive solute as one atomic request.

    Native callbacks occur only after each accepted hydraulic internal step.
    A later hydraulic or transport failure restores both complete sessions,
    including BDF2 history and accepted-transfer ledgers. Receipt arrays are
    committed to ``receipts`` only after the complete request succeeds.

    :param session: Native receipt-enabled ``WarpNmpfaSession``.
    :param transport: A transient solver on ``richardswarp_transport_grid(session)``.
    """

    def __init__(self, session: Any, transport: TransientTransportSolver, *, device_resident=None) -> None:
        if not isinstance(transport, TransientTransportSolver):
            raise TypeError("transport must be a TransientTransportSolver.")
        for name in (
            "checkpoint",
            "restore_checkpoint",
            "advance",
            "transport_water_content",
        ):
            if not callable(getattr(session, name, None)):
                raise TypeError(f"Native RichardsWarp must provide {name}().")
        expected = richardswarp_transport_grid(session)
        actual = transport.grid
        if _geometry_signature(actual) != _geometry_signature(expected):
            raise ValueError("Native hydraulic and solute geometry/masks differ.")
        self.session = session
        self.transport = transport
        from .native_floodwarp import _resident_transport

        self.device_resident = _resident_transport((transport,), device_resident, session.system.device)
        self.receipts: tuple[Any, ...] = ()

    def initialize(
        self, initial_concentration: Any, *, retained_mass: Any = 0.0
    ) -> None:
        """Reset solute to the current accepted native aqueous water and clock.

        :param initial_concentration: Concentration in ascending logical-z cell order.
        :param retained_mass: Explicit initial dry-cell residue in that same order.
        """
        theta = self.session.transport_water_content()[::-1]
        self.transport.reset(
            initial_concentration,
            water_volume=theta * self.transport.grid.cell_volumes,
            start_time=self.session.time_s,
            retained_mass=retained_mass,
        )
        self.receipts = ()

    def checkpoint(self, *, slot=None) -> dict[str, Any]:
        """Capture an independent same-session hydraulic and solute rollback point."""
        return {
            "owner": id(self),
            "native": self.session.checkpoint(slot=slot),
            "transport": self.transport.checkpoint(slot=slot),
            "receipts": self.receipts,
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore the water, solute, clocks, temporal history and committed receipts."""
        if checkpoint["owner"] != id(self):
            raise ValueError(
                "Checkpoint belongs to a different native transport bridge."
            )
        self.session.restore_checkpoint(checkpoint["native"])
        self.transport.restore(checkpoint["transport"])
        self.receipts = checkpoint["receipts"]

    def advance(
        self,
        duration_s: float,
        *,
        dispersion: Any = 0.0,
        injection_concentration: Any = 0.0,
        evaporation_fraction: Any = 0.0,
        inflow_concentrations: Mapping[str, Any] | None = None,
        dispersion_boundaries: Mapping[str, Any] | None = None,
        observation_cells: Any | None = None,
        maximum_wall_s: float | None = None,
    ) -> NativeRichardsWarpAdvance:
        """Commit one complete native requested interval and matching transport.

        :param duration_s: Positive requested native interval in seconds.
        :param dispersion: Physical tensor in native top-down cell order.
        :param injection_concentration: Native source-water concentration.
        :param evaporation_fraction: Native cell fractions assigning negative sources to ET.
        :param inflow_concentrations: Physical-side external advective inflow data.
        :param dispersion_boundaries: Independent physical-side dispersive data.
        :param observation_cells: Requested solute observations in ascending logical-z order.
        :param maximum_wall_s: Optional native complete-request wall-time budget.
        """
        if self.session.time_s != self.transport.current_time:
            raise ValueError(
                "Native water and solute clocks must agree before advancing."
            )
        saved = self.checkpoint(slot=("native_solute_bridge", id(self)))
        trial_receipts, trial_reports = [], []

        def accepted_step(receipt: Any) -> None:
            packet = richardswarp_receipt_interval(
                self.transport.grid,
                receipt,
                dispersion=dispersion,
                injection_concentration=injection_concentration,
                evaporation_fraction=evaporation_fraction,
                inflow_concentrations=inflow_concentrations,
                dispersion_boundaries=dispersion_boundaries,
                water_balance_atol=self.transport.water_balance_atol,
                water_balance_rtol=self.transport.water_balance_rtol,
            )
            report = self.transport.advance(packet, observation_cells=observation_cells)
            trial_receipts.append(receipt)
            trial_reports.append(report)

        try:
            hydraulic_report = self.session.advance(
                duration_s=duration_s,
                maximum_wall_s=maximum_wall_s,
                on_accepted_step=accepted_step,
                receipt_mode="device" if self.device_resident else "host",
            )
        except BaseException:
            self.restore(saved)
            raise
        self.receipts += tuple(trial_receipts)
        return NativeRichardsWarpAdvance(
            hydraulic_report, tuple(trial_receipts), tuple(trial_reports)
        )
