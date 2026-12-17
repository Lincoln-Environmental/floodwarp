"""Transactional coupling to FloodWarp's public accepted-water receipt API.

Receipt API version 1 defines compatibility; source revisions are provenance,
not runtime compatibility gates. This module consumes public native geometry
and receipts without reconstructing discharge from depth or momentum. It consumes actual limited face/source volumes supplied
by the native solver. Warp consumers use owned resident water receipts; host
exports remain available for explicit reference and diagnostic workflows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..interchange import import_transport_grid
from ..mesh.structured3d import StructuredGrid3D
from .adapters import _surface_dispersion, floodwarp_interval
from .flow import FlowInterval
from .transient import TransientAdvanceReport, TransientTransportSolver

FLOODWARP_RECEIPT_API = 1


@dataclass(frozen=True, slots=True)
class NativeFloodWarpAdvance:
    """One committed native hydraulic step and its solute advance.

    :param receipt: Immutable native accepted-water receipt, including FV2 stages.
    :param transport: Accepted solute records for the same physical interval.
    :param reversal_retries: Hydraulic trials restored and shortened for stage reversal.
    """

    receipt: Any
    transport: TransientAdvanceReport
    reversal_retries: int


def _validate_receipt(receipt: Any) -> None:
    if getattr(receipt, "api_version", None) != FLOODWARP_RECEIPT_API:
        raise ValueError("FloodWarp accepted-water receipt API version 1 is required.")
    if receipt.method not in ("fv1", "fv2", "fv1_hancock"):
        raise ValueError(
            "Native FloodWarp transport supports coarse FV1, FV2 and Hancock receipts."
        )


def _native_surface_dispersion(values, grid):
    raw = np.asarray(values)
    tensor = _surface_dispersion(values, grid)
    scalar_field = (
        raw.ndim == 0
        or raw.shape == grid.shape
        or (raw.shape == (grid.ny, grid.nx) and raw.shape not in ((3,), (3, 3)))
    )
    if scalar_field:
        tensor[..., 2, 2] = 0.0
    elif np.any(tensor[..., 2, :] != 0.0) or np.any(tensor[..., :, 2] != 0.0):
        raise ValueError(
            "Native surface dispersion must contain horizontal components only."
        )
    return tensor


def floodwarp_receipt_interval(
    grid: StructuredGrid3D,
    receipt: Any,
    *,
    dispersion: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    injection_concentration: Any = 0.0,
    mass_loading_rate: Any = 0.0,
    linked_injection_volume: Any = 0.0,
    linked_extraction_volume: Any = 0.0,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
) -> FlowInterval:
    """Convert one actual native receipt, optionally reserving infiltration for links.

    Nonzero linked injection or extraction removes that subset from the packet's
    external sources or sinks. Include each removed amount exactly once in the
    joint solver's exchange links. Such a local packet does not balance by itself;
    physical water endpoints remain unchanged. The complete native receipt is
    validated before removal. ``injection_concentration`` describes the remaining
    external source; linked inflow takes its shared donor concentration instead.

    FV2 means the native MUSCL/SSPRK2 method. Hancock receipts contain one
    accepted midpoint flux evaluation with unit weight and two source
    half-steps. Opposing stage transfers beyond the declared water tolerance are rejected;
    use ``advance_floodwarp_step`` to restore and retry a shorter native step.
    Dry-throughout cells with hidden simultaneous injection/extraction are also
    rejected by the ordinary interval contract instead of losing their chronology.

    :param grid: Matching one-layer physical coarse transport grid.
    :param receipt: Native ``AcceptedHydraulicStep`` with API version 1.
    :param dispersion: Horizontal scalar, diagonal or full xy dispersion tensor, m2/s.
    :param inflow_concentrations: Concentrations on physical advective inflow sides.
    :param dispersion_boundaries: Physical-side dispersive concentration conditions.
    :param injection_concentration: Concentration of actual native rain/source water.
    :param mass_loading_rate: Additional solute mass per second per cell.
    :param linked_injection_volume: Actual positive source m3 reserved for shared inflow links.
    :param linked_extraction_volume: Actual infiltrated m3 reserved for shared links.
    :param water_balance_atol: Absolute permitted water-balance rate defect.
    :param water_balance_rtol: Relative permitted water-balance defect.
    """
    _validate_receipt(receipt)
    grid = import_transport_grid(grid)
    if getattr(receipt, "device_resident", False):
        from .native_device import floodwarp_device_interval

        return floodwarp_device_interval(
            grid, receipt, dispersion=dispersion,
            inflow_concentrations=inflow_concentrations,
            dispersion_boundaries=dispersion_boundaries,
            injection_concentration=injection_concentration,
            mass_loading_rate=mass_loading_rate,
            linked_injection_volume=linked_injection_volume,
            linked_extraction_volume=linked_extraction_volume,
            water_balance_atol=water_balance_atol,
            water_balance_rtol=water_balance_rtol,
        )
    packet = floodwarp_interval(
        grid,
        start_time=receipt.start_time,
        end_time=receipt.end_time,
        water_depth_start=receipt.water_depth_start,
        water_depth_end=receipt.water_depth_end,
        qx_volume=receipt.qx_volume,
        qy_volume=receipt.qy_volume,
        injection_depth=receipt.injection_depth,
        injection_concentration=injection_concentration,
        extraction_depth=receipt.extraction_depth,
        mass_loading=np.asarray(mass_loading_rate, dtype=np.float64) * receipt.duration,
        dispersion=_native_surface_dispersion(dispersion, grid),
        inflow_concentrations=inflow_concentrations,
        dispersion_boundaries=dispersion_boundaries,
        absolute_face_volumes=receipt.absolute_face_volumes,
        label=f"FloodWarp {receipt.method} accepted step {receipt.step_index}",
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    changes = {}
    for name, requested in (
        ("injection_volume", linked_injection_volume),
        ("extraction_volume", linked_extraction_volume),
    ):
        linked = np.asarray(requested, dtype=np.float64)
        if linked.shape == (grid.ny, grid.nx):
            linked = linked[None, ...]
        if linked.ndim == 0:
            linked = np.full(grid.shape, linked.item(), dtype=np.float64)
        if (
            linked.shape != grid.shape
            or np.any(~np.isfinite(linked))
            or np.any(linked < 0.0)
        ):
            raise ValueError(
                f"linked_{name} must be nonnegative scalar or cell-shaped m3."
            )
        actual = getattr(packet, name)
        if np.any(linked > actual):
            raise ValueError(f"A shared link cannot exceed the actual native {name}.")
        if np.any(linked != 0.0):
            changes[name] = actual - linked
    if changes:
        packet = replace(packet, **changes)
    return packet


def _validate_native_geometry(hydraulics: Any, transport: Any, *, geometry=None) -> None:
    for name in (
        "transport_geometry",
        "step_with_receipt",
        "capture_state",
        "restore_state",
    ):
        if not callable(getattr(hydraulics, name, None)):
            raise TypeError(
                f"Native FloodWarp coupling requires the public {name} method."
            )
    if geometry is None:
        geometry = hydraulics.transport_geometry()
    elif callable(getattr(hydraulics, "transport_state_device", None)):
        # The native public resident accessor retains configuration/structure
        # gates without copying the fixed active mask on every transaction.
        current = hydraulics.transport_state_device()
        if current["shape"] != (geometry["ny"], geometry["nx"]):
            raise ValueError("Native hydraulic geometry changed after binding.")
        if any(not np.array_equal(current[key], geometry[key]) for key in ("dx", "dy")):
            raise ValueError("Native hydraulic cell widths changed after binding.")
    if geometry.get("api_version") != FLOODWARP_RECEIPT_API:
        raise ValueError("Native FloodWarp receipt API version 1 is required.")
    if (
        geometry.get("hydraulic_geometry") != "coarse"
        or geometry.get("row_order") != "south_to_north"
    ):
        raise ValueError(
            "Native FloodWarp coupling requires coarse south-to-north geometry."
        )
    grid = transport.grid
    if grid.shape != (1, geometry["ny"], geometry["nx"]):
        raise ValueError("Native hydraulic and transport grid shapes differ.")
    if not np.allclose(
        grid.dx, geometry["dx"], rtol=1.0e-12, atol=0.0
    ) or not np.allclose(grid.dy, geometry["dy"], rtol=1.0e-12, atol=0.0):
        raise ValueError(
            "Native hydraulic and transport horizontal cell widths differ."
        )
    if not np.array_equal(grid.active[0], geometry["active_mask"]):
        raise ValueError("Native hydraulic and transport masks differ.")
    clock = getattr(transport, "current_time", getattr(transport, "time", None))
    if clock is None or (hasattr(transport, "backend") and transport.backend is None):
        raise RuntimeError(
            "Initialise the transport or particle state before live coupling."
        )
    if hydraulics.time != clock:
        raise ValueError("Native hydraulics and transport must start at the same time.")


def _stage_reversal(receipt: Any, atol: float, rtol: float) -> bool:
    if getattr(receipt, "device_resident", False):
        return receipt.has_stage_reversal(
            absolute_rate_tolerance=atol, relative_tolerance=rtol
        )
    for absolute, net in zip(
        receipt.absolute_face_volumes, (receipt.qx_volume, receipt.qy_volume)
    ):
        tolerance = atol * receipt.duration + rtol * np.maximum(absolute, np.abs(net))
        if np.any(absolute > np.abs(net) + tolerance):
            return True
    return False


def _resident_transport(consumers, requested, native_device):
    """Choose one receipt representation for the complete native transaction."""
    if requested is not None and not isinstance(requested, bool):
        raise TypeError("device_resident must be bool or None.")
    all_warp = all(
        getattr(item, "backend_name", getattr(item, "backend", None)) == "warp"
        for item in consumers
    )
    resident = all_warp if requested is None else requested
    if resident and not all_warp:
        raise ValueError("Resident native transactions require every consumer to use Warp.")
    if resident and any(str(item.device) != str(native_device) for item in consumers):
        raise ValueError("Resident native water and transport must share the same device.")
    return resident


def advance_floodwarp_step(
    hydraulics: Any,
    transport: TransientTransportSolver,
    *,
    remaining_time: float | None = None,
    fixed_dt: float | None = None,
    dispersion: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    injection_concentration: Any = 0.0,
    mass_loading_rate: Any = 0.0,
    observation_cells: Any | None = None,
    maximum_retries: int = 16,
    minimum_time_step: float | None = None,
    device_resident: bool | None = None,
) -> NativeFloodWarpAdvance:
    """Advance one real native hydraulic step and its solute transaction together.

    Native FV2 stage reversals trigger complete hydraulic/solute restore and a
    shorter hydraulic retry. Other errors restore both states and propagate.
    Accepted steps remain chronological: callers repeat this function to a
    target time, including any change in boundary or source direction. This
    routine does not operate the coupled surface/subsurface hydraulic scheduler.

    :param hydraulics: Native ``FullSWESolver``, ``FV2Solver`` or ``HancockSolver``.
    :param transport: Initialized transient solute solver on the matching grid.
    :param remaining_time: Maximum remaining duration to the coupled target.
    :param fixed_dt: Requested native timestep cap; native CFL still applies.
    :param dispersion: Physical dispersion field for the accepted interval.
    :param inflow_concentrations: Explicit advective boundary concentrations.
    :param dispersion_boundaries: Independent dispersive boundary concentrations.
    :param injection_concentration: Concentration of the actual native source water.
    :param mass_loading_rate: Additional nonnegative solute mass per second per cell.
    :param observation_cells: Requested solute observation indices.
    :param maximum_retries: Maximum native step reductions for internal stage reversal.
    :param minimum_time_step: Minimum reversal retry, defaulting to transport's limit.
    :param device_resident: ``None`` selects resident Warp receipts; ``False`` selects
        the explicit host reference path.
    """
    if not isinstance(transport, TransientTransportSolver):
        raise TypeError("transport must be a TransientTransportSolver.")
    _validate_native_geometry(hydraulics, transport)
    resident = _resident_transport((transport,), device_resident, hydraulics.device)
    if resident and not callable(getattr(hydraulics, "step_with_device_receipt", None)):
        raise ValueError("Resident native transport requires device water receipts.")
    if int(maximum_retries) != maximum_retries or maximum_retries < 0:
        raise ValueError("maximum_retries must be a nonnegative integer.")
    minimum = (
        transport.minimum_time_step if minimum_time_step is None else minimum_time_step
    )
    if not np.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("minimum_time_step must be finite and positive.")
    cap = float(hydraulics.maximum_dt)
    for name, value in (("remaining_time", remaining_time), ("fixed_dt", fixed_dt)):
        if value is not None:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
            cap = min(cap, float(value))
    hydraulic_checkpoint = (hydraulics.capture_device_state(slot=("native_solute", id(transport)))
        if resident else hydraulics.capture_state())
    transport_checkpoint = transport.checkpoint(slot=("native_solute", id(hydraulics))) if resident else transport.checkpoint()

    def restore_hydraulics():
        if resident:
            hydraulics.restore_device_state(state=hydraulic_checkpoint)
        else:
            hydraulics.restore_state(state=hydraulic_checkpoint)

    try:
        for attempt in range(int(maximum_retries) + 1):
            if resident:
                receipt = hydraulics.step_with_device_receipt(
                    remaining_time=cap, fixed_dt=cap, checkpoint=hydraulic_checkpoint
                )
            else:
                receipt = hydraulics.step_with_receipt(remaining_time=cap, fixed_dt=cap)
            _validate_receipt(receipt)
            if _stage_reversal(
                receipt, transport.water_balance_atol, transport.water_balance_rtol
            ):
                restore_hydraulics()
                transport.restore(transport_checkpoint)
                cap = 0.5 * receipt.duration
                if (
                    attempt == maximum_retries
                    or cap < minimum
                    or hydraulics.time + cap <= hydraulics.time
                ):
                    raise RuntimeError(
                        "Native FV2 stage reversal could not be resolved above the retry limit; "
                        "both hydraulic and solute states were restored."
                    )
                continue
            interval = floodwarp_receipt_interval(
                transport.grid,
                receipt,
                dispersion=dispersion,
                inflow_concentrations=inflow_concentrations,
                dispersion_boundaries=dispersion_boundaries,
                injection_concentration=injection_concentration,
                mass_loading_rate=mass_loading_rate,
                water_balance_atol=transport.water_balance_atol,
                water_balance_rtol=transport.water_balance_rtol,
            )
            report = transport.advance(interval, observation_cells=observation_cells)
            return NativeFloodWarpAdvance(receipt, report, attempt)
        raise RuntimeError(
            "Native FloodWarp retry loop did not produce an accepted receipt."
        )
    except BaseException:
        try:
            restore_hydraulics()
        finally:
            transport.restore(transport_checkpoint)
        raise
