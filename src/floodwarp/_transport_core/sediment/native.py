"""Atomic suspended-sediment coupling to the native FloodWarp API version 1 receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.flow import FlowInterval
from ..transport.native_floodwarp import (
    _resident_transport,
    _stage_reversal,
    _validate_native_geometry,
    _validate_receipt,
    floodwarp_receipt_interval,
)
from ..transport.transient import TransientAdvanceReport
from .solver import SedimentTransportSolver


@dataclass(frozen=True)
class NativeFloodWarpSedimentAdvance:
    """One committed native hydraulic and suspended/bed sediment transaction.

    :param receipt: Actual accepted native hydraulic receipt.
    :param transport: Total suspended-plus-bed transport budget and observations.
    :param reversal_retries: Native trials restored because of stage reversals.
    :param bed_shear_stress: Prescribed or endpoint-averaged shear used, Pa.
    """

    receipt: Any
    transport: TransientAdvanceReport
    reversal_retries: int
    bed_shear_stress: Any


def _surface_field(value: Any, grid: StructuredGrid3D, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if values.shape == (grid.ny, grid.nx):
        values = values[None, ...]
    try:
        values = np.broadcast_to(values, grid.shape).copy()
    except ValueError as error:
        raise ValueError(f"{name} must be scalar or a surface cell field.") from error
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return values


def manning_bed_shear(
    water_depth: Any,
    momentum_x: Any,
    momentum_y: Any,
    manning_n: Any,
    *,
    water_density: float = 1000.0,
    gravity: float = 9.81,
    dry_depth: float = 0.0,
) -> np.ndarray:
    """Estimate bed shear from the Manning resistance law, in Pa.

    This uses a supplied instantaneous state, not an integrated native friction
    impulse. Roughness is explicit; private hydraulic fields are never accessed.

    :param water_depth: Nonnegative water depth, m.
    :param momentum_x: Depth times x velocity, m2/s.
    :param momentum_y: Depth times y velocity, m2/s.
    :param manning_n: Nonnegative Manning roughness, s/m^(1/3).
    :param water_density: Positive fluid density, kg/m3.
    :param gravity: Positive gravitational acceleration, m/s2.
    :param dry_depth: Cells at or below this nonnegative depth have zero shear.
    """
    h, hu, hv, roughness = np.broadcast_arrays(
        np.asarray(water_depth, dtype=np.float64),
        np.asarray(momentum_x, dtype=np.float64),
        np.asarray(momentum_y, dtype=np.float64),
        np.asarray(manning_n, dtype=np.float64),
    )
    for values in (h, hu, hv, roughness):
        if np.any(~np.isfinite(values)):
            raise ValueError("Manning shear fields must be finite.")
    if np.any(h < 0.0) or np.any(roughness < 0.0):
        raise ValueError("Water depth and Manning roughness must be nonnegative.")
    for name, value in (("water_density", water_density), ("gravity", gravity)):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if not np.isfinite(dry_depth) or dry_depth < 0.0:
        raise ValueError("dry_depth must be finite and nonnegative.")
    shear = np.zeros(h.shape, dtype=np.float64)
    wet = h > dry_depth
    shear[wet] = (
        water_density
        * gravity
        * roughness[wet] ** 2
        * ((hu[wet] / h[wet]) ** 2 + (hv[wet] / h[wet]) ** 2)
        / np.cbrt(h[wet])
    )
    if np.any(~np.isfinite(shear)):
        raise ValueError("Manning shear overflows for the supplied state.")
    return shear


def floodwarp_sediment_interval(
    grid: StructuredGrid3D,
    receipt: Any,
    *,
    infiltration_transmission: Any = 0.0,
    dispersion: Any = 0.0,
    inflow_concentrations: Mapping[str, Any] | None = None,
    dispersion_boundaries: Mapping[str, Any] | None = None,
    injection_concentration: Any = 0.0,
    mass_loading_rate: Any = 0.0,
    water_balance_atol: float = 1.0e-12,
    water_balance_rtol: float = 1.0e-10,
    _device_workspace: Any = None,
) -> FlowInterval:
    """Map actual native water transfers with explicit sediment transmission.

    A fraction f of infiltrating water carries local suspended concentration.
    The remaining water leaves without sediment: the generic packet represents
    this with its water-only removal channel (named ``evaporation_volume``).
    It is infiltration, not physical evaporation. Rejected sediment remains in
    suspension until settling or complete drying deposits it; no filter cake or
    receiving subsurface sediment state is inferred.

    :param grid: Matching one-layer FloodWarp transport grid.
    :param receipt: Accepted native FV1/FV2 hydraulic receipt.
    :param infiltration_transmission: Fraction in [0,1], scalar or cell field.
    :param dispersion: Horizontal sediment mixing tensor, m2/s.
    :param inflow_concentrations: Explicit advective inlet sediment concentrations.
    :param dispersion_boundaries: Independent diffusive reservoir concentrations.
    :param injection_concentration: Concentration of actual rain/source water.
    :param mass_loading_rate: Additional suspended sediment mass, kg/s/cell.
    :param water_balance_atol: Absolute hydraulic balance tolerance, m3/s.
    :param water_balance_rtol: Relative hydraulic balance tolerance.
    """
    if grid.nz != 1:
        raise ValueError("FloodWarp sediment requires a one-layer surface grid.")
    if getattr(receipt, "device_resident", False):
        packet = floodwarp_receipt_interval(
            grid, receipt, dispersion=dispersion,
            inflow_concentrations=inflow_concentrations,
            dispersion_boundaries=dispersion_boundaries,
            injection_concentration=injection_concentration,
            mass_loading_rate=mass_loading_rate,
            water_balance_atol=water_balance_atol,
            water_balance_rtol=water_balance_rtol,
        )
        from .warp_backend import split_infiltration_device

        return split_infiltration_device(packet, infiltration_transmission, workspace=_device_workspace)
    transmission = _surface_field(
        infiltration_transmission, grid, "infiltration_transmission"
    )
    if np.any(transmission > 1.0):
        raise ValueError("infiltration_transmission must be in [0,1].")
    packet = floodwarp_receipt_interval(
        grid,
        receipt,
        dispersion=dispersion,
        inflow_concentrations=inflow_concentrations,
        dispersion_boundaries=dispersion_boundaries,
        injection_concentration=injection_concentration,
        mass_loading_rate=mass_loading_rate,
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )
    return replace(
        packet,
        extraction_volume=transmission * packet.extraction_volume,
        evaporation_volume=packet.evaporation_volume
        + (1.0 - transmission) * packet.extraction_volume,
    )


def _native_shear(hydraulics: Any, manning_n: Any, water_density: float) -> np.ndarray:
    hu, hv = hydraulics.get_momentum()
    return manning_bed_shear(
        hydraulics.get_water_depth(),
        hu,
        hv,
        manning_n,
        water_density=water_density,
        gravity=hydraulics.gravity,
        dry_depth=hydraulics.dry_depth,
    )


def _native_device_shear(hydraulics: Any, sediment: SedimentTransportSolver,
        receipt: Any, manning_n: Any, water_density: float) -> Any:
    """Return endpoint-average shear in the sediment backend's device workspace."""
    return sediment.backend.endpoint_manning_shear(
        receipt.q_start, receipt.q_end, manning_n,
        water_density=water_density, gravity=hydraulics.gravity,
        dry_depth=hydraulics.dry_depth,
    )


def advance_floodwarp_sediment_step(
    hydraulics: Any,
    sediment: SedimentTransportSolver,
    *,
    bed_shear_stress: Any | None = None,
    manning_n: Any | None = None,
    water_density: float = 1000.0,
    infiltration_transmission: Any = 0.0,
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
) -> NativeFloodWarpSedimentAdvance:
    """Commit one live FloodWarp and sediment step together, or restore both.

    Supply either a prescribed interval shear or explicit Manning roughness.
    In the latter case shear is the arithmetic mean of the starting and ending
    public native states. It is an endpoint approximation, not stage quadrature;
    refine hydraulic steps for rapidly changing flow. Hydraulic bed elevation is
    fixed. Hidden FV2 flux reversals trigger shorter hydraulic retries.

    :param hydraulics: Native FullSWESolver or FV2Solver receipt provider.
    :param sediment: Initialised matching one-class suspended sediment solver.
    :param bed_shear_stress: Prescribed nonnegative interval shear, Pa.
    :param manning_n: Explicit roughness for endpoint-averaged Manning shear.
    :param water_density: Positive water density for Manning shear, kg/m3.
    :param infiltration_transmission: Fraction of concentration carried into soil.
    :param remaining_time: Maximum remaining hydraulic duration, s.
    :param fixed_dt: Requested native timestep cap, s; hydraulic CFL still applies.
    :param dispersion: Horizontal sediment mixing tensor, m2/s.
    :param inflow_concentrations: Advective inlet suspended concentrations, kg/m3.
    :param dispersion_boundaries: Diffusive reservoir concentrations, kg/m3.
    :param injection_concentration: Rain/source concentration, kg/m3.
    :param mass_loading_rate: Additional suspended loading, kg/s/cell.
    :param observation_cells: Optional flat or (z,y,x) observation indices.
    :param maximum_retries: Maximum native retries after internal flux reversal.
    :param minimum_time_step: Positive minimum hydraulic retry duration.
    :param device_resident: ``None`` selects resident receipts for Warp;
        ``False`` selects explicit host receipts. Resident report arrays remain
        on device until the caller requests ``numpy()`` or receipt ``to_host()``.
    """
    if not isinstance(sediment, SedimentTransportSolver):
        raise TypeError("sediment must be a SedimentTransportSolver.")
    resident = _resident_transport((sediment,), device_resident, hydraulics.device)
    if resident and (sediment.backend_name != "warp" or not callable(
            getattr(hydraulics, "step_with_device_receipt", None))):
        raise ValueError("Resident sediment requires Warp transport and native device receipts.")
    _validate_native_geometry(hydraulics, sediment)
    if bed_shear_stress is not None and manning_n is not None:
        raise ValueError("Supply prescribed bed_shear_stress or manning_n, not both.")
    if bed_shear_stress is None and manning_n is None:
        raise ValueError(
            "Specify bed_shear_stress (including zero) or explicit manning_n."
        )
    prescribed = None
    if bed_shear_stress is not None:
        prescribed = (bed_shear_stress if resident else
            _surface_field(bed_shear_stress, sediment.grid, "bed_shear_stress"))
    shear_start = None
    if manning_n is not None and not resident:
        shear_start = _native_shear(hydraulics, manning_n, water_density)
    if int(maximum_retries) != maximum_retries or maximum_retries < 0:
        raise ValueError("maximum_retries must be a nonnegative integer.")
    minimum = (
        sediment.minimum_time_step if minimum_time_step is None else minimum_time_step
    )
    if not np.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("minimum_time_step must be finite and positive.")
    cap = float(hydraulics.maximum_dt)
    for name, value in (("remaining_time", remaining_time), ("fixed_dt", fixed_dt)):
        if value is not None:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
            cap = min(cap, float(value))
    hydraulic_checkpoint = (hydraulics.capture_device_state(slot=("sediment", id(sediment)))
        if resident else hydraulics.capture_state())
    sediment_checkpoint = sediment.checkpoint(slot=("native_sediment", id(hydraulics))) if resident else sediment.checkpoint()

    def restore_hydraulics():
        if resident:
            hydraulics.restore_device_state(state=hydraulic_checkpoint)
        else:
            hydraulics.restore_state(state=hydraulic_checkpoint)

    try:
        for attempt in range(int(maximum_retries) + 1):
            if resident:
                receipt = hydraulics.step_with_device_receipt(
                    remaining_time=cap, fixed_dt=cap, checkpoint=hydraulic_checkpoint)
            else:
                receipt = hydraulics.step_with_receipt(remaining_time=cap, fixed_dt=cap)
            _validate_receipt(receipt)
            if _stage_reversal(
                receipt, sediment.water_balance_atol, sediment.water_balance_rtol
            ):
                restore_hydraulics()
                sediment.restore(sediment_checkpoint)
                cap = 0.5 * receipt.duration
                if (
                    attempt == maximum_retries
                    or cap < minimum
                    or hydraulics.time + cap <= hydraulics.time
                ):
                    raise RuntimeError(
                        "Native sediment coupling could not resolve FV2 stage reversal."
                    )
                continue
            packet = floodwarp_sediment_interval(
                sediment.grid,
                receipt,
                infiltration_transmission=infiltration_transmission,
                dispersion=dispersion,
                inflow_concentrations=inflow_concentrations,
                dispersion_boundaries=dispersion_boundaries,
                injection_concentration=injection_concentration,
                mass_loading_rate=mass_loading_rate,
                water_balance_atol=sediment.water_balance_atol,
                water_balance_rtol=sediment.water_balance_rtol,
                _device_workspace=sediment.backend if resident else None,
            )
            if prescribed is None:
                if resident:
                    shear = _native_device_shear(hydraulics, sediment, receipt, manning_n, water_density)
                else:
                    shear_end = _native_shear(hydraulics, manning_n, water_density)
                    shear = _surface_field(
                        0.5 * (shear_start + shear_end), sediment.grid, "bed shear"
                    )
            else:
                shear = prescribed if resident else prescribed.copy()
            report = sediment.advance(
                packet, bed_shear_stress=shear, observation_cells=observation_cells
            )
            if resident:
                from .warp_backend import wp

                shear = wp.clone(sediment.backend.bed_shear).reshape(sediment.grid.shape)
            else:
                shear.flags.writeable = False
            return NativeFloodWarpSedimentAdvance(receipt, report, attempt, shear)
        raise RuntimeError(
            "Native sediment coupling did not produce an accepted receipt."
        )
    except BaseException:
        try:
            restore_hydraulics()
        finally:
            sediment.restore(sediment_checkpoint)
        raise
