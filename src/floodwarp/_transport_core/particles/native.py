"""Concentration-free mappings of accepted native water receipts for pathlines.

These helpers use the existing verified hydraulic receipt converters. Zero
concentrations are internal placeholders required by their solute interface;
particle positions depend only on physical water and accepted water transfers.
They do not advance either native hydraulic model or change its accepted state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.flow import FlowInterval
from ..transport.native_floodwarp import (
    _stage_reversal,
    _resident_transport,
    _validate_native_geometry,
    _validate_receipt,
    floodwarp_receipt_interval,
)


def _zero_inflow() -> dict[str, float]:
    return {"xmin": 0.0, "xmax": 0.0, "ymin": 0.0, "ymax": 0.0, "zmin": 0.0, "zmax": 0.0}


def floodwarp_particle_interval(
    grid: StructuredGrid3D,
    receipt: Any,
    *,
    water_balance_atol: float = 1e-12,
    water_balance_rtol: float = 1e-10,
) -> FlowInterval:
    """Map a committed native FV1 or FV2 MUSCL/SSPRK2 water receipt.

    Physical surface water is depth times area. Infiltration remains a cell
    extraction, so a tracker using its default sink policy terminates there.
    This does not create a geometric particle crossing into the subsurface.

    :param grid: Matching one-layer coarse surface grid in physical x/y order.
    :param receipt: Accepted native receipt with API version 1.
    :param water_balance_atol: Absolute permitted local water defect, m3/s.
    :param water_balance_rtol: Relative permitted local water defect.
    """
    return floodwarp_receipt_interval(
        grid,
        receipt,
        inflow_concentrations=_zero_inflow(),
        water_balance_atol=water_balance_atol,
        water_balance_rtol=water_balance_rtol,
    )


@dataclass(frozen=True, slots=True)
class NativeFloodWarpParticleAdvance:
    """One committed native water step and its ordinary or mass-parcel advance.

    :param receipt: Accepted immutable native FV1/FV2 water receipt.
    :param transport: Accepted particle or random-walk report.
    :param reversal_retries: Restored hydraulic trials with opposing FV2 stages.
    """

    receipt: Any
    transport: Any
    reversal_retries: int


def _advance_native_particle(
    hydraulics,
    consumer,
    *,
    remaining_time,
    fixed_dt,
    dispersion,
    inflow_concentrations,
    injection_concentration,
    mass_loading_rate,
    maximum_retries,
    minimum_time_step,
    device_resident,
):
    _validate_native_geometry(hydraulics, consumer)
    resident = _resident_transport((consumer,), device_resident, hydraulics.device)
    if resident and not callable(getattr(hydraulics, "step_with_device_receipt", None)):
        raise ValueError("Resident native particles require device water receipts.")
    if int(maximum_retries) != maximum_retries or maximum_retries < 0:
        raise ValueError("maximum_retries must be a nonnegative integer.")
    minimum = 1.0e-12 if minimum_time_step is None else minimum_time_step
    if not np.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("minimum_time_step must be finite and positive.")
    cap = float(hydraulics.maximum_dt)
    for name, value in (("remaining_time", remaining_time), ("fixed_dt", fixed_dt)):
        if value is not None:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
            cap = min(cap, float(value))
    hydraulic_checkpoint = (hydraulics.capture_device_state(slot=("native_particles", id(consumer)))
        if resident else hydraulics.capture_state())
    particle_checkpoint = (consumer.checkpoint(slot=("native_particles", id(hydraulics)))
        if resident else consumer.checkpoint())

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
                receipt, consumer.water_balance_atol, consumer.water_balance_rtol
            ):
                restore_hydraulics()
                consumer.restore(particle_checkpoint)
                cap = 0.5 * receipt.duration
                if (
                    attempt == maximum_retries
                    or cap < minimum
                    or hydraulics.time + cap <= hydraulics.time
                ):
                    raise RuntimeError(
                        "Native FV2 stage reversal exceeded the retry limit; "
                        "hydraulic and particle states were restored."
                    )
                continue
            interval = floodwarp_receipt_interval(
                consumer.grid,
                receipt,
                dispersion=dispersion,
                inflow_concentrations=inflow_concentrations,
                injection_concentration=injection_concentration,
                mass_loading_rate=mass_loading_rate,
                water_balance_atol=consumer.water_balance_atol,
                water_balance_rtol=consumer.water_balance_rtol,
            )
            report = consumer.advance(interval)
            return NativeFloodWarpParticleAdvance(receipt, report, attempt)
        raise RuntimeError(
            "Native FloodWarp retry loop did not produce an accepted receipt."
        )
    except BaseException:
        try:
            restore_hydraulics()
        finally:
            consumer.restore(particle_checkpoint)
        raise


def advance_floodwarp_particles(
    hydraulics,
    tracker,
    *,
    remaining_time=None,
    fixed_dt=None,
    maximum_retries=16,
    minimum_time_step=None,
    device_resident=None,
):
    """Advance native flow and forward ordinary markers in one transaction.

    Backward paths use saved accepted receipts, without stepping flow backward.
    Default sink policy stops markers in infiltrating cells; it is not a
    fractional solute-capture model. FV2 stage reversals retry shorter water
    steps before marker motion. Any failure restores both solvers completely.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param tracker: Initialised matching forward ParticleTracker.
    :param remaining_time: Maximum remaining duration to the target time.
    :param fixed_dt: Native timestep cap; native CFL still applies.
    :param maximum_retries: Maximum step reductions for internal stage reversal.
    :param minimum_time_step: Smallest permitted reversal retry, seconds.
    :param device_resident: ``None`` selects resident receipts for Warp consumers;
        ``False`` selects the explicit host reference path.
    """
    from .tracking import ParticleTracker

    if not isinstance(tracker, ParticleTracker):
        raise TypeError("tracker must be a ParticleTracker.")
    if tracker.direction != "forward":
        raise ValueError(
            "Live hydraulic stepping requires forward markers; use saved receipts backward."
        )
    return _advance_native_particle(
        hydraulics,
        tracker,
        remaining_time=remaining_time,
        fixed_dt=fixed_dt,
        dispersion=0.0,
        inflow_concentrations=_zero_inflow(),
        injection_concentration=0.0,
        mass_loading_rate=0.0,
        maximum_retries=maximum_retries,
        minimum_time_step=minimum_time_step,
        device_resident=device_resident,
    )


def advance_floodwarp_random_walk(
    hydraulics,
    walk,
    *,
    remaining_time=None,
    fixed_dt=None,
    dispersion=0.0,
    inflow_concentrations=None,
    injection_concentration=0.0,
    mass_loading_rate=0.0,
    maximum_retries=16,
    minimum_time_step=None,
    device_resident=None,
):
    """Advance native flow and weighted random walks in one transaction.

    Physical water includes availability-limited infiltration and rain. Mass
    sources create weighted parcels, extraction exports mass, and dry residue
    is retained. Rollback also restores particle IDs and the random step index.
    Scalar dispersion denotes horizontal surface mixing in m2/s.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param walk: Initialised matching RandomWalkTransportSolver.
    :param remaining_time: Maximum remaining duration to the target time.
    :param fixed_dt: Native timestep cap; native CFL still applies.
    :param dispersion: Scalar, diagonal or full surface dispersion tensor.
    :param inflow_concentrations: Explicit boundary solute concentrations.
    :param injection_concentration: Actual rain/source concentration, kg/m3.
    :param mass_loading_rate: Additional mass loading per cell, kg/s.
    :param maximum_retries: Maximum step reductions for internal stage reversal.
    :param minimum_time_step: Smallest permitted reversal retry, seconds.
    :param device_resident: ``None`` selects resident receipts for Warp consumers;
        ``False`` selects the explicit host reference path.
    """
    from ..random_walk import RandomWalkTransportSolver

    if not isinstance(walk, RandomWalkTransportSolver):
        raise TypeError("walk must be a RandomWalkTransportSolver.")
    return _advance_native_particle(
        hydraulics,
        walk,
        remaining_time=remaining_time,
        fixed_dt=fixed_dt,
        dispersion=dispersion,
        inflow_concentrations=inflow_concentrations,
        injection_concentration=injection_concentration,
        mass_loading_rate=mass_loading_rate,
        maximum_retries=maximum_retries,
        minimum_time_step=minimum_time_step,
        device_resident=device_resident,
    )
