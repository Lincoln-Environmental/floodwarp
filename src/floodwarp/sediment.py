"""Native suspended sediment, finite bed stock and explicit infiltration filtering."""

from floodwarp._transport_core.sediment import (
    NativeFloodWarpSedimentAdvance,
    SedimentAdvanceReport,
    SedimentResult,
    SedimentTransportSolver,
    advance_floodwarp_sediment_step,
    floodwarp_sediment_interval,
    manning_bed_shear,
)
from floodwarp._transport_setup import initial_water, transport_device, transport_grid


def create_sediment_transport(
    hydraulics,
    initial_concentration=0.0,
    *,
    bed_inventory=0.0,
    backend="warp",
    device=None,
    **solver_options,
):
    """Initialise suspended sediment and bed mass from native surface water.

    The hydraulic terrain is fixed. Bed inventory evolves as finite available
    sediment mass; it does not change the water solver's elevation field.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param initial_concentration: Initial suspended concentration, kg/m3.
    :param bed_inventory: Available bed sediment per horizontal area, kg/m2.
    :param backend: ``warp`` or ``numpy``.
    :param device: Device; defaults to the native device for Warp.
    :param solver_options: Sediment settling, erosion and numerical options.
    """
    solver = SedimentTransportSolver(
        transport_grid(hydraulics),
        backend=backend,
        device=transport_device(hydraulics, backend, device),
        **solver_options,
    )
    solver.reset(
        initial_concentration,
        water_volume=initial_water(hydraulics),
        bed_inventory=bed_inventory,
        start_time=hydraulics.time,
    )
    return solver


__all__ = [
    "NativeFloodWarpSedimentAdvance",
    "SedimentAdvanceReport",
    "SedimentResult",
    "SedimentTransportSolver",
    "advance_floodwarp_sediment_step",
    "create_sediment_transport",
    "floodwarp_sediment_interval",
    "manning_bed_shear",
]
