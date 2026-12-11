"""Native conservative solute transport and shared surface/subsurface exchanges.

All implementations are owned by FloodWarp. No separate universal solver is
required. Live updates use actual accepted native water volumes and advance
hydraulics and solute in one rollback transaction.
"""

from floodwarp._transport_core.backend import PrecisionPolicy
from floodwarp._transport_core.mesh import StructuredGrid3D, TerrainGrid3D
from floodwarp._transport_core.transport import (
    CoupledAdvanceReport,
    CoupledTransportSolver,
    ExchangeLinks,
    FlowInterval,
    NativeFloodWarpAdvance,
    TransientAdvanceReport,
    TransientTransportResult,
    TransientTransportSolver,
    TransportBudget,
    TransportProblem,
    TransportResult,
    TransportSolver,
    advance_floodwarp_step,
    floodwarp_interval,
    floodwarp_receipt_interval,
    hydrodynamic_dispersion,
    import_exchange_links,
    import_flow_interval,
    import_transport_grid,
    pore_velocity,
)
from floodwarp._transport_setup import initial_water, transport_device, transport_grid


def create_solute_transport(
    hydraulics,
    initial_concentration=0.0,
    *,
    retained_mass=0.0,
    backend="warp",
    device=None,
    **solver_options,
):
    """Initialise solute from the live native depth, active mask and clock.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param initial_concentration: Scalar or cell-shaped aqueous concentration.
    :param retained_mass: Immobile mass per initially dry cell.
    :param backend: ``warp`` or the ``numpy`` reference backend.
    :param device: Explicit device; defaults to the native device for Warp.
    :param solver_options: TransientTransportSolver numerical options.
    """
    solver = TransientTransportSolver(
        transport_grid(hydraulics),
        backend=backend,
        device=transport_device(hydraulics, backend, device),
        **solver_options,
    )
    solver.reset(
        initial_concentration,
        water_volume=initial_water(hydraulics),
        retained_mass=retained_mass,
        start_time=hydraulics.time,
    )
    return solver


__all__ = [
    "CoupledAdvanceReport",
    "CoupledTransportSolver",
    "ExchangeLinks",
    "FlowInterval",
    "NativeFloodWarpAdvance",
    "PrecisionPolicy",
    "StructuredGrid3D",
    "TerrainGrid3D",
    "TransientAdvanceReport",
    "TransientTransportResult",
    "TransientTransportSolver",
    "TransportBudget",
    "TransportProblem",
    "TransportResult",
    "TransportSolver",
    "advance_floodwarp_step",
    "create_solute_transport",
    "floodwarp_interval",
    "floodwarp_receipt_interval",
    "hydrodynamic_dispersion",
    "import_exchange_links",
    "import_flow_interval",
    "import_transport_grid",
    "pore_velocity",
    "transport_grid",
]
