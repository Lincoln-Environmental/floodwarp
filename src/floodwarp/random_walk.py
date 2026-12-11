"""Native mass-carrying random walks for depth-averaged FloodWarp transport."""

from floodwarp._transport_core.particles.native import (
    NativeFloodWarpParticleAdvance,
    advance_floodwarp_random_walk,
)
from floodwarp._transport_core.random_walk import (
    RandomWalkAdvanceReport,
    RandomWalkFlowInterval,
    RandomWalkResult,
    RandomWalkSnapshot,
    RandomWalkStatus,
    RandomWalkTransportSolver,
)
from floodwarp._transport_setup import (
    initial_water,
    surface_positions,
    transport_device,
    transport_grid,
)


def create_random_walk(
    hydraulics,
    positions,
    masses,
    *,
    source_ids=None,
    retained_mass=0.0,
    cell_indices=None,
    backend="warp",
    device=None,
    **solver_options,
):
    """Initialise weighted solute parcels against live native water storage.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param positions: Physical xy or xyz release positions, shape (n,2/3).
    :param masses: Nonnegative parcel masses, scalar or shape (n,).
    :param source_ids: Optional integer provenance labels, shape (n,).
    :param retained_mass: Additional mass per initially dry cell.
    :param cell_indices: Optional explicit flat active cell ownership.
    :param backend: ``warp`` or ``numpy``.
    :param device: Device; defaults to the native device for Warp.
    :param solver_options: RandomWalkTransportSolver seed, stepping and source options.
    """
    solver = RandomWalkTransportSolver(
        transport_grid(hydraulics),
        backend=backend,
        device=transport_device(hydraulics, backend, device),
        **solver_options,
    )
    solver.reset(
        surface_positions(positions),
        masses,
        water_volume=initial_water(hydraulics),
        start_time=hydraulics.time,
        source_ids=source_ids,
        retained_mass=retained_mass,
        cell_indices=cell_indices,
    )
    return solver


__all__ = [
    "NativeFloodWarpParticleAdvance",
    "RandomWalkAdvanceReport",
    "RandomWalkFlowInterval",
    "RandomWalkResult",
    "RandomWalkSnapshot",
    "RandomWalkStatus",
    "RandomWalkTransportSolver",
    "advance_floodwarp_random_walk",
    "create_random_walk",
]
