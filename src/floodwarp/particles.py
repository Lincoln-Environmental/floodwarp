"""Native ordinary advective path tracking on accepted FloodWarp water receipts."""

from floodwarp._transport_core.particles import (
    LayeredParticleGrid,
    ParticleAdvanceReport,
    ParticleCellGeometry,
    ParticleFlowInterval,
    ParticleResult,
    ParticleSnapshot,
    ParticleStatus,
    ParticleTracker,
    floodwarp_particle_interval,
)
from floodwarp._transport_core.particles.native import (
    NativeFloodWarpParticleAdvance,
    advance_floodwarp_particles,
)
from floodwarp._transport_setup import (
    surface_positions,
    transport_device,
    transport_grid,
)


def create_particle_tracker(
    hydraulics,
    positions,
    *,
    source_ids=None,
    weights=None,
    cell_indices=None,
    backend="warp",
    device=None,
    **tracker_options,
):
    """Release ordinary markers at the native clock on its surface grid.

    Ordinary marker weights are statistical labels, not a solute mass budget.
    Use random walks for mass-carrying dispersive parcels. For depth-averaged
    flow, two-column xy positions acquire the passive bookkeeping z=0.5.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    :param positions: Physical xy or xyz release coordinates, shape (n,2/3).
    :param source_ids: Optional integer source provenance, shape (n,).
    :param weights: Optional positive statistical marker weights, shape (n,).
    :param cell_indices: Optional explicit flat active cell ownership.
    :param backend: ``warp`` or ``numpy``.
    :param device: Device; defaults to the native device for Warp.
    :param tracker_options: ParticleTracker direction, sink policy and tolerances.
    """
    tracker = ParticleTracker(
        transport_grid(hydraulics),
        backend=backend,
        device=transport_device(hydraulics, backend, device),
        **tracker_options,
    )
    tracker.reset(
        surface_positions(positions),
        start_time=hydraulics.time,
        source_ids=source_ids,
        weights=weights,
        cell_indices=cell_indices,
    )
    return tracker


__all__ = [
    "LayeredParticleGrid",
    "NativeFloodWarpParticleAdvance",
    "ParticleAdvanceReport",
    "ParticleCellGeometry",
    "ParticleFlowInterval",
    "ParticleResult",
    "ParticleSnapshot",
    "ParticleStatus",
    "ParticleTracker",
    "advance_floodwarp_particles",
    "create_particle_tracker",
    "floodwarp_particle_interval",
]
