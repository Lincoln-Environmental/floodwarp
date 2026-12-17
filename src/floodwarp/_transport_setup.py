"""Native surface geometry and initial water for owned transport solvers."""

from __future__ import annotations

import numpy as np
from floodwarp.refinement import axis_edges

from floodwarp._transport_core.mesh import StructuredGrid3D


def transport_grid(hydraulics) -> StructuredGrid3D:
    """Build the matching one-layer transport grid from public native geometry.

    Horizontal coordinates start at zero and increase east/north. The unit z
    interval is a bookkeeping coordinate for depth-averaged surface transport;
    physical water volume always comes from depth times horizontal cell area.

    :param hydraulics: Native coarse FullSWESolver or FV2Solver.
    """
    geometry = hydraulics.transport_geometry()
    if geometry.get("api_version") != 1:
        raise ValueError("FloodWarp accepted-water receipt API version 1 is required.")
    if (
        geometry.get("hydraulic_geometry") != "coarse"
        or geometry.get("row_order") != "south_to_north"
    ):
        raise ValueError("Native transport requires coarse south-to-north geometry.")
    return StructuredGrid3D(
        geometry["nx"],
        geometry["ny"],
        1,
        x_faces=axis_edges(geometry["dx"], geometry["nx"]),
        y_faces=axis_edges(geometry["dy"], geometry["ny"]),
        z_faces=[0.0, 1.0],
        active=np.asarray(geometry["active_mask"], dtype=bool)[None, ...],
    )


def initial_water(hydraulics) -> np.ndarray:
    # Use exactly the same physical-cell area and multiplication ordering as
    # accepted receipt conversion; the initial continuity check is exact.
    grid = transport_grid(hydraulics)
    area = grid.dy[None, :, None] * grid.dx[None, None, :]
    return hydraulics.get_water_depth()[None, ...] * area


def transport_device(hydraulics, backend, device):
    if device is not None:
        return str(device)
    return str(hydraulics.device) if backend == "warp" else "cpu"


def surface_positions(positions) -> np.ndarray:
    values = np.asarray(positions, dtype=float)
    if values.ndim == 2 and values.shape[1] == 2:
        values = np.column_stack((values, np.full(values.shape[0], 0.5)))
    return values
