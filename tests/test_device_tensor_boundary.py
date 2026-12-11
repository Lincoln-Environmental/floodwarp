"""Preserve Cartesian boundary cross terms at the existing PSD roundoff gate."""

import numpy as np

from floodwarp.transport import FlowInterval, StructuredGrid3D
from floodwarp._transport_core.transport.device_flow import DeviceFlowInterval


def test_zero_normal_diagonal_keeps_admissible_boundary_cross_term():
    grid = StructuredGrid3D(1, 3, 1, y_faces=np.arange(4.0))
    # The existing 256-epsilon PSD gate accepts this roundoff-sized negative
    # eigenvalue. Its Cartesian tangential boundary derivative still applies.
    tensor = np.array([[0.0, 1.0e-8, 0.0], [1.0e-8, 1.0, 0.0], [0.0, 0.0, 1.0]])
    packet = FlowInterval(0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        dispersion=tensor, dispersion_boundaries={"xmin": np.array([[0.0, 1.0, 2.0]])})
    reference = packet.prepare(grid)._start_problem
    actual = DeviceFlowInterval.from_host(packet, grid, "cpu").prepare(grid)._start_problem
    indices = reference._side_face_indices["xmin"]
    np.testing.assert_allclose(reference.dispersion_offset[indices], -1.0e-8,
        rtol=0.0, atol=1.0e-23)
    np.testing.assert_allclose(actual.dispersion_offset.numpy(), reference.dispersion_offset,
        rtol=0.0, atol=1.0e-23)
