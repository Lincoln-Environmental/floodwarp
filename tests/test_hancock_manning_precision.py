"""Exercise typed Manning arithmetic without reducing state precision."""

import numpy as np
import pytest
import warp as wp

from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import create_model


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable"),
)])
def test_hancock_manning_fp32_power_on_shallow_high_datum_plane(device):
    grade, depth, manning, datum = 0.005, 0.0002, 0.035, 1.0e6
    bed = np.broadcast_to(datum - grade * (np.arange(32) + 0.5), (4, 32))
    terrain = terrain_from_array(
        elevation=bed, dx=1.0, dy=1.0, row_order="south_to_north",
        vertical_datum="local",
    )
    bx, by = boundary_faces(terrain=terrain)
    bx[:, -1] = 2
    options = dict(
        terrain=terrain, solver_method="hancock", manning_n=manning, device=device,
        initial_depth=depth, explicit_maximum_dt=0.02, boundary_qx=bx, boundary_qy=by,
    )
    reference = create_model(**options).solver
    mixed = create_model(**options, manning_precision="fp32_power").solver
    moment = depth ** (5.0 / 3.0) * np.sqrt(grade) / manning
    for solver in (reference, mixed):
        solver.set_momentum(hu=moment, hv=0.0)
        solver.run_device_loop(duration=4.0)
        assert solver.q.dtype == wp.vec3d
        balance = solver.cumulative_accounting()
        assert abs(balance["residual"]) <= 1.0e-8 * max(1.0, solver.initial_volume)
    np.testing.assert_allclose(mixed.get_water_depth(), reference.get_water_depth(), rtol=0.0, atol=1.0e-9)
    reference_flux = reference.get_cumulative_face_volumes()["qx"][:, 16]
    mixed_flux = mixed.get_cumulative_face_volumes()["qx"][:, 16]
    np.testing.assert_allclose(mixed_flux, reference_flux, rtol=2.0e-6, atol=0.0)
    with pytest.raises(ValueError, match="configuration"):
        reference.restore_state(state=mixed.capture_state())
