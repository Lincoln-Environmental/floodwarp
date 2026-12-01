"""Exercise typed Manning arithmetic without reducing state precision."""

import numpy as np
import pytest
import warp as wp

from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import create_model


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable"),
)])
def test_hancock_mixed_arithmetic_on_shallow_high_datum_plane(device, tmp_path):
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
    reference = create_model(**options, manning_precision="fp64").solver
    mixed = create_model(**options).solver
    mixed_flux = create_model(**options, flux_precision="fp32_wet").solver
    combined = create_model(
        **options, flux_precision="fp32_wet", predictor_precision="fp32_advection",
    ).solver
    moment = depth ** (5.0 / 3.0) * np.sqrt(grade) / manning
    for solver in (reference, mixed, mixed_flux, combined):
        solver.set_momentum(hu=moment, hv=0.0)
        solver.run_device_loop(duration=4.0)
        assert solver.q.dtype == wp.vec3d
        balance = solver.cumulative_accounting()
        assert abs(balance["residual"]) <= 1.0e-8 * max(1.0, solver.initial_volume)
    reference_flux = reference.get_cumulative_face_volumes()["qx"][:, 16]
    for solver in (mixed, mixed_flux, combined):
        np.testing.assert_allclose(solver.get_water_depth(), reference.get_water_depth(), rtol=0.0, atol=1.0e-9)
        observed_flux = solver.get_cumulative_face_volumes()["qx"][:, 16]
        np.testing.assert_allclose(observed_flux, reference_flux, rtol=2.0e-6, atol=0.0)
    with pytest.raises(ValueError, match="configuration"):
        reference.restore_state(state=mixed.capture_state())
    with pytest.raises(ValueError, match="configuration"):
        mixed.restore_state(state=mixed_flux.capture_state())
    path = tmp_path / "mixed_contact.npz"
    with pytest.raises(ValueError, match="configuration"):
        mixed_flux.restore_state(state=combined.capture_state())
    combined.save_checkpoint(path=path)
    resumed = create_model(
        **options, flux_precision="fp32_wet", predictor_precision="fp32_advection",
    ).solver
    resumed.load_checkpoint(path=path)
    for solver in (resumed, combined):
        solver.run_device_loop(duration=0.1)
    np.testing.assert_array_equal(resumed.get_conservative_state(), combined.get_conservative_state())


@pytest.mark.parametrize("predictor_precision", ["fp64", "fp32_advection"])
def test_mixed_contact_pressure_preserves_a_partly_dry_lake(predictor_precision):
    y, x = np.indices((11, 17))
    bed = 1.0e6 + 0.02*x + 0.006*y
    terrain = terrain_from_array(
        elevation=bed, dx=1.0, dy=2.0, row_order="south_to_north",
        vertical_datum="local",
    )
    solver = create_model(
        terrain=terrain, solver_method="hancock", flux_precision="fp32_wet",
        predictor_precision=predictor_precision, execution_mode="tiles", initial_stage=1.0e6 + 0.15, stage_datum="local",
    ).solver
    initial = solver.get_conservative_state()
    solver.run_device_loop(duration=5.0)
    np.testing.assert_allclose(solver.get_conservative_state(), initial, rtol=0.0, atol=1.0e-14)
