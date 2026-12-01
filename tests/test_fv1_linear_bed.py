"""Analytical checks for FV1 with limited terrain traces."""

import numpy as np
import pytest
import warp as wp

from floodwarp.inputs import boundary_faces, terrain_from_array, with_active_mask
from floodwarp.model import create_model


def uniform_sheet(*, spacing, extension, direction, datum, device, mode, maximum_dt):
    """Measure accepted transport at the same physical section on a Manning plane.

    :param spacing: Square cell side length in metres.
    :param extension: Distance from the section to the FREE face in metres.
    :param direction: Cardinal direction of the falling bed.
    :param datum: Additive elevation datum in metres.
    :param device: Warp device for the hydraulic calculation.
    :param mode: FV1 execution schedule.
    :param maximum_dt: Maximum accepted timestep in seconds.
    """
    grade, depth, manning, gravity = 0.07329, 0.03, 0.035, 9.81
    section, width, end_time = 400, 20, 60.0
    speed = depth ** (2.0 / 3.0) * np.sqrt(grade) / manning
    wave_speed = np.sqrt(gravity * depth)
    assert speed > wave_speed
    assert (speed + wave_speed) * end_time < section

    centres = spacing * (np.arange((section + extension) // spacing) + 0.5)
    vertical = direction in ("north", "south")
    reverse = direction in ("west", "south")
    if reverse:
        centres = centres[::-1]
    bed = np.broadcast_to(datum - grade * centres, (width // spacing, len(centres)))
    if vertical:
        bed = bed.T
    terrain = terrain_from_array(
        elevation=bed, dx=spacing, dy=spacing, row_order="south_to_north",
        vertical_datum="local",
    )
    bx, by = boundary_faces(terrain=terrain)
    along_flow = by.T if vertical else bx
    if reverse:
        along_flow = along_flow[:, ::-1]
    along_flow[:, -1] = 2
    model = create_model(
        terrain=terrain, solver_method="fv1", bed_reconstruction="limited_linear",
        device=device, execution_mode=mode, boundary_qx=bx, boundary_qy=by,
        manning_n=manning, gravity=gravity, initial_depth=depth,
        explicit_maximum_dt=maximum_dt,
    )
    solver = model.solver
    momentum = np.full(bed.shape, (-1.0 if reverse else 1.0) * depth * speed)
    zero = np.zeros_like(bed)
    solver.set_momentum(hu=zero if vertical else momentum, hv=momentum if vertical else zero)
    solver.run_device_loop(duration=30.0)
    axis = "qy" if vertical else "qx"
    early = solver.get_cumulative_face_volumes()[axis]
    solver.run_device_loop(duration=end_time - solver.time)
    integrated = solver.get_cumulative_face_volumes()[axis] - early
    face_volumes = integrated.T if vertical else integrated
    if reverse:
        face_volumes = -face_volumes[:, ::-1]
    state = solver.get_conservative_state()
    assert np.isfinite(state).all()
    assert state[..., 0].min() >= 0.0
    balance = solver.cumulative_accounting()
    assert abs(balance["residual"]) <= 1.0e-8 * solver.initial_volume
    return face_volumes[:, section // spacing].sum() / 30.0, width * depth * speed


@pytest.mark.parametrize(
    ("spacing", "extension", "direction", "datum", "mode"),
    [
        (1, 400, "east", 0.0, "dense"),
        (5, 0, "east", 0.0, "sparse"),
        (10, 400, "west", 1.0e6, "sparse"),
        (10, 0, "south", 1.0e6, "dense"),
    ],
)
def test_fv1_linear_bed_manning_sheet(spacing, extension, direction, datum, mode):
    observed, exact = uniform_sheet(
        spacing=spacing, extension=extension, direction=direction, datum=datum,
        device="cpu", mode=mode, maximum_dt=0.1,
    )
    np.testing.assert_allclose(observed, exact, rtol=2.0e-9, atol=0.0)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_fv1_linear_bed_manning_sheet_cuda():
    observed, exact = uniform_sheet(
        spacing=10, extension=0, direction="north", datum=1.0e6,
        device="cuda:0", mode="sparse", maximum_dt=0.05,
    )
    np.testing.assert_allclose(observed, exact, rtol=2.0e-9, atol=0.0)


def test_fv1_linear_bed_preserves_partly_dry_lake_and_restart():
    x, y = np.meshgrid(np.arange(23), np.arange(17))
    bed = 1.0e6 + 0.015 * x + 0.007 * y + 0.1 * (x > 8)
    active = (x > 0) & ~((x == 5) & (y > 4))
    terrain = terrain_from_array(
        elevation=bed, dx=2.0, dy=3.0,
        row_order="south_to_north", vertical_datum="local",
    )
    terrain = with_active_mask(terrain=terrain, active=active)
    options = dict(terrain=terrain, solver_method="fv1", initial_stage=1.0e6 + 0.27,
                   stage_datum="local", explicit_maximum_dt=0.2)
    dense = create_model(**options, execution_mode="dense", bed_reconstruction="limited_linear").solver
    initial = dense.capture_state()
    dense.run_device_loop(duration=4.0)
    sparse = create_model(**options, execution_mode="sparse", bed_reconstruction="limited_linear").solver
    sparse.restore_state(state=dense.capture_state())
    dense.run_device_loop(duration=4.0)
    sparse.run_device_loop(duration=4.0)
    np.testing.assert_array_equal(dense.get_conservative_state(), sparse.get_conservative_state())
    np.testing.assert_allclose(dense.get_conservative_state().reshape(-1, 3), initial["arrays"]["q"],
                               rtol=0.0, atol=1.0e-14)
    historical = create_model(**options).solver
    with pytest.raises(ValueError, match="configuration"):
        historical.restore_state(state=initial)
