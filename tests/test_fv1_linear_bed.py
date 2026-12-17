"""Steady Manning flow and the response of a moving reach to downstream stage."""

import numpy as np
from floodwarp.inputs import boundary_faces, terrain_from_array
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
        elevation=bed, dx=spacing, dy=spacing, row_order="south_to_north", vertical_datum="local"
    )
    bx, by = boundary_faces(terrain=terrain)
    along_flow = by.T if vertical else bx
    if reverse:
        along_flow = along_flow[:, ::-1]
    along_flow[:, -1] = 2
    model = create_model(
        terrain=terrain,
        solver_method="fv1",
        device=device,
        execution_mode=mode,
        boundary_qx=bx,
        boundary_qy=by,
        manning_n=manning,
        gravity=gravity,
        initial_depth=depth,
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


def test_fv1_linear_bed_manning_sheet():
    spacing, extension, direction, datum, mode = (10, 400, 'west', 1000000.0, 'sparse')
    observed, exact = uniform_sheet(
        spacing=spacing,
        extension=extension,
        direction=direction,
        datum=datum,
        device="cpu",
        mode=mode,
        maximum_dt=0.1,
    )
    np.testing.assert_allclose(observed, exact, rtol=2.0e-9, atol=0.0)


def test_moving_subcritical_reach_responds_to_tailwater(device):
    method, mode = ('hancock', 'tiles')
    from floodwarp.inputs import boundary_faces, terrain_from_array
    from floodwarp.model import advance, create_model

    shape = (4, 32)
    depth, speed, dx, duration = 0.75, 0.2, 1.0, 2.0
    terrain = terrain_from_array(
        elevation=np.zeros(shape), dx=dx, dy=dx, row_order="south_to_north", vertical_datum="local"
    )
    bx, by = boundary_faces(terrain=terrain)
    bx[:, [0, -1]] = 3
    # Both lateral faces are FREE with zero normal flow in the exact uniform state.
    by[[0, -1], :] = 2
    roughness, gravity, step = 0.035, 9.81, 0.05
    drag = gravity * roughness**2 / depth ** (4 / 3)
    section = depth * shape[0] * dx
    # Uniform flat-bed flow obeys du/dt = -drag*u². With equal stages the
    # accepted face transport is a midpoint quadrature of its velocity.
    exact = section * np.log1p(drag * speed * duration) / drag
    midpoint_bound = section * duration * step**2 * (2 * drag**2 * speed**3) / 24
    for increase in (0.0, 0.05):
        stages = np.full(bx.shape, depth)
        stages[:, -1] += increase
        model = create_model(
            terrain=terrain,
            solver_method=method,
            execution_mode=mode,
            device=device,
            manning_n=roughness,
            gravity=gravity,
            limiter="adaptive",
            explicit_maximum_dt=step,
            initial_depth=depth,
            boundary_qx=bx,
            boundary_qy=by,
            stage_qx=stages,
            stage_datum="local",
            stage_boundary_momentum="velocity_extrapolation",
        )
        model.solver.set_momentum(hu=np.full(shape, depth * speed), hv=np.zeros(shape))
        advance(model=model, end_time=duration)
        flux = model.solver.get_cumulative_face_volumes()["qx"].sum(axis=0)
        water = model.solver.get_water_depth()
        if increase == 0:
            np.testing.assert_allclose(flux, exact, atol=midpoint_bound + 2e-13, rtol=0)
            np.testing.assert_allclose(water, depth, atol=2e-14, rtol=0)
        else:
            assert flux[-1] < exact and flux[-2] < exact
            assert water[:, -2].min() > depth
        assert abs(model.solver.cumulative_accounting()["residual"]) < 1e-11
