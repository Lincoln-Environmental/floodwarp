"""FV1 characteristic stages, velocity reconstruction and timestep limits."""

import numpy as np
import pytest
import warp as wp
from floodwarp import full_swe_kernels as kernels
from floodwarp.full_swe_reference import numpy_step
from floodwarp.full_swe_solver import FullSWESolver


@wp.kernel
def characteristic_samples(
    q: wp.array(dtype=wp.vec3d),
    h: wp.array(dtype=wp.float64),
    g: wp.float64,
    dry: wp.float64,
    sign: wp.float64,
    result: wp.array(dtype=wp.vec3d),
):
    k = wp.tid()
    result[k] = kernels.stage_boundary_state(q[k], h[k], dry, 2, g, sign)


def make_solver(*, device, shape, depth, velocity, stage, side, roughness, cfl, maximum_dt, mode):
    solver = FullSWESolver(
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros(shape),
        active_mask=np.ones(shape, bool),
        manning_n=roughness,
        gravity=9.80665,
        device=device,
        cfl=cfl,
        maximum_dt=maximum_dt,
        stage_boundary_momentum=mode,
    )
    solver.set_water_depth(depth=np.full(shape, depth))
    solver.set_momentum(hu=np.full(shape, depth * velocity[0]), hv=np.full(shape, depth * velocity[1]))
    bx = np.zeros((shape[0], shape[1] + 1), int)
    bx[:, [0, -1]] = 1
    by = np.zeros((shape[0] + 1, shape[1]), int)
    by[[0, -1]] = 1
    if side == 'east':
        bx[:, -1] = 3
    elif side == 'west':
        bx[:, 0] = 3
    elif side == 'north':
        by[-1] = 3
    else:
        by[0] = 3
    sx, sy = np.full(bx.shape, stage), np.full(by.shape, stage)
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=sx)
    solver.set_boundary_stage_qy(stage=sy)
    return solver, (bx, by, sx, sy)


def test_characteristic_invariant_regimes_and_tangent(device):
    sign = 1.0
    g = 9.80665
    c = np.sqrt(g)
    # Outflow, inflow with incoming transverse characteristic, supercritical
    # outflow, supercritical inflow, dry drainage, dry/dry, unsupported dry inflow.
    data = np.array(
        [
            [1.0, sign * 0.5, 0.7],
            [1.0, -sign * 0.5, 0.7],
            [1.0, sign * 4.0, 0.7],
            [1.0, -sign * 4.0, 0.7],
            [1.0, 0.0, 0.7],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    depths = np.array([0.9, 1.1, 20.0, 1.0, 0.0, 0.0, 1.0, 9.0])
    result = wp.zeros(len(data), dtype=wp.vec3d, device=device)
    wp.launch(
        kernel=characteristic_samples,
        dim=len(data),
        inputs=[
            wp.array(data, dtype=wp.vec3d, device=device),
            wp.array(depths, dtype=wp.float64, device=device),
            g,
            1e-4,
            sign,
            result,
        ],
        device=device,
    )
    q = result.numpy()
    for k in (0, 1, 4):
        assert sign * q[k, 1] / q[k, 0] + 2 * np.sqrt(g * q[k, 0]) == pytest.approx(
            sign * data[k, 1] + 2 * c, rel=2e-14
        )
    assert q[0, 2] / q[0, 0] == pytest.approx(0.7)
    assert q[1, 2] == 0.0
    np.testing.assert_array_equal(actual=q[2], desired=data[2])
    assert q[3, 0] < 0 and q[6, 0] < 0 and q[7, 0] < 0
    assert q[4, 0] == pytest.approx(4 / 9)
    assert sign * q[4, 1] / q[4, 0] == pytest.approx(np.sqrt(g * q[4, 0]))
    np.testing.assert_array_equal(actual=q[5], desired=np.zeros(3))


def test_unsupported_inflow_rejected_before_state_or_budget_changes():
    device, graph = ('cpu', False)
    depth, velocity, stage = (0.0, (0.0, 0.0), 1.0)
    solver, _ = make_solver(
        device=device,
        shape=(3, 4),
        depth=depth,
        velocity=velocity,
        stage=stage,
        side='east',
        roughness=0.0,
        cfl=0.4,
        maximum_dt=0.1,
        mode='characteristic',
    )
    initial = solver.get_conservative_state()
    budget = solver.cumulative_accounting()
    arrays = solver.capture_state()['arrays']
    with pytest.raises(ArithmeticError, match='incoming momentum'):
        solver.run_device_loop(duration=0.1, use_cuda_graph=graph)
    np.testing.assert_array_equal(actual=solver.get_conservative_state(), desired=initial)
    assert solver.cumulative_accounting() == budget
    assert solver.steps == 0 and solver.time == 0.0
    for key, value in arrays.items():
        np.testing.assert_array_equal(actual=solver.capture_state()['arrays'][key], desired=value)


def test_dry_drainage_converges_to_exact_critical_rarefaction_volume():
    g = 9.80665
    duration = 0.5
    width = 2
    length = 12.0
    exact = width * duration * 8 * np.sqrt(g) / 27
    errors = []
    for nx in (24, 48, 96):
        solver = FullSWESolver(
            ny=width,
            nx=nx,
            dx=length / nx,
            dy=1.0,
            bed_elevation=np.zeros((width, nx)),
            manning_n=0.0,
            active_mask=np.ones((width, nx), bool),
            stage_boundary_momentum='characteristic',
            cfl=0.05,
            maximum_dt=0.1,
            gravity=g,
        )
        solver.set_water_depth(depth=np.ones((width, nx)))
        bx = np.zeros((width, nx + 1), int)
        bx[:, 0] = 1
        bx[:, -1] = 3
        by = np.zeros((width + 1, nx), int)
        by[[0, -1]] = 1
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_type_qy(boundary_type=by)
        solver.run_device_loop(duration=duration, use_cuda_graph=False)
        budget = solver.cumulative_accounting()
        errors.append(abs(budget['boundary_outflow'] - exact))
        assert solver.get_water_depth().min() >= 0 and abs(budget['residual']) < 1e-12
    assert errors[2] < errors[1] < errors[0]


def solver_inputs(*, shape, device, mode):
    return dict(
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros(shape),
        manning_n=np.full(shape, 0.04),
        active_mask=np.ones(shape, dtype=np.int32),
        device=device,
        gravity=9.80665,
        maximum_dt=1.0,
        stage_boundary_momentum=mode,
        flux_scheme='legacy_hll',
    )


def test_velocity_stage_step_matches_independent_numpy(device):
    rng = np.random.default_rng(seed=654)
    shape = (7, 9)
    bed = rng.uniform(-0.2, 0.2, shape)
    depth = rng.uniform(0.01, 0.6, shape)
    options = solver_inputs(shape=shape, device=device, mode='velocity_extrapolation')
    options['bed_elevation'] = bed
    solver = FullSWESolver(**options)
    solver.set_water_depth(depth=depth)
    solver.set_momentum(hu=rng.uniform(-0.05, 0.05, shape), hv=rng.uniform(-0.05, 0.05, shape))
    bx = np.ones((7, 10), int)
    by = np.ones((8, 9), int)
    bx[:, 1:-1] = 0
    by[1:-1] = 0
    by[[0, -1]] = 3
    sx = np.full(bx.shape, 0.1)
    sy = np.full(by.shape, 0.1)
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=sx)
    solver.set_boundary_stage_qy(stage=sy)
    solver.set_source_rates(rain=3e-5, infil=2e-5)
    original = solver.get_conservative_state()
    dt = solver.step(fixed_dt=0.003)
    expected, budget = numpy_step(
        state=original,
        bed=bed,
        active=np.ones(shape, bool),
        manning=np.full(shape, 0.04),
        dx=1.0,
        dy=1.0,
        gravity=9.80665,
        dry_depth=1e-4,
        dt=dt,
        boundary_type_x=bx,
        boundary_type_y=by,
        boundary_stage_x=sx,
        boundary_stage_y=sy,
        rain_rate=np.full(shape, 3e-5),
        infiltration_rate=np.full(shape, 2e-5),
        stage_boundary_momentum='velocity_extrapolation',
        flux_scheme='legacy_hll',
    )
    np.testing.assert_allclose(
        actual=solver.get_conservative_state(), desired=expected, rtol=3e-13, atol=3e-15
    )
    for key, value in budget.items():
        assert solver.cumulative_accounting()[key] == pytest.approx(value, abs=3e-14)


def test_trace_cfl_includes_dry_rarefaction_after_hydrostatic_cut():
    # Either the neighbour starts dry, or the sill removes the full depth
    # of its wet trace. Mirror the face and rotate it in the second case.
    bed = np.zeros((1, 2))
    depth = np.array([[1.0, 0.0]])
    solver = FullSWESolver(
        ny=bed.shape[0],
        nx=bed.shape[1],
        dx=1.0,
        dy=1.0,
        bed_elevation=bed,
        active_mask=np.ones_like(bed, dtype=bool),
        manning_n=0.035,
        bed_reconstruction="limited_linear",
    )
    solver.set_water_depth(depth=depth)
    assert solver.cfl_depth_bound == "trace_envelope"
    dt = solver.step()
    np.testing.assert_allclose(dt, 0.4 / (3.0 * np.sqrt(9.81)), rtol=2e-14)
    assert solver.get_water_depth().min() >= 0.0
    assert abs(solver.cumulative_accounting()["residual"]) < 1e-12


def test_trace_cfl_bounds_rain_driven_dry_fan_and_replays_endpoint_checkpoint(tmp_path):
    options = dict(
        ny=1,
        nx=2,
        dx=2.0,
        dy=1.0,
        bed_elevation=np.zeros((1, 2)),
        active_mask=np.ones((1, 2), dtype=bool),
        manning_n=0.035,
        bed_reconstruction="limited_linear",
        maximum_dt=0.5,
        cfl_depth_bound="trace_envelope",
    )
    old = FullSWESolver(**options, cfl_trace_revision=1)
    revised = FullSWESolver(**options)
    for solver in (old, revised):
        solver.set_source_rates(rain=np.array([[1.0, 0.0]]))
    assert "cfl_trace_revision" not in old.capture_state()["configuration"]
    checkpoint = tmp_path / "endpoint_trace.npz"
    old.save_checkpoint(path=checkpoint)
    with pytest.raises(ValueError, match="configuration"):
        revised.load_checkpoint(path=checkpoint)
    replay = FullSWESolver(**options, cfl_trace_revision=1)
    replay.load_checkpoint(path=checkpoint)
    wave = np.sqrt(9.81 * 0.5)
    np.testing.assert_allclose(old.step(), 0.4 / (1.5 * wave), rtol=2e-14)
    assert old.time == replay.step()
    np.testing.assert_array_equal(old.get_conservative_state(), replay.get_conservative_state())
    np.testing.assert_allclose(revised.step(), 0.4 / (2.0 * wave), rtol=2e-14)
    assert revised.get_water_depth()[0, 1] > 0.0
