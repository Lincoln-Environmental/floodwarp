# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise public CPU selection with an installed GPU Execution CPU wheel."""
import os

import numpy as np
import pytest

from floodwarp import create_overland_solver
from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import advance, create_model, diagnostics, load_checkpoint, save_checkpoint


def test_rust_requires_hancock():
    for method in ("li", "fv1", "fv2"):
        with pytest.raises(NotImplementedError, match="Hancock"):
            create_overland_solver(solver_method=method, device="rust:cpu")


installed = pytest.mark.skipif(os.getenv("FLOODWARP_RUST_CPU") != "1", reason="requires CPU wheel")


def storm(device, **options):
    y, x = np.indices((25, 143))
    bed = .003*(x+y)
    active = (x != 32) | (y < 15)
    terrain = terrain_from_array(elevation=bed, active=active, dx=1.1, dy=1.5,
                                 row_order="south_to_north", vertical_datum="local")
    west, _ = boundary_faces(terrain=terrain)
    west[:, 0] = 3
    west[:, -1] = 2
    return create_model(terrain=terrain, device=device, initial_depth=np.where(x<12, .2, 0.),
                        manning_n=.025+.0001*x, rainfall_series=([0., .15, .8], [0., .001, 0.]),
                        infiltration=.0001, stage_datum="local", boundary_qx=west,
                        stage_series_qx=([0., .2, .9], [.2, .32, .25]), explicit_maximum_dt=.25,
                        **options)


@installed
@pytest.mark.parametrize("predictor", ["legacy", "geometric", "damped"])
def test_cpu_accepted_state_and_restart(tmp_path, predictor):
    diagnostics_on = predictor == "damped"
    reference = storm("cpu", timestep_predictor=predictor)
    direct = storm("rust:cpu", threads=4, execution_mode="compact", timestep_predictor=predictor,
                   track_hazard=diagnostics_on)
    with direct.solver as solver:
        assert solver.prepare()["threads"] == 4
        initial = solver.capture_device_state()
        for end in (.3, .7):
            expected = advance(model=reference, end_time=end)
            actual = advance(model=direct, end_time=end)
            assert actual["backend"] == "rust_cpu"
            assert actual["steps"] == expected["steps"]
            assert actual["rejected_cfl_trials"] == expected["rejected_cfl_trials"]
            assert abs(diagnostics(model=direct)["residual_m3"]) < 1.e-9
            np.testing.assert_allclose(solver.get_conservative_state(),
                                       reference.solver.get_conservative_state(), atol=2.e-8)
            np.testing.assert_allclose(solver.get_max_water_depth(),
                                       reference.solver.get_max_water_depth(), atol=2.e-8)
            for axis, field in solver.get_cumulative_face_volumes().items():
                np.testing.assert_allclose(field, reference.solver.get_cumulative_face_volumes()[axis],
                                           atol=2.e-8)
            if end == .3:
                save_checkpoint(model=direct, path=tmp_path/"middle.npz")
        endpoint = solver.get_conservative_state()
        if diagnostics_on:
            peaks = solver.get_hazard()
        solver.restore_device_state(state=initial)
        assert solver.steps == 0 and solver.time == 0.
    resumed = storm("rust:cpu", threads=1, execution_mode="dense", timestep_predictor=predictor,
                    track_hazard=diagnostics_on)
    with resumed.solver:
        load_checkpoint(model=resumed, path=tmp_path/"middle.npz")
        advance(model=resumed, end_time=.7)
        np.testing.assert_array_equal(resumed.solver.get_conservative_state(), endpoint)
        if diagnostics_on:
            for key, values in resumed.solver.get_hazard().items():
                assert np.max(values) > 0.
                np.testing.assert_array_equal(values, peaks[key])


@installed
def test_pressure_local_subcycles_and_transpose():
    y, x = np.indices((39, 97))
    block = (abs(x-48)<=2) & (abs(y-19)<=2)
    options = dict(nx=97, ny=39, dx=2., dy=2., bed_elevation=np.zeros_like(x),
                   active_mask=np.ones_like(block), manning_n=0., implicit_gravity=True)
    reference = create_overland_solver(device="cpu", **options)
    with create_overland_solver(device="rust:cpu", threads=4, pressure_layout="packed",
                                **options) as solver:
        for model in (reference, solver):
            model.set_water_depth(depth=1.+.08*block)
            model.set_momentum(hu=.2*block, hv=.1*block)
            model.set_source_rates(rain=2.e-5, infil=1.e-5)
        before = solver.capture_device_state()
        native = reference.run_device_loop(duration=1.2)
        report = solver.run_device_loop(duration=1.2)
        assert report["local_steps"] == native["local_steps"] == 2
        assert report["pressure_steps"] == native["pressure_steps"]
        assert report["local_peak_cells"] == native["local_peak_cells"]
        assert report["pressure_residual_fraction"] <= 1.005
        np.testing.assert_allclose(solver.get_conservative_state(), reference.get_conservative_state(),
                                   atol=1.e-9)
        rng = np.random.default_rng(24)
        seed = rng.normal(size=x.shape)
        directions = {key: rng.normal(size=x.shape) for key in ("rhs", "east", "north")}
        tangent = solver.pressure_jvp(**directions)
        reverse = solver.pressure_vjp(seed)
        np.testing.assert_allclose(np.vdot(tangent["delta"], seed),
                                   sum(np.vdot(value, reverse[key]) for key, value in directions.items()),
                                   rtol=1.e-8, atol=1.e-7)
        solver.restore_device_state(state=before)
        with pytest.raises(RuntimeError, match="projected"):
            solver.pressure_system()


@pytest.mark.parametrize("device,options_for_worker,exception", [
    pytest.param("rust:cpu", dict(threads=4), RuntimeError, marks=installed),
    pytest.param("vulkan:0", {}, ArithmeticError, marks=pytest.mark.skipif(
        os.getenv("FLOODWARP_VULKAN") != "1", reason="requires direct Vulkan wheel")),
])
def test_split_interface_receipt_and_retry(device, options_for_worker, exception):
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 2, 2) for y in range(0, 12, 2) for x in range(0, 8, 2)]
    leaves.extend((x, y, 1, 1) for y in range(12) for x in range(8, 28))
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    options = dict(bed_elevation=.015*(28.-x), manning_n=.023+.001*y)
    reference = create_local_solver(grid, device="cpu", maximum_dt=.25, **options)
    with create_overland_solver(grid=grid, device=device, **options_for_worker,
                                explicit_maximum_dt=.25, **options) as solver:
        for s in (solver, reference):
            s.set_boundary_inflow(side="west", discharge_m3_s=.32)
            s.set_boundary_normal_depth(side="east", friction_slope=.015)
            s.set_source_rates(rain=2.e-5, infil=1.e-5)
            s.set_water_depth(np.where(y<5., .15, 0.))
        before = solver.get_conservative_state().copy()
        with pytest.raises(exception, match="step limit"):
            solver.run_device_loop(duration=1., max_steps=1)
        np.testing.assert_array_equal(solver.get_conservative_state(), before)
        assert solver.time == solver.steps == 0
        expected = reference.step_with_receipt(remaining_time=.4)
        actual = solver.step_with_receipt(remaining_time=.4)
        assert actual.duration_s == pytest.approx(expected.duration_s, abs=1.e-13)
        for key in ("water_start", "water_end", "face_volumes", "injection", "extraction",
                    "interface_m3", "rainfall_m3"):
            np.testing.assert_allclose(getattr(actual, key).numpy(), getattr(expected, key).numpy(),
                                       atol=1.e-12, rtol=1.e-12)
        for s in (solver, reference):
            s.set_source_rates(infil=1.e-5)
            s.run_device_loop(duration=1., sparse=True)
        np.testing.assert_allclose(solver.get_conservative_state(), reference.get_conservative_state(),
                                   atol=1.e-11)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-10
        assert solver.get_interval_face_volumes().shape == (solver.faces.axis.size,)


def wet_storm(device):
    y, x = np.indices((8, 29))
    terrain = terrain_from_array(elevation=.002*(x+y), dx=1.1, dy=1.5,
                                 row_order="south_to_north", vertical_datum="local")
    west = np.zeros((8, 30), dtype=int)
    west[:, 0] = 3
    west[:, -1] = 1
    solver = create_model(terrain=terrain, device=device, timestep_predictor="damped",
                          rainfall_series=([0., .3, .9], [0., .001, 0.]),
                          rainfall_end_behavior="finite_support", stage_datum="local", boundary_qx=west,
                          stage_series_qx=([0., .5, 2.], [.2, .4, .2]), explicit_maximum_dt=.25,
                          manning_precision="fp64").solver
    solver.set_exponential_infiltration(f0=1.e-4, fd=.002, conductivity=2.e-5)
    solver.set_rainfall_spatial_multiplier(multiplier=.5+.01*x)
    rng = np.random.default_rng(3214)
    solver.set_water_depth(depth=rng.uniform(.14, .18, x.shape))
    solver.set_momentum(hu=rng.normal(size=x.shape)*.01, hv=rng.normal(size=x.shape)*.01)
    return solver


@installed
def test_resident_tangent_and_reverse():
    from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

    ids = [0, 1, 31, 61]
    rows = [Observation(.2, np.arange(7)), Observation(.45, ids, "flux_x"),
            Observation(.45, ids, "volume_x"), Observation(.6, ids, "soil"),
            Observation(.6, ids, "q", 1)]
    reference = HydraulicLinearization(wet_storm("cpu"), rows, checkpoint_budget=2, device_loop=True)
    rng = np.random.default_rng(416)
    scales = dict(manning=.01, multiplier=.2, f0=2.e-5, fd=.001, conductivity=1.e-5)
    direction = {key: scale*rng.normal(size=8*29) for key, scale in scales.items()}
    direction.update(q=rng.normal(size=(8*29, 3))*.005,
                     levels_x=np.array([.04, -.02, .01]), rain_rates=np.array([0., .0003, 0.]))
    expected = reference.jvp(direction)
    seed = rng.normal(size=expected.size)
    transpose = reference.vjp(seed, fields=direction)
    with wet_storm("rust:cpu") as solver, solver.record_trajectory(rows, linearize=True,
                                                                   checkpoint_budget=3) as op:
        state = solver.get_conservative_state()
        np.testing.assert_allclose(op.schedule, reference.schedule, atol=1.e-8)
        np.testing.assert_allclose(op.predictions, reference.predictions, atol=1.e-8)
        tangent = op.jvp(direction)
        reverse = op.vjp(seed, fields=direction)
        np.testing.assert_allclose(tangent, expected, rtol=1.e-7, atol=1.e-9)
        for key in direction:
            np.testing.assert_allclose(reverse[key], transpose[key], rtol=1.e-6, atol=1.e-8, err_msg=key)
        dot = sum(np.sum(reverse[key]*d) for key, d in direction.items())
        np.testing.assert_allclose(tangent @ seed, dot, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_array_equal(state, solver.get_conservative_state())


@pytest.mark.parametrize("device,worker_options", [
    pytest.param("rust:cpu", dict(threads=4), marks=installed),
    pytest.param("rust:cpu", dict(threads=1, warm_pressure=True), marks=installed),
    pytest.param("vulkan:0", {}, marks=pytest.mark.skipif(
        os.getenv("FLOODWARP_VULKAN") != "1", reason="requires direct Vulkan wheel")),
])
@pytest.mark.parametrize("height,initial", [(20, "implicit"), (48, "compact")])
def test_local_pressure_and_subcycling(height, initial, device, worker_options):
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 2, 2) for y in range(0, height, 2) for x in range(0, 24, 2)]
    leaves += [(x, y, 1, 1) for y in range(height) for x in range(24, 72)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    bed = np.where(y > 3., 1., 0.)
    options = dict(implicit_gravity=True, subcycle_mask=x > 24., auto_switch=True,
                   bed_elevation=bed, manning_n=.028, maximum_dt=1.)
    model = create_local_solver(grid, device="cpu", **options)
    with create_local_solver(grid, device=device, **worker_options, **options) as worker:
        for solver in (worker, model):
            solver.set_water_depth(np.where(y < 1., .15+.001*np.cos(x/3.), 0.))
        for rain in (0., 2.e-5):
            for solver in (worker, model):
                solver.set_source_rates(rain=rain)
            prev = worker.get_conservative_state().copy()
            reference = model.run_device_loop(duration=3.)
            result = worker.run_device_loop(duration=3.)
            if device == "rust:cpu":
                assert result["warm_pressure"] == worker_options.get("warm_pressure", False)
            expected = "implicit" if rain else initial
            assert result["schedules"][0]["mode"] == reference["schedules"][0]["mode"] == expected
            assert result["schedules"][0]["list_cells"] == reference["schedules"][0]["list_cells"]
            assert result["steps"] == reference["steps"]
            assert result["substeps"] == reference["substeps"]
            if rain:
                assert result["substeps"] and result["pressure_solves"]
                assert result["pressure_max_residual_ratio"]**2 <= 1.01
            q = worker.get_conservative_state()
            np.testing.assert_allclose(q, model.get_conservative_state(), atol=1.e-10, rtol=1.e-7)
            volumes = worker.get_interval_face_volumes()
            change = grid.areas*(q[:, 0]-prev[:, 0]-rain*3.)
            for sign, cells in ((1., worker.faces.conn.left), (-1., worker.faces.conn.right)):
                ids = cells.numpy()
                np.add.at(change, ids[ids>=0], sign*volumes[ids>=0])
            np.testing.assert_allclose(change, 0., atol=1.e-12)
            assert abs(worker.cumulative_accounting()["residual"]) < 1.e-9


native_devices = pytest.mark.parametrize("device", [
    pytest.param("rust:cpu", marks=installed),
    pytest.param("vulkan:0", marks=pytest.mark.skipif(
        os.getenv("FLOODWARP_VULKAN") != "1", reason="requires direct Vulkan wheel")),
])


@native_devices
def test_unmet_contact_demand_at_receiving_cell(device):
    x = np.indices((4, 12))[1]
    options = dict(nx=12, ny=4, dx=1., dy=1., bed_elevation=np.zeros_like(x),
                   active_mask=np.ones_like(x, bool), manning_n=.02, explicit_maximum_dt=.02)
    warp = create_overland_solver(device="cpu", routed_contact_infiltration=True, **options)
    with create_overland_solver(device=device, routed_contact_infiltration=True, **options) as solver:
        for model in (warp, solver):
            model.set_water_depth(depth=np.where(x<5, .3, 0.))
            model.set_source_rates(infil=np.where(x==5, .001, 0.))
            model.run_device_loop(duration=.02)
        np.testing.assert_allclose(solver.cumulative_infiltration_m()[:, 5], 2.e-5, atol=1.e-15)
        np.testing.assert_allclose(solver.get_conservative_state(), warp.get_conservative_state(), atol=1.e-12)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-12


@installed
def test_uniform_manning_channel():
    from floodwarp import LocalGrid, create_local_solver

    grid = LocalGrid([(x, y, 1, 1) for y in range(8) for x in range(80)],
                     np.zeros(2), np.full(2, 5.), 1, "quadtree")
    x = grid.centres[:, 0]
    slope, roughness, depth = .0015, .03, 1.3
    unit = depth**(5./3.)*np.sqrt(slope)/roughness
    options = dict(bed_elevation=slope*(400.-x), manning_n=roughness, maximum_dt=.2)
    reference = create_local_solver(grid, device="cpu", **options)
    with create_local_solver(grid, device="rust:cpu", **options) as solver:
        for model in (solver, reference):
            model.set_water_depth(depth)
            model.set_momentum(hu=unit, hv=0.)
            model.set_boundary_inflow(side="west", discharge_m3_s=unit*40.)
            model.set_boundary_normal_depth(side="east", friction_slope=slope)
            assert model.run_device_loop(duration=10.)["steps"] == 50
        q = solver.get_conservative_state()
        # The analytical wide-channel check excludes the boundary closures.
        interior = q[(x>90.) & (x<310.)]
        uniform = np.broadcast_to([depth, unit, 0.], interior.shape)
        np.testing.assert_allclose(interior, uniform, atol=2.e-6, rtol=0.)
        np.testing.assert_allclose(q, reference.get_conservative_state(), atol=1.e-11, rtol=1.e-11)
        budget = solver.cumulative_accounting()
        assert budget["boundary_inflow"] == pytest.approx(400.*unit, abs=1.e-9, rel=0.)
        assert abs(budget["residual"]) < 1.e-9


@installed
def test_measured_cpu_switch_conserves_each_cell():
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 2, 2) for y in range(0, 12, 2) for x in range(0, 8, 2)]
    leaves += [(x, y, 1, 1) for y in range(12) for x in range(8, 28)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    initial = .6+.001*np.cos(x/4.)+.005*np.sin(y/4.)
    with create_local_solver(grid, device="rust:cpu", implicit_gravity=True,
                             subcycle_mask=x>8., auto_switch=True, cpu_policy="measured",
                             subcycle_predictor="face", maximum_dt=.5) as solver:
        solver.set_water_depth(initial)
        solver.set_source_rates(rain=.0001)
        result = solver.run_device_loop(duration=5.)
        assert result["cpu_policy"] == "measured" and result["subcycle_predictor"] == "face"
        assert [r["mode"] for r in result["schedules"][:4]] == [
            "packed", "subcycled", "single-packed", "dense"]
        assert result["pressure_max_residual_ratio"]**2 <= 1.01
        residual = grid.areas*(solver.get_conservative_state()[:, 0]-initial-.0005)
        volumes = solver.get_interval_face_volumes()
        for sign, cells in ((1., solver.faces.conn.left), (-1., solver.faces.conn.right)):
            ids = cells.numpy()
            np.add.at(residual, ids[ids>=0], sign*volumes[ids>=0])
        np.testing.assert_allclose(residual, 0., atol=1.e-12)
        with pytest.raises(RuntimeError, match="before preparing"):
            solver.configure_cpu_schedule()


@installed
@pytest.mark.parametrize("local,shape,targets", [(False, (7, 11), (.39, 8.19)),
                                                (True, (39, 97), (.48, .96))])
@pytest.mark.parametrize("include_bed", [False, True])
def test_pressure_clock_jvp_and_pullback(local, shape, targets, include_bed):
    """Use the reflected-wave and compact pulse of the direct worker qualification."""
    from floodwarp.hydraulic_adjoint import Observation

    rng = np.random.default_rng(334)
    ny, nx = shape
    n = ny*nx
    y, x = np.indices(shape)
    pulse = (abs(x-nx//2)<=2) & (abs(y-ny//2)<=2) & local
    model = create_overland_solver(device="rust:cpu", threads=4, nx=nx, ny=ny, dx=1., dy=1.,
                                   manning_n=.023, manning_precision="fp64", implicit_gravity=True,
                                   local_switching=local, pressure_layout="packed",
                                   bed_elevation=.00005*np.cos(x+y), active_mask=np.ones(shape, bool))
    model.set_water_depth(depth=1.+.08*pulse+.00004*rng.normal(size=shape))
    model.set_momentum(hu=.021+.2*pulse+.002*rng.normal(size=shape),
                       hv=.013+.1*pulse+.001*rng.normal(size=shape))
    model.set_source_rates(rain=.0001, infil=.00001)
    initial = model.get_conservative_state().reshape(-1,3).copy()
    ids = np.unique(np.r_[0,1,nx-1,rng.integers(n, size=16)])
    if local:
        ids = np.unique(np.r_[ids,n//2+np.arange(-10,11)])
    a, b = targets
    rows = [Observation(a,ids,"q",1), Observation(a,ids,"flux_x"), Observation(b,ids,"volume_y"),
            Observation(b,ids), Observation(b,ids,"q",2)]
    base = dict(q=initial, manning=np.full(n,.023), rain=np.full(n,.0001), infil=np.full(n,.00001))
    direction = dict(q=.001*rng.normal(size=initial.shape), manning=.01*rng.normal(size=n),
                     rain=.0002*rng.normal(size=n), infil=.00001*rng.normal(size=n))
    if include_bed:
        base["bed"] = (.00005*np.cos(x+y)).ravel()
        direction["bed"] = .0002*rng.normal(size=n)
    with model, model.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
        assert 0 < op.diagnostics["pressure_steps"] < len(op.schedule)
        assert bool(op.diagnostics["local_steps"]) == local
        assert op.diagnostics["checkpoints"] == 1
        endpoint = model.get_conservative_state().copy()
        tangent = op.jvp(direction)
        seeds = rng.normal(size=tangent.size)
        gradient = op.vjp(seeds, fields=direction)
        dot = sum(np.sum(gradient[key]*d) for key,d in direction.items())
        np.testing.assert_allclose(tangent @ seeds, dot, rtol=1.e-7, atol=1.e-10)
        # On the global trajectory with bed motion, -1e-5 switches
        # the MC y-slope of u at (5, 3) on step 95. Test two increments
        # inside that branch and retain the original fixed-bed probe.
        # The upstream combined probes at 3e-6 and 1e-6 gave errors
        # of 1.76e-9 and 4.05e-9 respectively.
        sizes = (3.e-7,) if local else ((3.e-6, 1.e-6) if include_bed else (1.e-5,))
        for eps in sizes:
            values = []
            for amount in (eps,-eps):
                parameters = {key: (base[key]+amount*d).reshape((n,3) if key=="q" else shape)
                              for key,d in direction.items()}
                values.append(op.replay(controls=parameters))
            difference = (values[0]-values[1])/(2.*eps)
            np.testing.assert_allclose(tangent, difference, rtol=1.e-5, atol=5.e-8)
        np.testing.assert_array_equal(endpoint,model.get_conservative_state())
        np.testing.assert_allclose(op.replay(controls={}), op.predictions, rtol=1.e-11, atol=1.e-12)


@native_devices
@pytest.mark.parametrize("momentum,scheme", [
    ("discharge_extrapolation", "low_froude_hll"),
    ("characteristic", "contact_hll"),
])
def test_native_face_options(device, momentum, scheme):
    y, x = np.indices((9, 43))
    levels = np.full((9, 44), .77)
    edges = np.zeros_like(levels, dtype=np.int32)
    edges[:, 0] = 2
    edges[:, -1] = 3
    geometry = dict(ny=9, nx=43, dx=2., dy=2., bed_elevation=.001*(x+y),
                    active_mask=x >= 0, manning_precision="fp64", explicit_maximum_dt=.05)
    options = dict(stage_boundary_momentum=momentum, free_boundary_reconstruction="constant",
                   flux_scheme=scheme)
    reference = create_overland_solver(device="cpu", **geometry, **options)
    mode = "compact" if device == "rust:cpu" else "tiles"
    with create_overland_solver(device=device, execution_mode=mode, **geometry, **options) as solver:
        for model in (reference, solver):
            model.set_water_depth(depth=.75+.002*x)
            model.set_momentum(hu=.04+.0008*x, hv=.003*y)
            model.set_boundary_type_qx(boundary_type=edges)
            model.set_boundary_stage_qx(stage=levels)
            model.run_device_loop(duration=.4, use_cuda_graph=False)
        for key, value in options.items():
            assert solver.prepare()[key] == value
        np.testing.assert_allclose(solver.get_conservative_state(),
                                   reference.get_conservative_state(), atol=1.e-11, rtol=1.e-10)
        for axis, volumes in solver.get_cumulative_face_volumes().items():
            np.testing.assert_allclose(volumes, reference.get_cumulative_face_volumes()[axis],
                                       atol=1.e-11, rtol=1.e-10)


@native_devices
def test_characteristic_requires_incoming_momentum(device):
    shape = (3, 5)
    edges = np.zeros((3, 6), dtype=np.int32)
    edges[:, 0] = 3
    with create_overland_solver(device=device, nx=5, ny=3, dx=1., dy=1.,
                                bed_elevation=np.zeros(shape), active_mask=np.ones(shape, bool),
                                stage_boundary_momentum="characteristic") as solver:
        solver.set_boundary_type_qx(boundary_type=edges)
        solver.set_boundary_stage_qx(stage=np.full(edges.shape, .15))
        initial = solver.capture_device_state()
        with pytest.raises(RuntimeError):
            solver.run_device_loop(duration=.05, use_cuda_graph=False)
        solver.restore_device_state(state=initial)
        assert solver.time == 0.
        np.testing.assert_array_equal(solver.get_water_depth(), np.zeros(shape))


@native_devices
@pytest.mark.parametrize("law,scheme", [
    ("discharge_extrapolation", "low_froude_hll"),
    ("characteristic", "contact_hll"),
])
def test_native_face_options_derivatives(device, law, scheme):
    """Probe both normals, including a sonic outlet, using the accepted clock."""
    from floodwarp.hydraulic_adjoint import Observation

    ny, nx = 7, 19
    rng = np.random.default_rng(692)
    y, x = np.indices((ny, nx))
    bed = .001*(x+y)+.0002*rng.normal(size=x.shape)
    depth = .75+.002*x+.001*rng.normal(size=x.shape)
    kind = np.zeros((ny, nx+1), dtype=np.int32)
    kind[:, 0] = kind[:, -1] = 3
    levels = np.full(kind.shape, .785)
    if law == "characteristic":
        levels[:2, -1] = .12
    left = np.arange(ny)*nx
    nodes = np.r_[left, left+nx-1, left+3]
    faces = np.arange(ny)*(nx+1)
    rows = [Observation(.05, nodes), Observation(.10, nodes, "q", 1),
            Observation(.10, nodes, "q", 2), Observation(.10, np.r_[faces, faces+nx], "volume_x")]
    with create_overland_solver(device=device, nx=nx, ny=ny, dx=2., dy=2., active_mask=x >= 0,
                                explicit_maximum_dt=.025, execution_mode="dense", bed_elevation=bed,
                                manning_precision="fp64", stage_boundary_momentum=law,
                                flux_scheme=scheme) as model:
        model.set_water_depth(depth=depth)
        model.set_momentum(hu=.04+.0008*x+.001*rng.normal(size=x.shape),
                           hv=.003*y+.001*rng.normal(size=x.shape))
        model.set_boundary_type_qx(boundary_type=kind)
        model.set_boundary_stage_qx(stage=levels)
        q = model.get_conservative_state().reshape(-1, 3).copy()
        with model.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
            direction = dict(q=.001*rng.normal(size=q.shape), stages_x=.01*rng.normal(size=levels.shape),
                             bed=.0002*rng.normal(size=x.shape))
            seed = rng.normal(size=op.predictions.size)
            tangent = op.jvp(direction)
            gradient = op.vjp(seed, fields=direction)
            dot = sum(gradient[key].ravel() @ d.ravel() for key, d in direction.items())
            np.testing.assert_allclose(tangent @ seed, dot, rtol=1.e-8, atol=1.e-11)
            base = dict(q=q, stages_x=levels, bed=bed)
            values = []
            eps = 1.e-5
            for amount in (eps, -eps):
                controls = {key: base[key]+amount*d for key, d in direction.items()}
                values.append(op.replay(controls=controls))
            np.testing.assert_allclose(tangent, (values[0]-values[1])/(2*eps), rtol=1.e-5, atol=1.e-8)


@native_devices
def test_unmet_contact_derivative_and_dry_rain_knots(device):
    from floodwarp.hydraulic_adjoint import Observation

    x = np.indices((4, 12))[1]
    nodes = np.arange(5, x.size, 12)
    rows = [Observation(.02, nodes, "soil"), Observation(.02, nodes)]
    with create_overland_solver(nx=12, ny=4, dx=1., dy=1., bed_elevation=np.zeros_like(x),
                                active_mask=x >= 0, device=device, explicit_maximum_dt=.05,
                                routed_contact_infiltration=True, execution_mode="dense") as model:
        model.set_water_depth(depth=np.where(x < 5, .3, 0.))
        infil = np.where(x == 5, .001, 0.)
        rain = np.where(x == 5, .0002, 0.)
        model.set_source_rates(infil=infil, rain=rain)
        times = np.array([0., .02, .04])
        model.set_rainfall_hyetograph(times_s=times, rates_m_s=np.zeros_like(times))
        with model.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
            direction = dict(rain=rain, infil=infil)
            tangent = op.jvp(direction)
            np.testing.assert_allclose(tangent[:4], .02*.001, atol=1.e-15)
            weights = np.arange(8.)+.25
            grad = op.vjp(weights, fields=direction)
            total = sum(d.ravel() @ grad[key].ravel() for key, d in direction.items())
            np.testing.assert_allclose(tangent @ weights, total, atol=1.e-13)
            values = []
            for scale in (1.001, .999):
                values.append(op.replay(controls=dict(rain=scale*rain, infil=scale*infil)))
            np.testing.assert_allclose(tangent, (values[0]-values[1])/.002, atol=1.e-11)
        checkpoint = model.capture_device_state()
        model.set_rainfall_hyetograph(times_s=times, rates_m_s=np.full(3, 1.e-4))
        model.restore_device_state(state=checkpoint)
        np.testing.assert_array_equal(model.capture_state()["rain_rates"], np.zeros(3))


@installed
@pytest.mark.parametrize("gravity", [False, True])
def test_rust_refined_gauge_history(gravity):
    """A late step limit restores the state, ledger, clock and worker."""
    from floodwarp import RectilinearGrid, as_local_grid, create_local_solver

    grid = as_local_grid(RectilinearGrid.uniform(nx=32, ny=8, dx=1.))
    depth = 1.+.01*np.sin(.2*grid.centres[:, 0])
    if not gravity:
        depth[grid.centres[:, 1] > 1.] = 0.
    options = dict(device="rust:cpu", implicit_gravity=gravity, auto_switch=gravity,
                   maximum_dt=.2, threads=4)
    cells = [16, 127, 16]
    faces = [8, 9]
    gauges = [("depth", cells), ("hv", cells), ("infiltration", cells), ("volume", faces)]
    times = [.12, .35, .6]
    expected = []
    cumulative = np.zeros(1)
    with create_local_solver(grid, **options) as reference:
        reference.set_water_depth(depth)
        reference.set_source_rates(rain=.0001 if gravity else 0., infil=.00001)
        for t in times:
            reference.run_device_loop(duration=t-reference.time, sparse=not gravity)
            q = reference.get_conservative_state().copy()
            totals = reference.cells.totals.numpy().copy()
            cumulative = cumulative + reference.get_interval_face_volumes()
            expected.append(np.r_[q[cells, 0], q[cells, 2], totals[cells, 1], cumulative[faces]])
        steps = reference.steps

    with create_local_solver(grid, **options) as solver:
        solver.set_water_depth(depth)
        solver.set_source_rates(rain=.0001 if gravity else 0., infil=.00001)
        stats = solver.run_gauges(times=times, gauges=gauges, sparse=not gravity)
        assert stats["backend"] == "rust_cpu"
        if gravity:
            assert stats["pressure_solves"] > 0
            assert len(stats["schedules"]) >= len(times)
            np.testing.assert_allclose([event["elapsed_s"] for event in stats["schedules"]], [0., *times[:-1]])
        assert sum(stats["window_steps"]) == solver.steps == steps
        np.testing.assert_allclose(stats["gauges"], expected, atol=1.e-13, rtol=0.)
        np.testing.assert_array_equal(solver.get_conservative_state(), q)
        ledger = solver.get_interval_face_volumes().copy()
        np.testing.assert_allclose(ledger, cumulative, atol=1.e-13, rtol=0.)
        assert np.max(np.abs(ledger)) > 0.
        worker = solver._plan
        with pytest.raises(RuntimeError, match="local step limit"):
            solver.run_gauges(times=[.601, .8], gauges=gauges, max_steps=1, sparse=not gravity)
        assert solver.time == .6 and solver.steps == steps and solver._plan is worker
        np.testing.assert_array_equal(solver.get_conservative_state(), q)
        np.testing.assert_array_equal(solver.cells.totals.numpy(), totals)
        np.testing.assert_array_equal(solver.get_interval_face_volumes(), ledger)
        solver.run_gauges(times=[.65], gauges=gauges, sparse=not gravity)
        assert solver.time == .65


def transfer_case():
    y, x = np.indices((4, 520))
    active = (y == 1) & (x % 40 == 0)
    depth = np.zeros_like(x, float)
    depth[1, ::40] = [1., .2, 0., .4, .9, .5, .7, .1, .5, .9, .15, .55, .55]
    weir = dict(type="weir", inlet_row=1, outlet_row=1, discharge_coefficient=.65,
                crest_length_m=25., inlet_col=0)
    pipe = dict(type="culvert", inlet_row=1, outlet_row=1, length_m=2., manning_n=.012,
                entrance_loss_coefficient=.4, exit_loss_coefficient=.8,
                inlet_invert_m=.1, outlet_invert_m=.05)
    lift = dict(type="pump", inlet_row=1, on_depth_m=.45, off_depth_m=.2)
    records = [
        dict(weir, id="sharp", weir_type="sharp_crested", crest_elevation_m=.4, outlet_col=40),
        dict(weir, id="broad", weir_type="broad_crested", crest_elevation_m=.1, outlet_col=320),
        dict(pipe, id="pipe", shape="circular", diameter_m=1.1, inlet_col=80, outlet_col=120),
        dict(pipe, id="box", shape="box", width_m=.35, height_m=.25, inlet_col=160,
             outlet_col=40, maximum_discharge_m3s=.01),
        dict(pipe, id="gate", shape="circular", diameter_m=.1, inlet_col=80, outlet_col=160, one_way=True),
        dict(type="bridge", id="bridge", inlet_row=1, inlet_col=200, outlet_row=1, outlet_col=280,
             opening_invert_m=0., opening_width_m=1.5, opening_height_m=.8),
        dict(lift, id="curve", inlet_col=240, outlet_row=1, outlet_col=400,
             head_flow_curve=[[0., 2.], [.2, 1.7], [.6, 0.]]),
        dict(lift, id="external", inlet_col=360, outlet_stage_m=.3, max_head_m=1., capacity_m3_s=.7),
        dict(lift, type="screw_pump", id="screw", inlet_col=440, outlet_row=1, outlet_col=480,
             max_head_m=1., displacement_m3_rev=.7, speed_rpm=60., volumetric_efficiency=.9, full_depth_m=.5),
    ]
    options = dict(nx=x.shape[1], ny=x.shape[0], dx=np.linspace(.8,1.2,x.shape[1]), dy=1.,
                   bed_elevation=np.zeros_like(depth), active_mask=active, manning_n=.02,
                   explicit_maximum_dt=.2, structures=records)
    return options, depth


@pytest.mark.parametrize("device,mode,restart", [
    pytest.param("rust:cpu", "compact", dict(threads=1), marks=installed),
    pytest.param("vulkan:0", "tiles", dict(execution_mode="dense"), marks=pytest.mark.skipif(
        os.getenv("FLOODWARP_VULKAN") != "1", reason="requires direct Vulkan wheel")),
])
def test_native_links_graded_grid_and_pump_restart(tmp_path, device, mode, restart):
    options, depth = transfer_case()
    reference = create_overland_solver(device="cpu", **options)
    reference.set_water_depth(depth=depth)
    path = tmp_path/"links.npz"
    with create_overland_solver(device=device, execution_mode=mode, **options) as solver:
        solver.set_water_depth(depth=depth)
        expected = reference.run_device_loop(duration=.4)
        actual = solver.run_device_loop(duration=.4)
        assert actual["steps"] == expected["steps"]
        assert actual["rejected_cfl_trials"] == expected["rejected_cfl_trials"] > 0
        solver.capture_state()
        for name in ("structure_records", "pump_records", "pump_enabled", "maximum"):
            np.testing.assert_allclose(solver._fields[name].numpy(), reference._fields[name].numpy(),
                                       atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(solver.get_conservative_state(), reference.get_conservative_state(),
                                   atol=1.e-12, rtol=1.e-12)
        records = {row["id"]: row for row in solver.get_structure_diagnostics()}
        assert records["sharp"]["limited_steps"] > 0
        assert records["pipe"]["reverse_volume_m3"] > 0.
        assert records["gate"]["reverse_volume_m3"] == 0.
        assert records["curve"]["starts"] == 1
        assert solver.cumulative_accounting()["pump_outflow"] == pytest.approx(.28, abs=1.e-13)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-12
        slot = solver.capture_device_state()
        solver.save_checkpoint(path=path)
        solver.set_pump_enabled(enabled={"external": False})
        solver.run_device_loop(duration=.1)
        assert solver.cumulative_accounting()["pump_outflow"] == pytest.approx(.28, abs=1.e-13)
        solver.restore_device_state(state=slot)
        assert solver.get_structure_diagnostics() == list(records.values())
        solver.run_device_loop(duration=.1)
        assert solver.cumulative_accounting()["pump_outflow"] == pytest.approx(.35, abs=1.e-13)
        final = solver.get_conservative_state()
        diagnostic = solver.get_structure_diagnostics()

    with create_overland_solver(device=device, **restart, **options) as restored:
        restored.load_checkpoint(path=path)
        restored.run_device_loop(duration=.1)
        np.testing.assert_array_equal(restored.get_conservative_state(), final)
        assert restored.get_structure_diagnostics() == diagnostic
        assert abs(restored.cumulative_accounting()["residual"]) < 1.e-12


@pytest.mark.parametrize("device", [
    pytest.param("rust:cpu", marks=installed),
    pytest.param("vulkan:0", marks=pytest.mark.skipif(
        os.getenv("FLOODWARP_VULKAN") != "1", reason="requires direct Vulkan wheel")),
])
@pytest.mark.parametrize("pressure, cap, projected", [
    (False, .025, False), (True, .025, False), (True, .14, True),
])
def test_channel_clock_preserves_outer_interval(device, pressure, cap, projected):
    from floodwarp import LocalGrid, create_local_solver
    if device == "rust:cpu":
        from gpu_execution.leaf_cpu import LeafSurface
        if not hasattr(LeafSurface, "set_maximum_substep"):
            pytest.skip("Requires the CPU channel clock extension")
    leaves = [(x, y, 2, 2) for y in range(0, 12, 2) for x in range(0, 8, 2)]
    leaves += [(x, y, 1, 1) for y in range(12) for x in range(8, 28)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    initial = .6+.001*np.cos(x/4.)+.005*np.sin(y/4.)
    predictor = "face" if projected or not pressure else "cell"
    options = dict(implicit_gravity=pressure, subcycle_mask=x>8., maximum_dt=.25,
                   minimum_dt=.001, subcycle_predictor=predictor)
    with create_local_solver(grid, device=device, maximum_substep=cap, **options) as solver:
        for invalid in (False, 0., .0009, np.nan, np.inf):
            with pytest.raises(ValueError, match="maximum_substep"):
                if device == "rust:cpu":
                    solver.configure_cpu_schedule(maximum_substep=invalid)
                else:
                    create_local_solver(grid, device=device, maximum_substep=invalid, **options)
        solver.set_water_depth(initial)
        solver.set_source_rates(rain=.0001)
        assert solver.prepare()["maximum_substep"] == cap
        result = solver.run_device_loop(duration=.25)
        assert result["maximum_substep"] == cap and result["substeps"] >= np.ceil(.25/cap)
        assert result["steps"] < result["substeps"] and solver.time == .25
        # On the 1 m channel, 25 ms is below the projection threshold
        # dt * sqrt(g*h) >= .32 * dx. Exercise both sides of this gate.
        if pressure:
            assert bool(result["pressure_solves"]) == projected
        if device == "vulkan:0":
            assert result["backend"] == "direct_vulkan"
        warp = create_local_solver(grid, device="cpu", maximum_substep=cap, **options)
        warp.set_water_depth(initial)
        warp.set_source_rates(rain=.0001)
        assert warp.run_device_loop(duration=.25)["substeps"] == result["substeps"]
        np.testing.assert_allclose(solver.get_conservative_state(), warp.get_conservative_state(),
                                   rtol=1.e-10, atol=1.e-12)
        residual = grid.areas*(solver.get_conservative_state()[:, 0]-initial-.000025)
        volumes = solver.get_interval_face_volumes()
        for sign, cells in ((1., solver.faces.conn.left), (-1., solver.faces.conn.right)):
            ids = cells.numpy()
            np.add.at(residual, ids[ids>=0], sign*volumes[ids>=0])
        np.testing.assert_allclose(residual, 0., atol=1.e-12)
