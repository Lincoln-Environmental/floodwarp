"""Set FLOODWARP_VULKAN=1 with an installed direct release worker."""

import os

import numpy as np
import pytest

from floodwarp import create_overland_solver
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, diagnostics, load_checkpoint, save_checkpoint


def test_unsupported_vulkan_methods_are_explicit():
    for method in ("li", "fv1", "fv2"):
        with pytest.raises(NotImplementedError, match="Hancock"):
            create_overland_solver(solver_method=method, device="vulkan:0")


hardware = pytest.mark.skipif(os.environ.get("FLOODWARP_VULKAN") != "1", reason="requires FP64 Vulkan")


def storm(device, *, cap=0.25, **options):
    y, x = np.indices((8, 29))
    terrain = terrain_from_array(elevation=0.002 * (x + y), dx=1.1, dy=1.5,
                                 row_order="south_to_north", vertical_datum="local")
    west = np.zeros((8, 30), dtype=int)
    west[:, 0] = 3
    west[:, -1] = 1
    model = create_model(terrain=terrain, device=device, initial_depth=np.where(x < 8, 0.2, 0.0),
                         rainfall_series=([0., 0.3, 0.9], [0., 0.001, 0.]),
                         rainfall_end_behavior="finite_support", stage_datum="local", boundary_qx=west,
                         stage_series_qx=([0., 0.5, 2.], [0.2, 0.4, 0.2]), explicit_maximum_dt=cap, **options)
    model.solver.set_exponential_infiltration(f0=1.e-4, fd=0.002, conductivity=2.e-5)
    model.solver.set_rainfall_spatial_multiplier(multiplier=0.5 + 0.01*x)
    return model


@hardware
def test_public_advance_and_rollback():
    model = storm("vulkan:0")
    with model.solver as solver:
        dt = solver.step()
        assert solver.steps == 1 and 0. < dt < 0.25
        saved = solver.capture_device_state(slot="base")
        result = advance(model=model, end_time=1.5)
        assert result["backend"] == "direct_vulkan" and result["setup_seconds"] == 0.
        expected = solver.get_conservative_state()
        assert abs(diagnostics(model=model)["residual_m3"]) < 1.e-10
        solver.set_source_rates(rain=0.005)
        with pytest.raises(RuntimeError, match="step limit"):
            solver.run_device_loop(duration=3., max_steps=1)
        solver.restore_device_state(state=saved)
        assert solver.time == dt
        advance(model=model, end_time=1.5)
        np.testing.assert_allclose(solver.get_conservative_state(), expected, atol=1.e-12)
        assert sum(solver.get_timestep_histogram()["counts"]) == solver.steps
        assert not solver.capture_state()["arrays"]["rain"].any()


@hardware
@pytest.mark.skipif(os.environ.get("FLOODWARP_CUDA_RESTART") != "1", reason="requires NVIDIA Warp")
def test_cuda_vulkan_checkpoint_round_trip(tmp_path):
    cuda = storm("cuda:0")
    vk = storm("vulkan:0")
    path = tmp_path / "storm.npz"
    with vk.solver:
        advance(model=cuda, end_time=0.4)
        save_checkpoint(model=cuda, path=path)
        load_checkpoint(model=vk, path=path)
        advance(model=vk, end_time=0.95)
        advance(model=cuda, end_time=0.95)
        save_checkpoint(model=vk, path=path)
        resumed = storm("cuda:0")
        load_checkpoint(model=resumed, path=path)
        for model in (cuda, resumed):
            advance(model=model, end_time=1.5)
        assert cuda.solver.steps == resumed.solver.steps
        a, b = cuda.solver.capture_state(), resumed.solver.capture_state()
        for name in ("q", "maximum", "inflow", "outflow", "soil", "rain_sum", "volume_x", "volume_y",
                     "fv2_cfl_predictor", "dt_histogram"):
            np.testing.assert_allclose(a["arrays"][name], b["arrays"][name], atol=1.e-7)
        np.testing.assert_allclose(cuda.solver.get_qx(), resumed.solver.get_qx(), atol=1.e-7)


@hardware
def test_vulkan_raster_project(tmp_path):
    pytest.importorskip("rasterio")
    pytest.importorskip("matplotlib")
    pytest.importorskip("pyproj")
    pytest.importorskip("shapely")
    pytest.importorskip("pyogrio")
    import json
    from pathlib import Path
    import floodwarp
    from floodwarp.ui_runner import RunConfig, execute_run

    rain = tmp_path / "rain.csv"
    rain.write_text("time_h,rainfall_mm_h\n0,360\n0.0002777777777777778,0\n")
    dem = Path(floodwarp.__file__).parent / "ui_assets/example/dem.tif"
    config = RunConfig(dem=str(dem), rainfall_csv=str(rain), output_parent=str(tmp_path),
                       vertical_datum="local", device="vulkan:0", boundary="closed",
                       duration_s=2., interval_s=1.)
    output = tmp_path / "project"
    execute_run(config=config, output=output)
    saved = json.loads((output / "run_config.json").read_text())
    assert saved["resolved"]["device"] == "vulkan:0"
    assert saved["actual_final_time_s"] == 2.
    assert (output / "checkpoint.npz").is_file()


@hardware
def test_auto_selects_tiles_for_narrow_wet_columns():
    ny, nx = 256, 264
    depth = np.zeros((ny, nx))
    depth[:, 7:9] = 0.05
    with create_overland_solver(nx=nx, ny=ny, dx=2., dy=2., active_mask=np.ones_like(depth, dtype=bool),
                                device="vulkan:0", explicit_maximum_dt=0.125) as solver:
        solver.set_water_depth(depth=depth)
        solver.run_device_loop(duration=.5)
        assert solver.execution_diagnostics()["execution"] == "tiles"
        solver.configure_execution(mode="dense")
        solver.run_device_loop(duration=.25)
        assert solver.execution_diagnostics()["execution"] == "dense"
        assert solver.steps == 6
        assert solver.cumulative_accounting()["storage"] == pytest.approx(4.*depth.sum())


@hardware
def test_checkpoint_forcing_shares_only_unchanged_planes():
    with storm("vulkan:0").solver as solver:
        solver.step()
        first = solver.capture_device_state(slot="first")
        solver.step()
        second = solver.capture_device_state(slot="second")
        for key, field in first["forcing"].items():
            assert second["forcing"][key] is field
            assert not field.flags.writeable
        solver.set_source_rates(rain=.01)
        solver.set_boundary_stage_qx(stage=np.full((8, 30), .25))
        changed = solver.capture_device_state(slot="second")
        for key in ("rain", "stages_x"):
            assert changed["forcing"][key] is not first["forcing"][key]
        for key in ("infil", "stages_y"):
            assert changed["forcing"][key] is first["forcing"][key]
        for saved in (first, changed, first):
            solver.restore_device_state(state=saved)
            snapshot = solver.capture_state()
            for key, field in saved["forcing"].items():
                np.testing.assert_array_equal(snapshot["arrays"][key], field)
    for read in (solver.capture_state, solver.get_water_depth, solver.cumulative_accounting):
        with pytest.raises(RuntimeError, match="closed"):
            read()


@hardware
@pytest.mark.parametrize("budget", [1, 3])
def test_bounded_observation_replay(budget):
    from floodwarp.hydraulic_adjoint import Observation

    rows = [
        Observation(1.5, [1, 28], "q", component=1),
        Observation(.2, [10, 4, 10], offset=[2., 3., 2.]),
        Observation(.4, [2, 4], "soil"),
        Observation(.8, [30, 50], "flux_x", scale=1.5),
        Observation(1.2, [4, 8], "volume_y"),
    ]
    with storm("vulkan:0").solver as solver:
        with pytest.raises(ValueError, match="observation"):
            solver.record_trajectory([Observation(.2, [9999])])
        assert solver.steps == 0
        with solver.record_trajectory(rows, checkpoint_budget=budget) as track:
            assert len(track.slots) == budget
            assert track.schedule.shape == (solver.steps, 2)
            assert sum(solver.get_timestep_histogram()["counts"]) == solver.steps
            assert track.predictions[2] == track.predictions[4]
            assert track.times[1.5] == solver.steps
            np.testing.assert_allclose(track.predictions[:2], solver.get_momentum()[0].flat[[1, 28]])
            solver.run_device_loop(duration=.125)
            live = solver.capture_state()
            np.testing.assert_array_equal(track.replay(), track.predictions)
            other = track.replay([Observation(.2, [4]), Observation(1.2, [8], "volume_y")])
            np.testing.assert_allclose(other, [track.predictions[3]-3., track.predictions[-1]], atol=1.e-14)
            with pytest.raises(ValueError, match="existing output times"):
                track.replay([Observation(.3, [1])])
            assert solver.time == live["time"] and solver.steps == live["steps"]
            current = solver.capture_state()
            for name in ("q", "soil", "volume_x", "volume_y", "maximum", "dt_histogram", "fv2_cfl_predictor"):
                np.testing.assert_array_equal(live["arrays"][name], current["arrays"][name])
        with pytest.raises(RuntimeError, match="closed"):
            track.replay()


@hardware
@pytest.mark.skipif(os.environ.get("FLOODWARP_CUDA_RESTART") != "1", reason="requires NVIDIA Warp")
def test_gauges_against_native_hydraulic_observations():
    from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

    rows = [
        Observation(.9, [2, 6], "volume_x"),
        Observation(.2, [6, 40], offset=[1., 2.]),
        Observation(.9, [8, 42], "soil"),
        Observation(.9, [1, 32], "q", 2),
        Observation(.9, [6, 30], "flux_x", scale=1.5),
    ]
    native = HydraulicLinearization(storm("cuda:0").solver, rows, checkpoint_budget=2, device_loop=True)
    with storm("vulkan:0").solver as solver, solver.record_trajectory(rows) as direct:
        np.testing.assert_allclose(direct.predictions, native.predictions, atol=2.e-7)
        np.testing.assert_allclose(direct.schedule, native.schedule, atol=2.e-7)


@hardware
def test_calibration_fields_reuse_plan_and_restore():
    def bind(solver):
        y, x = np.indices((8, 29))
        solver.set_manning(manning_n=.012 + x * .001)
        solver.set_rainfall_spatial_multiplier(multiplier=.6 + .02*y)
        solver.set_rainfall_hyetograph(times_s=solver._times, rates_m_s=np.array([0., .004, 0.]))
        solver.set_exponential_infiltration(f0=.0004, fd=.001, conductivity=.0001)

    with storm("vulkan:0").solver as fresh:
        bind(fresh)
        fresh.run_device_loop(duration=.7)
        expected = fresh.get_conservative_state()
    with storm("vulkan:0").solver as solver:
        saved = solver.capture_device_state()
        plan = solver._plan
        solver.run_device_loop(duration=.7)
        original = solver.get_conservative_state()
        solver.restore_device_state(state=saved)
        bind(solver)
        assert solver._plan is plan
        solver.run_device_loop(duration=.7)
        np.testing.assert_array_equal(solver.get_conservative_state(), expected)
        assert np.max(np.abs(expected-original)) > 1.e-6
        solver.restore_device_state(state=saved)
        snapshot = solver.capture_state()
        np.testing.assert_array_equal(snapshot["rain_rates"], saved["rain_rates"])
        for key, field in saved["forcing"].items():
            np.testing.assert_array_equal(snapshot["arrays"][key], field)
        solver.run_device_loop(duration=.7)
        np.testing.assert_array_equal(solver.get_conservative_state(), original)


@hardware
def test_fixed_clock_trials_recompute_checkpoints_and_preserve_live_controls():
    from floodwarp.hydraulic_adjoint import Observation

    rows = [Observation(.2, [4, 10]), Observation(.4, [4], "soil"),
            Observation(.8, [20, 31], "volume_x"), Observation(1.2, [6], "q", component=1)]
    with storm("vulkan:0").solver as solver:
        with solver.record_trajectory(rows, checkpoint_budget=3) as track:
            plan = solver._plan
            solver.run_device_loop(duration=.05)
            snapshot = solver.capture_state()
            changed = dict(manning=.025, rain_rates=np.array([0.,.00101,0.]),
                           multiplier=.55, f0=.00011, conductivity=.000021)
            trial = track.replay(controls=changed)
            assert track.diagnostics["replay_steps"] == len(track.schedule)
            assert np.max(abs(trial-track.predictions)) > 1.e-9
            np.testing.assert_array_equal(track.replay(rows[1:], controls=changed), trial[2:])
            np.testing.assert_array_equal(track.replay(), track.predictions)
            with pytest.raises(ValueError, match="unprepared"):
                track.replay(controls={"bed": 1.})
            with pytest.raises(RuntimeError):
                track.replay(controls={"rain": 1.e5})
            np.testing.assert_array_equal(track.replay(), track.predictions)
            after = solver.capture_state()
            assert solver._plan is plan and after["time"] == snapshot["time"]
            np.testing.assert_array_equal(after["rain_rates"],snapshot["rain_rates"])
            for name in ("manning", "multiplier", "f0", "conductivity", "rain", "q", "soil", "volume_x",
                         "volume_y", "dt_histogram", "fv2_cfl_predictor", "maximum"):
                np.testing.assert_array_equal(after["arrays"][name],snapshot["arrays"][name])


@hardware
def test_stage_trials_retain_device_and_restore_written_levels():
    from floodwarp.hydraulic_adjoint import Observation

    rows = [Observation(.2, [0, 29]), Observation(.7, [0, 30], "volume_x")]
    with storm("vulkan:0").solver as solver:
        with solver.record_trajectory(rows, checkpoint_budget=2) as track:
            plan = solver._plan
            saved = solver.capture_device_state()
            stages = np.full((9, 29), .22)
            changed = dict(levels_x=[.201, .401, .201], stages_y=stages)
            trial = track.replay(controls=changed)
            assert np.max(abs(trial-track.predictions)) > 1.e-7
            assert solver._plan is plan
            assert solver._stage_identity == saved["stages"]
            np.testing.assert_array_equal(solver._fields["stages_y"].numpy(), saved["forcing"]["stages_y"])
            np.testing.assert_array_equal(track.replay(), track.predictions)
            with pytest.raises(ValueError, match="unprepared"):
                track.replay(controls={"stages_x": np.zeros((8, 30))})
            with pytest.raises(ValueError, match="knot"):
                track.replay(controls={"levels_x": [1.]})
            assert solver._plan is plan
            durable = solver.capture_state()
            solver.set_stage_series(axis="x", series=([0., .5, 2.], [.21, .41, .21]))
            assert durable["configuration"]["stage_forcing"] == saved["stages"]
            assert solver._plan is plan
            solver.restore_device_state(state=saved)
            assert solver._configuration()["stage_forcing"] == saved["stages"]
            saved["checkpoint"].release()


@hardware
def test_initial_state_trial_updates_inventory_only_for_trial():
    from floodwarp.hydraulic_adjoint import Observation

    rows = [Observation(.05, [1, 8]), Observation(.1, [0, 8], "flux_x")]
    with storm("vulkan:0").solver as fresh:
        fresh.set_water_depth(depth=.12)
        fresh.set_momentum(hu=.001, hv=-.001)
        q = fresh.get_conservative_state()
        with fresh.record_trajectory(rows) as reference:
            expected = reference.predictions.copy()
            clock = reference.schedule.copy()
    with storm("vulkan:0").solver as solver:
        with solver.record_trajectory(rows) as track:
            original = solver.cumulative_accounting()
            plan = solver._plan
            np.testing.assert_array_equal(track.schedule, clock)
            solver.take_transfers()
            trial = track.replay(controls={"q": q.reshape(-1, 3)})
            assert track.last_replay["steps"] == len(clock)
            assert track.last_replay["wall_seconds"] >= track.last_replay["loop_seconds"] > 0.
            assert track.last_replay["balance_check_seconds"] > 0.
            assert track.last_replay["gauge_bytes"] == trial.nbytes
            transfers = solver.take_transfers()
            if transfers:
                assert transfers["bulk_upload_bytes"] >= q.nbytes
                assert transfers["bulk_download_bytes"] >= trial.nbytes
                assert not any(solver.take_transfers().values())
            np.testing.assert_allclose(trial, expected, atol=1.e-12)
            with pytest.raises(ValueError, match="momenta"):
                track.replay(controls={"q": q[..., 0]})
            assert track.last_replay is None
            with pytest.raises(RuntimeError, match="dry"):
                track.replay(controls={"q": q * [0., 1., 1.]})
            assert solver._plan is plan
            assert solver.cumulative_accounting() == original
            np.testing.assert_array_equal(track.replay(), track.predictions)
        with solver.record_trajectory([Observation(.3, [1])]) as continuation:
            with pytest.raises(ValueError, match="unprepared"):
                continuation.replay(controls={"q": q})


@hardware
@pytest.mark.parametrize("reference_device,predictor,precision", [
    ("cpu", "damped", "fp64"),
    pytest.param("cuda:0", "legacy", "fp32_power", marks=pytest.mark.skipif(
        os.environ.get("FLOODWARP_CUDA_RESTART") != "1", reason="requires NVIDIA Warp")),
])
def test_resident_control_trials_against_native_tangent_and_reverse(reference_device, predictor, precision):
    from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

    def wet_storm(device):
        # Avoid ambiguous initial velocity slopes at a uniform, stationary front.
        solver = storm(device, timestep_predictor=predictor, manning_precision=precision).solver
        rng = np.random.default_rng(3214)
        solver.set_water_depth(depth=rng.uniform(.14, .18, (8, 29)))
        solver.set_momentum(hu=rng.normal(size=(8, 29)) * .01, hv=rng.normal(size=(8, 29)) * .01)
        return solver

    ids = [0, 1, 31, 61]
    rows = [Observation(.2, np.arange(7)), Observation(.45, ids, "flux_x"),
            Observation(.45, ids, "volume_x"), Observation(.6, ids, "soil"),
            Observation(.6, ids, "q", 1)]
    reference = wet_storm(reference_device)
    initial = reference.get_conservative_state().reshape(-1, 3).copy()
    native = HydraulicLinearization(reference, rows, checkpoint_budget=2, device_loop=True)
    rng = np.random.default_rng(416)
    scales = dict(manning=.01, multiplier=.2, f0=2.e-5, fd=.001, conductivity=1.e-5)
    direction = {key: scale * rng.normal(size=len(initial)) for key, scale in scales.items()}
    direction.update(q=rng.normal(size=initial.shape) * .005,
                     levels_x=np.array([.04, -.02, .01]), rain_rates=np.array([0., .0003, 0.]))
    tangent = native.jvp(direction)
    weights = rng.normal(size=len(tangent))
    adjoint = native.vjp(weights, fields=direction)
    projected = sum(np.sum(adjoint[key] * value) for key, value in direction.items())
    np.testing.assert_allclose(projected, tangent @ weights, rtol=1.e-7, atol=1.e-10)

    with wet_storm("vulkan:0") as solver, solver.record_trajectory(rows, checkpoint_budget=2, linearize=True) as track:
        np.testing.assert_allclose(track.schedule, native.schedule, atol=1.e-8)
        np.testing.assert_allclose(track.predictions, native.predictions, atol=1.e-8)
        base = {key: solver._fields[key].numpy().copy() for key in scales}
        base.update(q=initial, levels_x=np.array(solver._stage_identity["x"][1]), rain_rates=solver._rates.copy())

        def evaluate(delta):
            controls = {}
            for name, value in direction.items():
                trial = base[name] + delta * value
                controls[name] = trial.reshape(solver._shape) if name in scales else trial
            return track.replay(controls=controls)

        epsilon = 1.e-4
        direct = track.jvp(direction)
        np.testing.assert_allclose(direct, tangent, rtol=1.e-7, atol=1.e-9)
        reverse = track.vjp(weights, fields=direction)
        for key in direction:
            np.testing.assert_allclose(reverse[key], adjoint[key], rtol=1.e-6, atol=1.e-8, err_msg=key)
        dot = sum(np.sum(reverse[key] * value) for key, value in direction.items())
        np.testing.assert_allclose(dot, direct @ weights, rtol=1.e-11, atol=1.e-12)
        difference = (evaluate(epsilon) - evaluate(-epsilon)) / (2 * epsilon)
        np.testing.assert_allclose(difference, tangent, atol=5.e-7, rtol=1.e-5)
        np.testing.assert_allclose(difference @ weights, projected, atol=1.e-6)


@hardware
@pytest.mark.skipif(os.environ.get("FLOODWARP_CUDA_RESTART") != "1", reason="requires NVIDIA Warp")
def test_stationary_front_initial_momentum_on_accepted_clock():
    from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

    rows = [Observation(.2, np.arange(7)), Observation(.45, [0, 1, 31, 61], "flux_x"),
            Observation(.6, [0, 1, 31, 61], "q", 1)]
    cuda = storm("cuda:0").solver
    initial = cuda.get_conservative_state().reshape(-1, 3).copy()
    direction = np.zeros_like(initial)
    rng = np.random.default_rng(616)
    wet = initial[:, 0] > .1
    direction[wet, 1:] = .005 * rng.normal(size=(wet.sum(), 2))
    native = HydraulicLinearization(cuda, rows, checkpoint_budget=1, device_loop=True)
    # At zero velocity both velocity slopes are tied. Compare the actual
    # perturbed solutions on both backends, without assuming linearity.
    epsilon = 1.e-4
    high = initial + epsilon * direction
    low = initial - epsilon * direction
    native.slots[0]["q"].assign(high)
    plus = native.replay()
    native.slots[0]["q"].assign(low)
    minus = native.replay()
    native.slots[0]["q"].assign(initial)
    with storm("vulkan:0").solver as solver, solver.record_trajectory(rows) as track:
        np.testing.assert_allclose(track.schedule, native.schedule, atol=1.e-8)
        upper = track.replay(controls={"q": high})
        lower = track.replay(controls={"q": low})
        np.testing.assert_allclose(upper, plus, atol=1.e-8)
        np.testing.assert_allclose(lower, minus, atol=1.e-8)
        np.testing.assert_allclose((upper - lower) / (2 * epsilon),
                                   (plus - minus) / (2 * epsilon), atol=5.e-7)


@hardware
def test_cfl_violation_can_restart_a_forward_trial_without_changing_the_reference():
    from floodwarp.hydraulic_adjoint import Observation
    from gpu_execution.surface import ReplayCFLViolation

    rows = [Observation(.2, [0, 8]), Observation(.4, [1, 8], "volume_x")]
    with storm("vulkan:0", timestep_predictor="damped").solver as fresh:
        fresh.set_water_depth(depth=4.)
        q = fresh.get_conservative_state()
        with fresh.record_trajectory(rows) as reference:
            expected = reference.predictions.copy()
            steps = fresh.steps
    with storm("vulkan:0", timestep_predictor="damped").solver as solver, solver.record_trajectory(rows) as track:
        before = solver.get_conservative_state()
        with pytest.raises(ReplayCFLViolation):
            track.replay(controls={"q": q})
        assert track.last_replay is None
        trial = track.replay(controls={"q": q}, adaptive_on_rejection=True)
        assert track.last_replay["adaptive_retry"] and track.last_replay["steps"] == steps
        np.testing.assert_array_equal(trial, expected)
        np.testing.assert_array_equal(solver.get_conservative_state(), before)
        np.testing.assert_array_equal(track.replay(), track.predictions)
        with pytest.raises(ValueError, match="unprepared"):
            track.replay(controls={"bed": 1.}, adaptive_on_rejection=True)
        assert track.last_replay is None
    with storm("vulkan:0", timestep_predictor="damped").solver as solver:
        with solver.record_trajectory(rows, linearize=True) as track:
            before = solver.get_conservative_state()
            with pytest.raises(ReplayCFLViolation):
                with track.linearized_trial({"q": q}):
                    pytest.fail("An unstable calibration clock must be rejected")
            np.testing.assert_array_equal(solver.get_conservative_state(), before)
            np.testing.assert_array_equal(track.replay(), track.predictions)


def gravity_pulse(device, *, local=True):
    y, x = np.indices((39, 97))
    block = (abs(x - 48) <= 2) & (abs(y - 19) <= 2)
    solver = create_overland_solver(
        device=device, nx=97, ny=39, dx=2., dy=2., bed_elevation=np.zeros_like(x),
        active_mask=np.ones_like(x, dtype=bool), manning_n=0., implicit_gravity=True,
        local_switching=local,
    )
    solver.set_water_depth(depth=1. + .08 * block)
    solver.set_momentum(hu=.2 * block, hv=.1 * block)
    solver.set_source_rates(rain=2.e-5, infil=1.e-5)
    return solver


@hardware
@pytest.mark.parametrize("local", [True, False])
def test_gravity_wet_front_rollback_and_restart(local):
    reference = gravity_pulse("cpu", local=local)
    with gravity_pulse("vulkan:0", local=local) as solver:
        settings = solver.prepare()
        assert settings["surface_implicit_gravity"]
        assert settings["surface_local_switching"] is local
        initial = solver.capture_device_state()
        report = solver.run_device_loop(duration=1.2, record_clock=True)
        native = reference.run_device_loop(duration=1.2)
        assert report["backend"] == "direct_vulkan"
        assert report["rejected_cfl_trials"] == native["rejected_cfl_trials"] > 0
        assert report["steps"] == native["steps"]
        assert report["pressure_steps"] == native["pressure_steps"]
        if local:
            assert report["local_steps"] == native["local_steps"] == 2
            assert report["local_substeps"] == 20
            assert report["local_peak_cells"] == native["local_peak_cells"]
            assert report["pressure_chebyshev_sweeps"] > 0
            assert report["pressure_residual_fraction"] <= 1.005
        else:
            assert report["pressure_steps"] == 0
        expected = reference.get_conservative_state()
        np.testing.assert_allclose(solver.get_conservative_state(), expected, atol=1.e-10)
        for axis in ("qx", "qy"):
            np.testing.assert_allclose(solver.get_cumulative_face_volumes()[axis],
                                       reference.get_cumulative_face_volumes()[axis], atol=1.e-10)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-9
        snapshot = solver.capture_state()
        solver.restore_device_state(state=initial)
        initial["checkpoint"].release()
        solver._advance(1.2, report["steps"], False, schedule=report["schedule"])
        np.testing.assert_allclose(solver.get_conservative_state(), expected, atol=1.e-10)
        solver.restore_state(state=snapshot)
        solver.run_device_loop(duration=.1)
        reference.run_device_loop(duration=.1)
        np.testing.assert_allclose(solver.get_conservative_state(),
                                   reference.get_conservative_state(), atol=1.e-10)


@hardware
def test_gravity_pressure_actions_share_the_accepted_graph():
    with gravity_pulse("vulkan:0") as solver:
        initial = solver.capture_device_state()
        report = solver.run_device_loop(duration=1.2)
        assert report["pressure_steps"] == 2
        snapshot = solver.get_conservative_state()
        y, x = np.indices(snapshot.shape[:2])
        direction = np.sin(x/10.) + np.cos(y/20.)
        tangent = solver.pressure_jvp(rhs=direction)
        reverse = solver.pressure_vjp(direction)
        np.testing.assert_allclose(tangent["delta"], reverse["rhs"], atol=1.e-10)
        np.testing.assert_array_equal(solver.get_conservative_state(), snapshot)
        solver.restore_device_state(state=initial)
        initial["checkpoint"].release()
        with pytest.raises(RuntimeError, match="projected final step"):
            solver.pressure_system()


@hardware
def test_tiled_gravity_tracks_stage_rain_and_recession():
    y, x = np.indices((49, 99))
    wet = (x > 37) & (x < 50)
    bx = np.zeros((49, 100), dtype=int)
    bx[0, 0] = 3

    def channel(mode):
        solver = create_overland_solver(
            device="vulkan:0", nx=99, ny=49, dx=2., dy=2., bed_elevation=np.where(wet, 0., 1.5),
            active_mask=np.ones_like(wet), manning_n=.03, implicit_gravity=True,
            explicit_maximum_dt=2., execution_mode=mode,
        )
        solver.set_water_depth(depth=np.where(wet, 1. + .01*np.cos(.05*y), 0.))
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_stage_qx(stage=np.full(bx.shape, 1.5))
        return solver

    with channel("dense") as dense, channel("tiles") as tiles:
        for duration, rain, loss, stage in ((5., 0., 0., 1.5), (1.2, .002, 0., 1.505),
                                            (.6, 0., .006, 1.5), (3., 0., 0., 1.5)):
            for solver in (dense, tiles):
                solver.set_source_rates(rain=rain, infil=loss)
                solver.set_boundary_stage_qx(stage=np.full(bx.shape, stage))
            a = dense.run_device_loop(duration=duration, record_clock=True)
            b = tiles.run_device_loop(duration=duration, record_clock=True)
            if duration == 5.:
                assert 0 < b["packed_pressure_solves"] <= b["pressure_steps"] < b["steps"]
            np.testing.assert_array_equal(a["schedule"], b["schedule"])
            assert a["pressure_steps"] == b["pressure_steps"]
            assert abs(tiles.cumulative_accounting()["residual"]) < 1.e-9
            np.testing.assert_allclose(tiles.get_conservative_state(), dense.get_conservative_state(), atol=1.e-10)
            for axis, volumes in dense.get_cumulative_face_volumes().items():
                np.testing.assert_allclose(tiles.get_cumulative_face_volumes()[axis], volumes, atol=1.e-10)


@hardware
def test_resident_control_trials_wetting_transpose_across_checkpoint_blocks(monkeypatch):
    from floodwarp.hydraulic_adjoint import Observation

    # Exercise recursive cuts and partial command windows with a bounded tape.
    monkeypatch.setenv("DW_VK_SURFACE_TAPE_STEPS", "19")
    ids = [2, 3, 4, 4, 5, 6, 7, 8]
    rows = [Observation(1.85, ids, field) for field in ("q", "flux_y", "volume_x", "soil")]
    rng = np.random.default_rng(211)
    scales = dict(bed=.1, manning=.01, multiplier=.02, conductivity=1.e-6,
                  rain=1.e-5, infil=1.e-5, soil=1.e-6)
    direction = {name: rng.normal(size=8*29)*scale for name, scale in scales.items()}
    direction["levels_x"] = np.array([.1, .2, -.1])
    weights = rng.normal(size=len(ids)*len(rows))
    with storm("vulkan:0", manning_precision="fp64", cap=.032).solver as solver:
        with solver.record_trajectory(rows, linearize=True, checkpoint_budget=4) as op:
            state = solver.get_conservative_state()
            tangent = op.jvp(direction)
            gradient = op.vjp(weights, fields=direction)
            assert op.diagnostics["reverse_replay_steps"] > len(op.schedule) > op.diagnostics["tape_steps"]
            projected = sum(np.sum(gradient[k]*value) for k, value in direction.items())
            np.testing.assert_allclose(tangent @ weights, projected, atol=1.e-12, rtol=1.e-11)
            again = op.vjp(-weights, fields=["manning"])["manning"]
            np.testing.assert_allclose(again, -gradient["manning"], atol=1.e-13)
            np.testing.assert_array_equal(state, solver.get_conservative_state())


@hardware
def test_leaf_front_reactivation():
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 1, 1) for y in range(5) for x in range(160)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 1, "quadtree")
    x = grid.centres[:, 0]
    options = dict(device="vulkan:0", bed_elevation=np.zeros_like(x),
                   boundaries={"west": .34}, maximum_dt=.15)
    with create_local_solver(grid, **options) as dense, create_local_solver(grid, **options) as sparse:
        for seconds, rain in ((3., 0.), (.25, .0001), (.4, 0.)):
            for solver in (dense, sparse):
                solver.set_source_rates(rain=rain, infil=1.e-5)
            expected = dense.run_device_loop(duration=seconds)
            result = sparse.run_device_loop(duration=seconds, sparse=True)
            assert result["backend"] == "direct_vulkan"
            assert result["steps"] == expected["steps"]
            if seconds == 3.:
                assert result["rebuilds"] > 1 and result["cells"] < expected["cells"] // 2
            np.testing.assert_array_equal(sparse.get_conservative_state(), dense.get_conservative_state())
            np.testing.assert_array_equal(sparse.get_interval_face_volumes(), dense.get_interval_face_volumes())
            assert abs(sparse.cumulative_accounting()["residual"]) < 1.e-11


@hardware
@pytest.mark.parametrize("pc", ["packed", "diagonal"])
def test_leaf_gravity_split_faces(pc):
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 2, 2) for y in range(0, 12, 2) for x in range(0, 8, 2)]
    leaves.extend((x, y, 1, 1) for y in range(12) for x in range(8, 28))
    grid = LocalGrid(leaves, np.zeros(2), np.full(2, .5), 2, "quadtree")
    x, y = grid.centres.T
    options = dict(implicit_gravity=True, pressure_mask=x < 12., pressure_preconditioner=pc)
    reference = create_local_solver(grid, device="cpu", **options)
    with create_local_solver(grid, device="vulkan:0", **options) as worker:
        for model in (worker, reference):
            model.set_water_depth(1.+.01*np.sin(x/2.)*np.cos(y))
            model.set_source_rates(rain=.0001, infil=.00002)
        expected = reference.step_with_receipt(remaining_time=.8)
        actual = worker.step_with_receipt(remaining_time=.8)
        np.testing.assert_allclose(actual.face_volumes.numpy(), expected.face_volumes.numpy(), atol=1.e-12)
        assert np.max(abs(actual.defect())) < 2.e-14
        reference_stats = reference.run_device_loop(duration=.7)
        stats = worker.run_device_loop(duration=.7)
        assert stats["backend"] == "direct_vulkan"
        assert stats["pressure_iterations"] > 0
        for field in ("steps", "pressure_solves", "pressure_levels", "pressure_rows"):
            assert stats[field] == reference_stats[field]
        assert stats["pressure_max_residual_ratio"] <= 1.01
        np.testing.assert_allclose(worker.get_conservative_state(), reference.get_conservative_state(), atol=1.e-11)
        assert abs(worker.cumulative_accounting()["residual"]) < 1.e-11


@hardware
@pytest.mark.parametrize("local", [False, True])
def test_gravity_trajectory_transpose_across_method_changes(local):
    """A smooth deep start projects, then the reflected wave triggers HLL."""
    from floodwarp.hydraulic_adjoint import Observation

    rng = np.random.default_rng(334)
    shape = (39, 97) if local else (7, 11)
    ny, nx = shape
    n = int(np.prod(shape))
    y, x = np.indices(shape)
    block = (abs(x-nx//2) <= 2) & (abs(y-ny//2) <= 2) & local
    depth = 1. + .08*block + .00004*rng.normal(size=shape)
    model = create_overland_solver(device="vulkan:0", nx=nx, ny=ny, dx=1., dy=1.,
                                   manning_n=.023, manning_precision="fp64",
                                   implicit_gravity=True, local_switching=local,
                                   bed_elevation=.00005*np.cos(x+y), active_mask=np.ones(shape, bool))
    model.set_water_depth(depth=depth)
    model.set_momentum(hu=.021+.2*block+.002*rng.normal(size=shape),
                       hv=.013+.1*block+.001*rng.normal(size=shape))
    model.set_source_rates(rain=.0001, infil=.00001)
    q = model.get_conservative_state().reshape(-1, 3).copy()
    ids = np.unique(np.r_[0, 1, nx-1, rng.integers(n, size=16)])
    start, end = .39, 8.19
    if local:
        # Sample both sides of the moving explicit/implicit interface.
        ids = np.unique(np.r_[ids, n//2+np.arange(-10, 11)])
        start, end = .48, .96
    rows = [Observation(start, ids, "q", 1), Observation(start, ids, "flux_x"),
            Observation(end, ids, "volume_y"), Observation(end, ids), Observation(end, ids, "q", 2)]
    base = dict(q=q, manning=np.full(n, .023), rain=np.full(n, .0001), infil=np.full(n, .00001))
    direction = dict(q=.001*rng.normal(size=q.shape), manning=.01*rng.normal(size=n),
                     rain=.0002*rng.normal(size=n), infil=.00001*rng.normal(size=n))
    with model, model.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
        assert 0 < op.diagnostics["pressure_steps"] < len(op.schedule)
        assert op.diagnostics["checkpoints"] == 1
        if local:
            assert op.diagnostics["local_steps"] > 0
        else:
            # The small global solve shares PCG directions across invocations.
            assert op.diagnostics["pressure_retries"] == 0
        accepted = model.get_conservative_state().copy()
        seed = rng.normal(size=op.predictions.size)
        reverse = op.vjp(seed, fields=direction)
        if local and model._plan.settings.get("surface_retained_tape"):
            assert op.diagnostics["reverse_replay_steps"] == 0
        tangent = op.jvp(direction)
        dot = sum(np.sum(reverse[k]*a) for k, a in direction.items())
        np.testing.assert_allclose(tangent @ seed, dot, rtol=1.e-7, atol=1.e-10)

        def evaluate(epsilon):
            controls = {k: (base[k]+epsilon*a).reshape((n, 3) if k == "q" else shape)
                        for k, a in direction.items()}
            return op.replay(controls=controls)

        # The local pulse has very small slope differences. Larger
        # perturbations cross the limiter and change the active branch.
        eps = 3.e-7 if local else 1.e-5
        difference = (evaluate(eps)-evaluate(-eps))/(2.*eps)
        np.testing.assert_allclose(tangent, difference, rtol=1.e-5, atol=5.e-8)
        if local:
            # Changing the bed keeps the same initial depth and momentum.
            # Use an independent direction across both band interfaces.
            dz = .001*np.random.default_rng(628).normal(size=shape)
            bed = model._fields["bed"].numpy().copy().reshape(shape)
            tangent = op.jvp({"bed": dz})
            grad = op.vjp(seed, fields=["bed"])["bed"]
            np.testing.assert_allclose(tangent @ seed, grad @ dz.ravel(), atol=1.e-10)
            step = 1.e-7
            plus = op.replay(controls={"bed": bed+step*dz})
            minus = op.replay(controls={"bed": bed-step*dz})
            np.testing.assert_allclose(tangent, (plus-minus)/(2.*step), rtol=1.e-5, atol=5.e-8)
            np.testing.assert_array_equal(op.replay(), op.predictions)
        np.testing.assert_array_equal(accepted, model.get_conservative_state())


@hardware
def test_leaf_front_face_prediction():
    from floodwarp import GridBuilder, create_local_solver

    grid = GridBuilder(extent=(0., 0., 24., 12.), base_size=2.)
    grid.refine_lines([[(8., 0.), (8., 12.)]], cell_size=.5, buffer=2.)
    leaves = grid.build(method="quadtree").with_cell_ordered_faces()
    x = leaves.centres[:, 0]
    states = {}
    trials = {}
    for prediction in ("cell", "face"):
        with create_local_solver(
            leaves, device="vulkan:0", implicit_gravity=True, subcycle_mask=x < 12.,
            manning_n=0., maximum_dt=8., subcycle_predictor=prediction,
        ) as solver:
            solver.set_water_depth((x < 10.) * 1.)
            stats = solver.run_device_loop(duration=3.)
            assert stats["backend"] == "direct_vulkan"
            assert stats["subcycle_predictor"] == prediction
            assert stats["rejected_cfl_trials"] > 0
            assert stats["pressure_max_residual_ratio"] <= 1.01
            assert abs(solver.cumulative_accounting()["residual"]) < 1.e-11
            trials[prediction] = stats["rejected_substeps"]
            accepted = solver.get_conservative_state()
            states[prediction] = accepted[:, 0].copy()
            assert states[prediction].min() >= 0.
            reference = create_local_solver(
                leaves, device="cpu", implicit_gravity=True, subcycle_mask=x < 12.,
                manning_n=0., maximum_dt=8., subcycle_predictor=prediction,
            )
            reference.set_water_depth((x < 10.) * 1.)
            warp = reference.run_device_loop(duration=3.)
            for key in ("steps", "substeps", "rejected_substeps"):
                assert warp[key] == stats[key]
            np.testing.assert_allclose(reference.get_conservative_state(), accepted,
                                       rtol=1.e-9, atol=1.e-11)
    assert 0 < trials["face"] < trials["cell"] // 2
    # The inner clocks differ. A 5 ms reference gives maximum errors of
    # 10.18 mm and 8.96 mm for these two choices on this advancing front.
    np.testing.assert_allclose(states["cell"], states["face"], rtol=0., atol=.002)


@hardware
def test_resident_control_trials_reverse_gauge_series(monkeypatch):
    """Multiple output times and duplicates share a bounded reverse tape."""
    from floodwarp.hydraulic_adjoint import Observation

    probes = [1, 3, 3, 5, 7, 9]
    rows = [Observation(i/32., probes, ("q", "volume_y", "soil", "flux_x")[i % 4])
            for i in range(1, 25)]
    rng = np.random.default_rng(33437)
    weights = rng.normal(size=len(probes)*len(rows))
    direction = dict(manning=rng.normal(size=8*29)*.01, levels_x=np.array([.01, -.02, .01]))
    with storm("vulkan:0", manning_precision="fp64").solver as solver:
        with solver.record_trajectory(rows, linearize=True, checkpoint_budget=1) as op:
            live = solver.get_conservative_state()
            jt = op.vjp(weights, fields=direction)
            assert op.diagnostics["reverse_intervals"] == 1
            assert op.diagnostics["reverse_replay_steps"] < 2*len(op.schedule)
            if op.diagnostics["tape_steps"] >= len(op.schedule):
                assert op.diagnostics["reverse_replay_steps"] == 0
            dot = sum(jt[field] @ vector for field, vector in direction.items())
            np.testing.assert_allclose(dot, op.jvp(direction) @ weights, atol=1.e-11)
            with op.linearized_trial({"manning": .025}) as trial:
                assert len(trial.schedule) > 16
                np.testing.assert_array_equal(trial.schedule, op.schedule)
                trial_jt = trial.vjp(weights, fields=direction)
                if solver._plan.settings.get("surface_record_replay"):
                    assert trial.diagnostics["reverse_replay_steps"] == op.diagnostics["reverse_replay_steps"]
                updated = sum(trial_jt[k] @ direction[k] for k in direction)
                np.testing.assert_allclose(updated, trial.jvp(direction) @ weights, atol=1.e-11)
            np.testing.assert_array_equal(live, solver.get_conservative_state())
            # Force multiple groups within one checkpoint, then the
            # single-output protocol used by older workers.
            for limit in (25, 0):
                monkeypatch.setitem(solver._plan.settings, "surface_reverse_seeds", limit)
                reference = op.vjp(weights, fields=direction)
                assert op.diagnostics["reverse_intervals"] > 1
                for name in direction:
                    np.testing.assert_allclose(jt[name], reference[name], rtol=0., atol=1.e-13)
                np.testing.assert_array_equal(live, solver.get_conservative_state())


@hardware
def test_leaf_gravity_gauge_windows_and_late_rollback():
    """Keep sparse samples and the signed ledger on one accepted transaction."""
    from floodwarp import RectilinearGrid, as_local_grid, create_local_solver

    grid = as_local_grid(RectilinearGrid.uniform(nx=32, ny=8, dx=1.))
    depth = 1.+.01*np.sin(.2*grid.centres[:, 0])
    options = dict(device="vulkan:0", implicit_gravity=True, auto_switch=True, maximum_dt=.2)
    cells = [16, 127, 16]
    faces = [8, 9]
    gauges = [("depth", cells), ("hv", cells), ("rain", cells), ("volume", faces)]
    times = [.12, .35, .6]
    expected = []
    cumulative = 0.
    with create_local_solver(grid, **options) as reference:
        reference.set_water_depth(depth)
        reference.set_source_rates(rain=.0001, infil=.00001)
        for t in times:
            reference.run_device_loop(duration=t-reference.time)
            q = reference.get_conservative_state()
            totals = reference.cells.totals.numpy()
            cumulative = cumulative + reference.get_interval_face_volumes()
            expected.append(np.r_[q[cells, 0], q[cells, 2], totals[cells, 0], cumulative[faces]])
        steps = reference.steps
    with create_local_solver(grid, **options) as solver:
        solver.set_water_depth(depth)
        solver.set_source_rates(rain=.0001, infil=.00001)
        solver.prepare()
        solver._plan.take_transfers()
        stats = solver.run_gauges(times=times, gauges=gauges)
        transfer = solver._plan.take_transfers()
        assert transfer["bulk_download_bytes"] == 8*(7*grid.n+2*11+2)
        assert stats["backend"] == "direct_vulkan" and stats["pressure_solves"] > 0
        assert sum(stats["window_steps"]) == solver.steps == steps
        assert solver.time == .6
        np.testing.assert_allclose(stats["gauges"], expected, atol=1.e-12)
        np.testing.assert_allclose(solver.get_conservative_state(), q, atol=1.e-12)
        np.testing.assert_allclose(solver.get_interval_face_volumes(), cumulative, atol=1.e-12)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-10
        with pytest.raises(ArithmeticError, match="step limit"):
            solver.run_gauges(times=[.65, .8], gauges=gauges, max_steps=1)
        assert solver.time == .6 and solver.steps == steps
        np.testing.assert_allclose(solver.get_conservative_state(), q, atol=1.e-12)
        np.testing.assert_allclose(solver.get_interval_face_volumes(), cumulative, atol=1.e-12)

        # Mutating a public host view must invalidate the retained mirror.
        # The failed transaction above must leave the prior mirror valid.
        solver._plan.take_transfers()
        solver.cells.q.numpy()[16, 0] += .002
        solver.cells.totals.numpy()[16, 0] += .002
        solver.run_device_loop(duration=.01)
        assert solver._plan.take_transfers()["bulk_upload_bytes"] >= 7*grid.n*8
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-10
        solver.run_device_loop(duration=.01)
        assert solver._plan.take_transfers()["bulk_upload_bytes"] < 7*grid.n*8


@hardware
def test_resident_control_trials_stage_tracks_the_bed():
    from floodwarp.hydraulic_adjoint import Observation

    shape = (6, 13)
    y, x = np.indices(shape)
    bed = .002*np.sin(x+.8*y)
    rng = np.random.default_rng(35)
    dz = .002*rng.normal(size=shape)
    ids = np.array([5, 9, 36, 5, 77])
    scale = np.array([1., .5, -2., 1.5, 1.])
    rows = []
    for t in (.04, .08):
        rows.extend((Observation(t, ids, "stage", scale=scale, offset=.23),
                     Observation(t, ids)))
    with create_overland_solver(nx=13, ny=6, dx=1., dy=1., device="vulkan:0",
                                bed_elevation=bed, active_mask=x >= 0,
                                manning_precision="fp64") as solver:
        solver.set_water_depth(depth=.5+.002*rng.normal(size=shape))
        solver.set_momentum(hu=.02, hv=.003)
        with solver.record_trajectory(rows, linearize=True) as op:
            changed = bed + .1*dz
            with op.linearized_trial({"bed": changed}) as trial:
                stage, depth = trial.predictions.reshape(2, 2, -1).transpose(1, 0, 2)
                np.testing.assert_allclose(stage, .23 + scale*(depth+changed.ravel()[ids]),
                                           rtol=0., atol=1.e-14)
                seed = rng.normal(size=stage.size*2)
                tangent = trial.jvp({"bed": dz})
                transpose = trial.vjp(seed, fields=["bed"])
                np.testing.assert_allclose(seed @ tangent, transpose["bed"] @ dz.ravel(),
                                           rtol=1.e-9, atol=1.e-12)
                eps = 1.e-6
                plus = trial.replay(controls={"bed": changed+eps*dz})
                minus = trial.replay(controls={"bed": changed-eps*dz})
                np.testing.assert_allclose(tangent, (plus-minus)/(2.*eps), rtol=1.e-5, atol=1.e-9)
            np.testing.assert_array_equal(op.predictions, op.replay())
