"""Hancock compact, sparse and tiled stepping against dense solves."""

import numpy as np
import pytest
import warp as wp
from floodwarp.fv2_solver import HancockSolver
from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import create_model
from floodwarp.solver_factory import create_overland_solver
from validation.hancock_channel import channel, fingerprint


@pytest.mark.parametrize("nx,ny", [(1, 1), (32, 8), (131, 17)])
def test_corner_and_hole_ledgers_match_separate_face_passes(device, nx, ny):
    y, x = np.indices((ny, nx))
    mask = ((x + y) % 11 != 4) & ((x != 1) | (y != 0))
    options = dict(
        nx=nx, ny=ny, dx=np.linspace(1.2, 1.5, nx), dy=np.linspace(2.3, 2.1, ny),
        bed_elevation=0.01 * x, active_mask=mask, manning_n=0.03, maximum_dt=0.025, device=device,
    )
    original = HancockSolver(**options, compact_step=False, execution_mode="dense")
    compact = HancockSolver(**options, execution_mode="tiles")
    for solver in (original, compact):
        solver.set_water_depth(depth=np.where(mask, 0.3, 0.))
        bx = 3 * np.diff(mask, axis=1, prepend=False, append=False)
        by = 3 * np.diff(mask, axis=0, prepend=False, append=False)
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_type_qy(boundary_type=by)
        solver.set_boundary_stage_qx(stage=np.full(bx.shape, 0.6))
        solver.set_boundary_stage_qy(stage=np.full(by.shape, 0.05))
        solver.run_device_loop(duration=0.15)
    before, after = original.capture_state(), compact.capture_state()
    for name, values in before["arrays"].items():
        # The old GPU face passes race in atomic addition order at corners.
        if name in ("inflow", "outflow"):
            np.testing.assert_allclose(after["arrays"][name], values, atol=0., rtol=2.e-15)
        else:
            np.testing.assert_array_equal(after["arrays"][name], values, err_msg=name)
    water = compact.cumulative_accounting()
    assert water["boundary_inflow"] > 0 and water["boundary_outflow"] > 0
    assert abs(water["residual"]) < 1.e-9


def test_tiled_rain_resumes_after_dry_segment_and_multiplier_change(device):
    options = dict(
        nx=257, ny=13, dx=2., dy=2., bed_elevation=np.zeros((13, 257)), manning_n=0.03,
        active_mask=np.ones((13, 257), dtype=bool), maximum_dt=0.2, device=device,
    )
    solvers = [HancockSolver(**options, execution_mode=mode) for mode in ("dense", "tiles")]
    for solver in solvers:
        solver.set_rainfall_hyetograph(
            times_s=[0., 1., 2., 3., 4., 5., 7.], rates_m_s=[0., 0., 1.e-4, 0., 0., 1.e-4, 1.e-4]
        )
        solver.set_exponential_infiltration(f0=3.e-5, fd=0.01, conductivity=1.e-6)
    for col, duration in [(32, 3.4), (192, 1.9), (112, 0.7)]:
        multiplier = np.zeros((13, 257))
        multiplier[4, col] = 1.
        for solver in solvers:
            solver.set_rainfall_spatial_multiplier(multiplier=multiplier)
            solver.run_device_loop(duration=duration)
        assert fingerprint(solvers[0]) == fingerprint(solvers[1])
        assert solvers[1].capture_state()["arrays"]["rain_sum"].reshape(multiplier.shape)[4, col] > 0.
        assert solvers[1].execution_diagnostics()["evaluated_cells"] < multiplier.size


def test_compact_step_matches_two_stage_knots_rain_retries_and_restart(device):
    mode, policy = ('tiles', 'directional')
    y, x = np.indices((13, 99))
    mask = (y != 7) | (x < 40)
    options = dict(
        ny=13,
        nx=99,
        dx=1.25,
        dy=2.5,
        active_mask=mask,
        bed_elevation=50.0 - 0.002 * x,
        manning_n=0.035,
        maximum_dt=1.0,
        device=device,
        cfl_policy=policy,
        execution_mode=mode,
        manning_precision="fp32_power",
    )
    options.update(dx=np.linspace(1.1, 1.4, 99), dy=np.linspace(2.8, 2.2, 13))
    reference = HancockSolver(**options, compact_step=False)
    candidate = HancockSolver(**options)
    before = reference.execution_diagnostics()
    after = candidate.execution_diagnostics()
    assert after["compact_step"] and not before["compact_step"]
    assert after["scheduling_bytes"] - before["scheduling_bytes"] == 20
    for solver in (reference, candidate):
        solver.set_water_depth(depth=np.where(x < 14, 1.2, 0.0))
        solver.set_momentum(hu=np.where(x < 14, 0.2, 0.0), hv=0.0)
        bx = np.zeros((13, 100), dtype=np.int32)
        by = np.zeros((14, 99), dtype=np.int32)
        bx[3:6, 0] = 3
        by[0, 45:52] = 3
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_type_qy(boundary_type=by)
        solver.set_stage_series(axis="x", series=([0.0, 0.45, 1.8], [51.2, 51.3, 51.0]))
        solver.set_stage_series(axis="y", series=([0.0, 0.32, 1.8], [49.0, 50.1, 50.2]))
        solver.set_rainfall_hyetograph(times_s=[0.0, 0.53, 0.96], rates_m_s=[0.0, 8e-5, 0.0])
        solver.set_rainfall_spatial_multiplier(multiplier=np.where(x > 72, 1.0, 0.0))
        solver.set_exponential_infiltration(f0=3e-6, fd=0.01, conductivity=5e-7)
    for end in (0.69, 1.2, 1.8):
        a, b = [s.run_device_loop(duration=end - s.time) for s in (reference, candidate)]
        if end == 0.69:
            assert b["rejected_cfl_trials"] > 0
        for key in ("steps", "rejected_cfl_trials", "dt_min_s", "dt_max_s", "dt_rms_s"):
            assert a[key] == b[key]
        old, new = reference.capture_state(), candidate.capture_state()
        np.testing.assert_array_equal(old["control"], new["control"])
        for name, values in old["arrays"].items():
            np.testing.assert_array_equal(values, new["arrays"][name], err_msg=name)
        np.testing.assert_array_equal(
            reference.predictor_fallback_cells(), candidate.predictor_fallback_cells()
        )
        if end == 1.2:
            candidate.restore_state(state=old)
    assert abs(candidate.cumulative_accounting()["residual"]) < 1e-9


def test_channel_wakes_for_rain_and_releases_after_dense_fallback(device):
    dense, river = channel(nx=69, ny=30, mode="dense", device=device)
    hybrid, _ = channel(nx=69, ny=30, mode="hybrid", device=device)
    # The first call crosses rainfall onset in the captured device loop.
    for end in (120.0, 210.0, 240.0, 330.0, 480.0):
        for s in (dense, hybrid):
            s.run_device_loop(duration=end - s.time)
        assert fingerprint(dense) == fingerprint(hybrid)
        report = hybrid.execution_diagnostics()
        assert report["dense_fallback"] == (end == 240.0)
        plain = hybrid.get_water_depth()[~river]
        if end == 120.0:
            assert 0.0 < plain.min() <= plain.max() < hybrid.dry_depth
            assert report["full_cells"] < report["film_or_dry_cells"]
        elif end == 240.0:
            assert plain.min() > hybrid.dry_depth
            assert report["full_cells"] == river.size
            hybrid.restore_state(state=dense.capture_state())
        else:
            assert plain.max() == 0.0
            assert report["evaluated_cells"] < river.size
    water = hybrid.cumulative_accounting()
    assert water["boundary_inflow"] > 0 and water["boundary_outflow"] > 0
    assert abs(water["residual"]) < 1.0e-9


def test_moving_rain_stage_and_thin_channel(device):
    y, x = np.indices((19, 193))
    channel = (y == 9) | (x < 32) | (x > 155)
    settings = dict(
        nx=193,
        ny=19,
        dx=1.0,
        dy=1.0,
        bed_elevation=-0.002 * x,
        active_mask=channel,
        maximum_dt=1.0,
        manning_n=0.03,
        device=device,
    )
    dense, tiled = (HancockSolver(execution_mode=m, **settings) for m in ("dense", "tiles"))
    for s in (dense, tiled):
        bx = np.zeros((19, 194), dtype=np.int32)
        bx[9, 0] = 3
        s.set_boundary_type_qx(boundary_type=bx)
        s.set_stage_series(axis="x", series=([0.0, 1.0, 3.0, 30.0], [0.0, 0.15, 0.0, 0.0]))
        s.set_exponential_infiltration(f0=5.0e-6, fd=0.01, conductivity=2.0e-7)
    for step, centre in enumerate((175, 175, 0, 45, 75, 0, 129, 171)):
        rain = np.where(channel & (abs(x - centre) <= 1), 2.0e-5, 0.0) if centre else np.zeros(x.shape)
        for s in (dense, tiled):
            s.set_source_rates(rain=rain)
        for duration in (0.125, 0.875):
            stats = [s.run_device_loop(duration=duration) for s in (dense, tiled)]
            for key in ("steps", "dt_min_s", "dt_max_s", "rejected_cfl_trials"):
                assert stats[0][key] == stats[1][key]
            a, b = dense.capture_state(), tiled.capture_state()
            for name in a["arrays"]:
                np.testing.assert_array_equal(a["arrays"][name], b["arrays"][name], err_msg=name)
            np.testing.assert_array_equal(dense.predictor_fallback_cells(), tiled.predictor_fallback_cells())
            if step == 0:
                film = tiled.get_water_depth()[9, 175]
                assert 0.0 < film < tiled.dry_depth
        if step == 3:
            tiled.restore_state(state=dense.capture_state())
    assert tiled.cumulative_accounting()["boundary_inflow"] > 0.0
    assert abs(tiled.cumulative_accounting()["residual"]) < 1.0e-10


def make_solver(*, device, mode, **options):
    y, x = np.indices((13, 97))
    solver = create_overland_solver(
        solver_method="hancock",
        nx=97,
        ny=13,
        dx=1.25,
        dy=2.5,
        bed_elevation=50.0 - 0.002 * x,
        active_mask=(y != 7) | (x < 40),
        manning_n=0.035,
        device=device,
        execution_mode=mode,
        **options,
    )
    solver.set_water_depth(depth=np.where(x < 14, 1.2, 0.0))
    solver.set_rainfall_hyetograph(times_s=[0.0, 0.53, 0.96], rates_m_s=[0.0, 8.0e-5, 0.0])
    solver.set_exponential_infiltration(f0=3.0e-6, fd=0.01, conductivity=5.0e-7)
    return solver


@pytest.mark.parametrize("predictor", ["geometric", "damped"])
def test_geometric_dense_and_hybrid_match_through_rain_retries_and_restart(device, predictor):
    policy = 'directional'
    options = dict(device=device, timestep_predictor=predictor, cfl_policy=policy)
    dense = make_solver(mode="dense", **options)
    hybrid = make_solver(mode="hybrid", **options)
    for end in (0.69, 1.2, 1.8):
        left = dense.run_device_loop(duration=end - dense.time)
        right = hybrid.run_device_loop(duration=end - hybrid.time)
        assert dense.time == hybrid.time == end
        assert left["rejected_cfl_trials"] == right["rejected_cfl_trials"]
        assert fingerprint(dense) == fingerprint(hybrid)
        if end == 0.69:
            assert left["rejected_cfl_trials"] > 0
            assert dense.numerical_configuration()["timestep_predictor"] == predictor
            hybrid = make_solver(mode="hybrid", **options)
            hybrid.restore_state(state=dense.capture_state())
    budget = dense.cumulative_accounting()
    assert budget["rain"] == pytest.approx(0.5 * 0.96 * 8.0e-5 * (97 * 12 + 40) * 1.25 * 2.5)
    assert abs(budget["residual"]) < 1.0e-9


def test_hancock_mixed_arithmetic_on_shallow_high_datum_plane(device, tmp_path):
    grade, depth, manning, datum = 0.005, 0.0002, 0.035, 1.0e6
    bed = np.broadcast_to(datum - grade * (np.arange(32) + 0.5), (4, 32))
    terrain = terrain_from_array(
        elevation=bed, dx=1.0, dy=1.0, row_order="south_to_north", vertical_datum="local"
    )
    bx, by = boundary_faces(terrain=terrain)
    bx[:, -1] = 2
    options = dict(
        terrain=terrain,
        solver_method="hancock",
        manning_n=manning,
        device=device,
        initial_depth=depth,
        explicit_maximum_dt=0.02,
        boundary_qx=bx,
        boundary_qy=by,
    )
    reference = create_model(**options, manning_precision="fp64").solver
    mixed = create_model(**options).solver
    mixed_flux = create_model(**options, flux_precision="fp32_wet").solver
    combined = create_model(**options, flux_precision="fp32_wet", predictor_precision="fp32_advection").solver
    moment = depth ** (5.0 / 3.0) * np.sqrt(grade) / manning
    for solver in (reference, mixed, mixed_flux, combined):
        solver.set_momentum(hu=moment, hv=0.0)
        solver.run_device_loop(duration=4.0)
        assert solver.q.dtype == wp.vec3d
        balance = solver.cumulative_accounting()
        assert abs(balance["residual"]) <= 1.0e-8 * max(1.0, solver.initial_volume)
    reference_flux = reference.get_cumulative_face_volumes()["qx"][:, 16]
    for solver in (mixed, mixed_flux, combined):
        np.testing.assert_allclose(
            solver.get_water_depth(), reference.get_water_depth(), rtol=0.0, atol=1.0e-9
        )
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
    resumed = create_model(**options, flux_precision="fp32_wet", predictor_precision="fp32_advection").solver
    resumed.load_checkpoint(path=path)
    for solver in (resumed, combined):
        solver.run_device_loop(duration=0.1)
    np.testing.assert_array_equal(resumed.get_conservative_state(), combined.get_conservative_state())
