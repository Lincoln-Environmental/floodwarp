"""Pressure-path controls with native momentum, forcing, ledgers and rollback."""

import numpy as np
import pytest

from floodwarp.hydraulic_adjoint import HydraulicLinearization
from floodwarp.solver_factory import create_overland_solver
from validation.warp_default import basin, raster, setup, weak_dam_depth


def _loop(model, duration):
    return model.run_device_loop(duration=duration, use_cpu_graph=model.device.is_cpu)


def _assert_balanced(model):
    assert np.isfinite(model.get_conservative_state()).all()
    assert model.get_water_depth().min() >= 0.0
    assert abs(model.cumulative_accounting()["residual"]) < 1.0e-10 * max(
        model.initial_volume, 1.0
    )


def test_masked_shoreline_lake_and_disconnected_pools(device):
    y, x = np.indices((13, 33))
    mask = (x != 11) & ((x != 23) | (y != 7))
    bed = 1.0e5 + np.where(x == 20, 2.0, (x + y) / 128.0)
    depth = np.where(mask, np.maximum(1.0e5 + 1.0 - bed, 0.0), 0.0)
    model = create_overland_solver(
        nx=33,
        ny=13,
        dx=2.0,
        dy=2.0,
        bed_elevation=bed,
        active_mask=mask,
        device=device,
        implicit_gravity=True,
    )
    model.set_water_depth(depth=depth)
    report = _loop(model, 5.0)
    assert report["pressure_steps"] == report["steps"]
    assert report["pressure_iterations"] == 0
    np.testing.assert_array_equal(model.get_water_depth(), depth)
    np.testing.assert_allclose(model.get_momentum(), 0.0, atol=1.0e-13)
    _assert_balanced(model)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("taper_walls", [False, True])
def test_transverse_momentum_moves_with_the_current(device, transpose, taper_walls):
    # On the interior plateau h=1, u=0.5 and v(x,t)=v(x-0.5*t,0) solve the
    # full equations. A local-inertial update would leave the pulse still.
    j, i = np.indices((128, 192))
    x = i + 0.5 - 96.0
    h = np.ones_like(x)
    carrier = np.minimum(1.0, (96.0 - np.abs(x)) / 40.0)
    hu = 0.5 * carrier
    hv = 0.1 * np.exp(-((x / 6.0) ** 2))
    if taper_walls:
        # Remove the wall impact while preserving the same central plateau.
        y = j + 0.5 - 64.0
        hu = 0.5 * np.sin(0.5 * np.pi * carrier)
        hv *= np.sin(0.5 * np.pi * np.minimum(1.0, (64.0 - np.abs(y)) / 32.0))
    if transpose:
        h, hu, hv = h.T, hv.T, hu.T
    model = raster(
        depth=h,
        bed=np.zeros_like(h),
        dx=1.0,
        rough=0.0,
        device=device,
        implicit_gravity=True,
        local_switching=False,
    )
    model.set_momentum(hu=hu, hv=hv)
    stats = _loop(model, 5.0)
    assert stats["pressure_iterations"] > 0
    if taper_walls:
        assert stats["pressure_steps"] == stats["steps"]
    else:
        # A short wave reflected from the wall requires explicit steps.
        assert 0 < stats["pressure_steps"] < stats["steps"]
    assert (
        stats["pressure_retries"] == 0 and stats["pressure_residual_fraction"] <= 1.005
    )
    transverse = model.get_momentum()[0].T if transpose else model.get_momentum()[1]
    region = np.s_[52:76, 64:128]
    expected = 0.1 * np.exp(-(((x[region] - 2.5) / 6.0) ** 2))
    assert np.sqrt(np.mean((transverse[region] - expected) ** 2)) < 3.0e-4
    _assert_balanced(model)


@pytest.mark.parametrize("case", ["ritter", "stoker", "weak"])
def test_front_uses_native_explicit_steps(device, case):
    original, duration = setup(case, device=device)
    candidate, _ = setup(case, device=device, implicit=True)
    if case != "weak":
        duration = 1.0
    a = _loop(original, duration)
    b = _loop(candidate, duration)
    assert b["pressure_steps"] == b["pressure_iterations"] == 0
    for key in ("steps", "rejected_cfl_trials", "dt_min_s", "dt_rms_s", "dt_max_s"):
        assert a[key] == b[key]
    before, after = original.capture_state(), candidate.capture_state()
    for key in before["arrays"]:
        np.testing.assert_array_equal(
            before["arrays"][key], after["arrays"][key], err_msg=key
        )
    if case == "weak":
        x = (np.arange(128) + 0.5 - 64) * 2.0
        exact = weak_dam_depth(x, dx=2.0, time=duration)
        assert np.mean((candidate.get_water_depth() - exact) ** 2) ** 0.5 < 0.0021
    _assert_balanced(candidate)


def _mixed(device):
    # A deep low-Froude pool shares the grid with a shallow channel.
    # The pressure path must account for both prescribed and free faces.
    y, x = np.indices((9, 35))
    mask = (y != 2) & ((x != 8) | (y != 6))
    bed = np.where(y < 2, 0.0, 0.02 * np.cos(x / 7.0))
    depth = np.where(y < 2, 0.01, 1.0 + 0.02 * np.cos(x / 12.0) - bed)
    s = create_overland_solver(
        ny=9,
        nx=35,
        dx=2.0,
        dy=2.0,
        active_mask=mask,
        bed_elevation=bed,
        device=device,
        implicit_gravity=True,
    )
    s.set_water_depth(depth=np.where(mask, depth, 0.0))
    s.set_momentum(hu=np.where(y < 2, 0.0001, 0.0), hv=0.0)
    tx = np.zeros((9, 36), dtype=int)
    tx[:2, 0], tx[:2, -1] = 3, 2
    s.set_boundary_type_qx(boundary_type=tx)
    s.set_stage_series(axis="x", series=([0.0, 0.6, 6.0], [0.011, 0.012, 0.011]))
    s.set_rainfall_spatial_multiplier(multiplier=np.where(x > 15, 0.5, 1.0))
    s.set_rainfall_hyetograph(times_s=[0.0, 0.8, 6.0], rates_m_s=[1.0e-5, 3.0e-5, 0.0])
    s.set_exponential_infiltration(f0=3e-6, fd=0.001, conductivity=5e-7)
    return s


def test_pressure_forcing_receipts_and_restart(device, tmp_path):
    model = _mixed(device)
    report = _loop(model, 1.2)
    assert report["pressure_steps"] > 0 and report["pressure_chebyshev_sweeps"] > 0
    budget = model.cumulative_accounting()
    assert (
        min(
            budget[k]
            for k in ("boundary_inflow", "boundary_outflow", "rain", "infiltration")
        )
        > 0
    )
    path = tmp_path / "pressure.npz"
    model.save_checkpoint(path=path)
    restart = _mixed(device)
    restart.load_checkpoint(path=path)
    receipt = model.step_with_device_receipt(fixed_dt=0.25).to_host()
    restart.step(fixed_dt=0.25)
    area = 4.0
    residual = area * (receipt.water_depth_end - receipt.water_depth_start)
    residual += np.diff(receipt.qx_volume, axis=1) + np.diff(receipt.qy_volume, axis=0)
    residual -= area * (receipt.injection_depth - receipt.extraction_depth)
    np.testing.assert_allclose(residual, 0.0, atol=3e-15, rtol=0.0)
    for m in (model, restart):
        _loop(m, 1.0)
        _assert_balanced(m)
    left, right = model.capture_state(), restart.capture_state()
    for key, values in left["arrays"].items():
        np.testing.assert_array_equal(values, right["arrays"][key], err_msg=key)


def test_true_residual_failure_retries_without_committing(device, monkeypatch):
    # Resolve both modes well enough to enter the pressure solve.
    options = basin(65, 33, device=device)
    model, clean = [raster(**options, implicit_gravity=True) for _ in range(2)]
    for m in (model, clean):
        m.set_source_rates(rain=1e-5, infil=3e-6)
    solve = model._pressure.solve
    attempts = []

    def corrupt_once():
        solve()
        if not attempts:
            model._pressure.delta.fill_(0.1)
        attempts.append(True)

    monkeypatch.setattr(model._pressure, "solve", corrupt_once)
    receipt = model.step_with_receipt(fixed_dt=0.5)
    assert len(attempts) == 2 and receipt.native_rejected_trials == 1
    assert 0.0 < model.time < 0.25
    clean.step(fixed_dt=model.time)
    left, right = model.capture_state(), clean.capture_state()
    for key, values in left["arrays"].items():
        np.testing.assert_array_equal(values, right["arrays"][key], err_msg=key)
    _assert_balanced(model)


@pytest.mark.parametrize("local", [False, True])
def test_pressure_switch_matches_independent_dense_solve(device, local):
    # Exercise both Chebyshev windows and PCG on a non-square hierarchy.
    # Repeat the short solve after PCG has overwritten the work buffers.
    ny, nx = 5, 9
    y, x = np.indices((ny, nx))
    model = raster(
        depth=1.0 + 0.003 * np.cos(np.pi * (x + 0.5) / nx),
        bed=np.zeros_like(x),
        rough=0.0,
        dx=2.0,
        device=device,
        implicit_gravity=True,
        local_switching=local,
    )
    for duration, sweeps in (
        (1.26, 0),
        (0.5, 14),
        (1.0, 32 if local else 0),
        (0.5, 14),
    ):
        stats = _loop(model, duration)
        assert stats["steps"] == stats["pressure_steps"] == 1
        assert stats["pressure_retries"] == 0
        assert stats["pressure_chebyshev_sweeps"] == sweeps
        assert (stats["pressure_iterations"] == 0) == bool(sweeps)
        solve = model._pressure
        matrix = np.eye(nx * ny)
        for stride, links in ((1, solve.level.east), (nx, solve.level.north)):
            for i, weight in enumerate(links.numpy()):
                if weight:
                    j = i + stride
                    matrix[i, i] += weight
                    matrix[j, j] += weight
                    matrix[i, j] -= weight
                    matrix[j, i] -= weight
        exact = np.linalg.solve(matrix, solve.b.numpy())
        np.testing.assert_allclose(solve.delta.numpy(), exact, atol=1e-11, rtol=1e-9)
        if not sweeps:
            # Verify each coarse diagonal against P.T A P on partial blocks.
            for index, level in enumerate(solve.mg.levels[1:], start=1):
                span = 2**index
                parents = (y // span) * level.width + x // span
                prolong = np.eye(level.x.size)[parents.ravel()]
                diagonal = np.diag(prolong.T @ matrix @ prolong)
                np.testing.assert_allclose(
                    level.inverse.numpy(), 1.0 / diagonal, rtol=2e-14, atol=0.0
                )
        _assert_balanced(model)


def test_pressure_option_is_explicit_in_checkpoint_and_derivative_contracts(device):
    options = basin(11, 7, device=device)
    model = raster(**options, implicit_gravity=True)
    default = raster(**options)
    assert "implicit_gravity" not in default.numerical_configuration()
    assert model.numerical_configuration()["implicit_gravity"]
    with pytest.raises(ValueError, match="configuration"):
        default.restore_state(state=model.capture_state())
    with pytest.raises(ValueError, match="semi-implicit"):
        HydraulicLinearization(model, [])
    with pytest.raises(ValueError, match="dense"):
        model.configure_execution(mode="tiles")
    with pytest.raises(ValueError, match="uniform square"):
        raster(**options, implicit_gravity=True, execution_mode="tiles")


def test_full_swe_standing_wave_refinement(device):
    # Linearized shallow water about one metre at rest. At this amplitude
    # the nonlinear correction is smaller than the discretization error.
    amplitude = 1.0e-5
    c = np.sqrt(9.81)
    duration = 12.0
    phase = np.pi * c * duration / 128.0
    errors = []
    for n in (32, 64, 128):
        x = np.pi * (np.arange(n) + 0.5) / n
        depth = (1.0 + amplitude * np.cos(x))[None, :]
        model = raster(
            depth=depth,
            bed=np.zeros_like(depth),
            dx=128.0 / n,
            rough=0.0,
            device=device,
            implicit_gravity=True,
        )
        result = _loop(model, duration)
        assert result["pressure_steps"] == result["steps"]
        h = 1.0 + amplitude * np.cos(x) * np.cos(phase)
        hu = amplitude * c * np.sin(x) * np.sin(phase)
        errors.append(
            [
                np.sqrt(np.mean((model.get_water_depth() - h) ** 2)) / amplitude,
                np.sqrt(np.mean((model.get_momentum()[0] - hu) ** 2)) / (amplitude * c),
            ]
        )
        _assert_balanced(model)
    assert np.all(np.asarray(errors[1:]) < 0.3 * np.asarray(errors[:-1]))
    assert max(errors[-1]) < 2.0e-4


def test_pressure_trial_rejection_does_not_double_pump_transfer(device):
    pump = {
        "type": "pump",
        "id": "lift",
        "inlet_row": 0,
        "inlet_col": 0,
        "outlet_row": 0,
        "outlet_col": 2,
        "on_depth_m": 0.5,
        "off_depth_m": 0.2,
        "capacity_m3_s": 0.02,
        "max_head_m": 4.0,
    }
    model = create_overland_solver(
        ny=1,
        nx=3,
        dx=1.0,
        dy=1.0,
        active_mask=np.array([[True, False, True]]),
        bed_elevation=0.0,
        structures=[pump],
        device=device,
        implicit_gravity=True,
    )
    model.set_water_depth(depth=np.array([[1.0, 0.0, 0.0]]))
    stats = _loop(model, 2.0)
    assert (
        stats["rejected_cfl_trials"] > 0 and stats["pressure_steps"] == stats["steps"]
    )
    (row,) = model.get_structure_diagnostics()
    assert row["net_volume_m3"] == pytest.approx(0.04, abs=1.0e-13)
    np.testing.assert_allclose(
        model.get_water_depth(), [[0.96, 0.0, 0.04]], atol=1.0e-13
    )
    _assert_balanced(model)


def test_cuda_replay_matches_uncaptured_pressure_and_cpu(device):
    import warp as wp

    with wp.ScopedDevice(device):
        if not wp.get_device(device).is_cuda or not wp.is_conditional_graph_supported():
            pytest.skip("Requires a CUDA device with conditional graphs")
    states = []
    for target, graph in (("cpu", False), (device, False), (device, True)):
        model = raster(**basin(65, 33, device=target), implicit_gravity=True)
        for _ in range(2):
            stats = model.run_device_loop(duration=3.0, use_cuda_graph=graph)
            assert stats["cuda_graph"] == graph and stats["pressure_steps"] > 0
        _assert_balanced(model)
        states.append(model.get_conservative_state())
    np.testing.assert_allclose(states[1], states[0], rtol=1.0e-7, atol=1.0e-9)
    np.testing.assert_array_equal(states[2], states[1])
