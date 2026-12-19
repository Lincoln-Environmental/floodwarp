"""Conservation, switching and replays for explicitly subcycled wet fronts."""

import numpy as np
import pytest
import warp as wp

from floodwarp.hancock_local import SUBSTEPS, average
from floodwarp.solver_factory import create_overland_solver
from validation.warp_default import raster, weak_dam_depth

LOCAL = {"implicit_gravity": True}


def _loop(model, duration):
    return model.run_device_loop(duration=duration, use_cpu_graph=model.device.is_cpu)


def _pulse(device, *, amplitude=0.08, hu=0.0, local=True):
    y, x = np.indices((39, 97))
    block = (abs(x - 48) <= 2) & (abs(y - 19) <= 2)
    model = raster(
        depth=1.0 + amplitude * block,
        bed=np.zeros_like(x),
        dx=2.0,
        rough=0.0,
        device=device,
        **(LOCAL if local else {}),
    )
    model.set_momentum(hu=hu * block, hv=0.5 * hu * block)
    return model


def _balanced(model):
    assert np.isfinite(model.get_conservative_state()).all()
    assert model.get_water_depth().min() >= 0
    assert abs(model.cumulative_accounting()["residual"]) < 1e-11 * model.initial_volume


def _same_state(a, b):
    left, right = a.capture_state(), b.capture_state()
    assert a.time == b.time
    for key, values in left["arrays"].items():
        np.testing.assert_array_equal(values, right["arrays"][key], err_msg=key)


def test_subcycling_matches_native_momentum_and_conservative_update(
    device, monkeypatch
):
    model = _pulse(device, hu=0.1)
    reference = _pulse(device, hu=0.1, local=False)
    # Read the independent substep result just before the band releases
    # the shared storage back to the pressure solve and the common update.
    subcycled = []
    launch = model._pressure.launch

    def observe(kernel, *args, **kwargs):
        if kernel is average:
            subcycled.append(model._start.numpy().copy())
        launch(kernel, *args, **kwargs)

    monkeypatch.setattr(model._pressure, "launch", observe)
    result = model.run_device_loop(duration=1.0, use_cuda_graph=False)
    assert result["steps"] == result["pressure_steps"] == result["local_steps"] == 1
    assert result["local_substeps"] == SUBSTEPS
    for _ in range(SUBSTEPS):
        reference.step(fixed_dt=1.0 / SUBSTEPS)
    assert reference.time == pytest.approx(1.0)
    actual = model.get_conservative_state()
    expected = reference.get_conservative_state()
    np.testing.assert_allclose(
        actual[17:22, 46:51], expected[17:22, 46:51], atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=0)
    # The committed state comes from the common flux ledger. Compare it
    # with the independent per-substep integration in the band.
    band = model._pressure.local.band
    mask = band.mask.numpy().astype(bool)
    assert mask.sum() == result["local_peak_cells"] < model.q.size / 4
    np.testing.assert_allclose(
        actual.reshape(-1, 3)[mask], subcycled[-1][mask], atol=2e-14, rtol=0
    )
    assert (
        model.execution_diagnostics()["local_workspace_bytes"] <= 2 * model.q.size + 256
    )
    _balanced(model)


def test_releases_smoothed_cells_and_rebuilds_on_graph_replay(device):
    model = _pulse(device, amplitude=0.001)
    first = _loop(model, 1.0)
    second = _loop(model, 1.0)
    assert first["local_steps"] == first["steps"] == 1
    assert second["steps"] == second["pressure_steps"] == 1
    assert second["local_steps"] == second["local_peak_cells"] == 0
    assert not model._pressure.local.band.mask.numpy().any()
    _balanced(model)


def test_host_launches_use_replaced_forcing_after_restart(device):
    # Cached host commands must follow new allocation addresses, even if
    # the new hyetograph has exactly the same length as the original.
    model, clean = [_pulse(device) for _ in range(2)]
    model.set_rainfall_spatial_multiplier(multiplier=1.0)
    model.set_rainfall_hyetograph(times_s=[0, 1, 3], rates_m_s=[0, 0, 0])
    model.run_device_loop(duration=1.5, use_cuda_graph=False)
    model.set_rainfall_hyetograph(times_s=[0, 0.5, 3], rates_m_s=[1e-4, 4e-4, 0])
    clean.set_rainfall_spatial_multiplier(multiplier=1.0)
    clean.set_rainfall_hyetograph(times_s=[0, 0.5, 3], rates_m_s=[1e-4, 4e-4, 0])
    model.restore_state(state=clean.capture_state())
    for solver in (model, clean):
        stats = solver.run_device_loop(duration=1.5, use_cuda_graph=False)
        assert stats["local_steps"] > 0
        assert solver.cumulative_accounting()["rain"] > 0
    _same_state(model, clean)


def test_whole_grid_fallback_can_return_to_a_local_band(device):
    _, x = np.indices((7, 96))
    model = raster(
        depth=1.0 + 0.08 * (x < 48),
        bed=np.zeros_like(x),
        dx=2.0,
        rough=0.0,
        device=device,
        **LOCAL,
    )
    model.set_momentum(hu=2.0 * (x == 47), hv=0.0)
    first = _loop(model, 0.05)
    rest = _loop(model, 0.4)
    assert first["steps"] == 1 and first["pressure_steps"] == 0
    assert rest["local_steps"] > 0
    assert (
        rest["local_peak_cells"]
        <= model.execution_diagnostics()["local_capacity_cells"]
    )
    _balanced(model)


def test_tiny_mask_has_no_local_capacity(device):
    # Bound the list by active cells, even if the storage grid is large.
    active = np.zeros((17, 33), bool)
    active[8, :3] = True
    model = create_overland_solver(
        nx=33,
        ny=17,
        dx=2.0,
        dy=2.0,
        bed_elevation=0.0,
        active_mask=active,
        device=device,
        **LOCAL,
    )
    model.set_water_depth(depth=active.astype(float))
    bx = np.zeros((17, 34), int)
    bx[8, 0] = 2
    model.set_boundary_type_qx(boundary_type=bx)
    assert model.execution_diagnostics()["local_capacity_cells"] == 0
    result = _loop(model, 0.4)
    assert result["local_steps"] == result["pressure_steps"] == 0
    _balanced(model)


@pytest.mark.parametrize("shape", [(1, 97), (95, 3), (15, 99), (39, 65)])
def test_band_mask_matches_clipped_dilation_at_edges(device, shape):
    # A single open boundary face seeds a five-cell halo. This covers
    # corners, a one-cell axis and both complete and clipped stencils.
    ny, nx = shape
    depth = np.ones(shape)
    model = raster(
        depth=depth, bed=np.zeros(shape), dx=2.0, rough=0.0, device=device, **LOCAL
    )
    y, x = np.indices(shape)
    if nx > ny:
        types = np.zeros((ny + 1, nx), int)
        types[0, 0] = types[-1, nx // 2] = 2
        model.set_boundary_type_qy(boundary_type=types)
        seeds = [(0, 0), (ny - 1, nx // 2)]
    else:
        types = np.zeros((ny, nx + 1), int)
        types[-1, -1] = types[ny // 2, 0] = 2
        model.set_boundary_type_qx(boundary_type=types)
        seeds = [(ny - 1, nx - 1), (ny // 2, 0)]
    expected = np.logical_or.reduce(
        [(abs(y - j) <= 5) & (abs(x - i) <= 5) for j, i in seeds]
    )
    report = _loop(model, 0.5)
    band = model._pressure.local.band
    assert report["local_peak_cells"] == int(expected.sum())
    np.testing.assert_array_equal(band.mask.numpy(), expected.ravel())
    _balanced(model)


@pytest.mark.parametrize("transpose", [False, True])
def test_moving_band_tracks_analytic_wet_bed_shock(device, transpose):
    _y, x = np.indices((5, 256))
    depth = 1.0 + 0.08 * (x < 128)
    if transpose:
        depth = depth.T
    model = raster(
        depth=depth, bed=np.zeros_like(depth), dx=2.0, rough=0.0, device=device, **LOCAL
    )
    first = _loop(model, 1.0)
    mask = model._pressure.local.band.mask.numpy().copy()
    rest = _loop(model, 19.0)
    assert first["local_peak_cells"] < rest["local_peak_cells"]
    assert rest["local_steps"] == rest["steps"] < 25
    assert rest["pressure_retries"] == 0
    assert np.any(mask != model._pressure.local.band.mask.numpy())
    exact = weak_dam_depth((x + 0.5 - 128) * 2.0, dx=2.0, time=20.0)
    actual = model.get_water_depth()
    if transpose:
        actual = actual.T
    assert np.mean((actual - exact) ** 2) ** 0.5 < 0.0015
    _balanced(model)


def test_shared_interface_volume_rain_infiltration_and_restart(device, tmp_path):
    def build():
        y, x = np.indices((41, 99))
        bed = 0.02 * np.cos(x / 7.0)
        depth = 1.0 - bed + 0.08 * ((abs(x - 48) < 3) & (abs(y - 20) < 3))
        m = raster(depth=depth, bed=bed, dx=2.0, rough=0.03, device=device, **LOCAL)
        m.set_momentum(
            hu=0.07 * np.sin(np.pi * (x + 0.5) / 99),
            hv=0.04 * np.sin(np.pi * (y + 0.5) / 41),
        )
        m.set_rainfall_hyetograph(times_s=[0.0, 0.6, 5.0], rates_m_s=[1e-5, 2e-5, 0.0])
        m.set_exponential_infiltration(f0=3e-6, fd=0.001, conductivity=5e-7)
        return m

    model = build()
    receipt = model.step_with_device_receipt(fixed_dt=1.0).to_host()
    assert model.time == pytest.approx(0.6)
    mask = model._pressure.local.band.mask.numpy().reshape(41, 99).astype(bool)
    # Both orientations have actual flow crossing the implicit interface.
    for axis, volumes in ((1, receipt.qx_volume), (0, receipt.qy_volume)):
        boundary = np.diff(mask, axis=axis, prepend=False, append=False)
        assert np.max(np.abs(volumes[boundary])) > 0.01
    residual = 4.0 * (receipt.water_depth_end - receipt.water_depth_start)
    residual += np.diff(receipt.qx_volume, axis=1) + np.diff(receipt.qy_volume, axis=0)
    residual -= 4.0 * (receipt.injection_depth - receipt.extraction_depth)
    np.testing.assert_allclose(residual, 0.0, atol=4e-15, rtol=0)
    path = tmp_path / "local.npz"
    model.save_checkpoint(path=path)
    restart = build()
    restart.load_checkpoint(path=path)
    for m in (model, restart):
        stats = _loop(m, 2.0)
        assert stats["local_steps"] > 0
        _balanced(m)
    _same_state(model, restart)


def test_explicit_substep_rejection_does_not_post_sources_twice(device):
    model, clean = [_pulse(device, hu=0.2) for _ in range(2)]
    for m in (model, clean):
        m.set_source_rates(rain=2e-5, infil=1e-5)
    # 1.2 s is below the macro Courant bound but exceeds ten native
    # substep bounds. The retry must discard local state and flux sums.
    receipt = model.step_with_receipt(fixed_dt=1.2)
    assert receipt.native_rejected_trials == 1
    assert 1.0 < model.time < 1.2
    clean.step(fixed_dt=model.time)
    _same_state(model, clean)
    _balanced(model)


@pytest.mark.parametrize("cause", ["dry", "stage", "fast", "wide"])
def test_unsafe_or_oversize_band_is_native_explicit(device, cause):
    _y, x = np.indices((7, 96))
    h = 1.0 + 0.08 * (x < 48)
    if cause == "dry":
        h[:, 48:] = 0.0
    elif cause == "wide":
        h = 1.0 + 0.08 * (x % 2)
    models = []
    for options in ({}, LOCAL):
        model = raster(
            depth=h, bed=np.zeros_like(h), dx=2.0, rough=0.0, device=device, **options
        )
        if cause == "stage":
            bx = np.zeros((7, 97), dtype=int)
            bx[:, 0] = 3
            model.set_boundary_type_qx(boundary_type=bx)
            model.set_stage_series(
                axis="x", series=([0.0, 0.05, 0.2], [1.08, 1.09, 1.08])
            )
        elif cause == "fast":
            model.set_momentum(hu=2.0 * (x == 47), hv=0.0)
        result = _loop(model, 0.05 if cause == "fast" else 0.1)
        models.append(model)
    assert result["local_steps"] == result["pressure_steps"] == 0
    _same_state(*models)


def test_masked_walls_and_free_edge_preserve_still_water(device):
    y, x = np.indices((25, 133))
    active = (x != 5) | (y < 4)
    bed = 1e5 + (x + y) / 512
    depth = np.where(active, 1e5 + 1.0 - bed, 0.0)
    model = create_overland_solver(
        nx=133,
        ny=25,
        dx=2.0,
        dy=2.0,
        bed_elevation=bed,
        active_mask=active,
        device=device,
        **LOCAL,
    )
    model.set_water_depth(depth=depth)
    bx = np.zeros((25, 134), int)
    bx[:, 0] = 2
    model.set_boundary_type_qx(boundary_type=bx)
    result = _loop(model, 4.0)
    assert result["steps"] == result["local_steps"] > 0
    np.testing.assert_allclose(model.get_water_depth(), depth, atol=2e-14, rtol=0)
    np.testing.assert_allclose(model.get_momentum(), 0.0, atol=5e-14)
    _balanced(model)


def test_local_is_implicit_default_and_checkpoint_distinct(device):
    opts = {"nx": 8, "ny": 3, "dx": 2.0, "dy": 2.0, "device": device}
    opts["active_mask"] = np.ones((3, 8), bool)
    with pytest.raises(ValueError, match="requires implicit_gravity"):
        create_overland_solver(**opts, local_switching=True)
    with pytest.raises(ValueError, match="boolean"):
        create_overland_solver(**opts, implicit_gravity=True, local_switching=1)
    local = create_overland_solver(**opts, **LOCAL)
    whole = create_overland_solver(**opts, **LOCAL, local_switching=False)
    original = create_overland_solver(**opts, **LOCAL, local_switching=True)
    local.restore_state(state=original.capture_state())
    assert create_overland_solver(**opts)._pressure is None
    assert local.numerical_configuration()["local_switching"]
    assert "local_switching" not in whole.numerical_configuration()
    with pytest.raises(ValueError, match="configuration"):
        whole.restore_state(state=local.capture_state())


def test_graph_matches_uncaptured_local_subcycling(device):
    if wp.get_device(device).is_cuda:
        with wp.ScopedDevice(device):
            if not wp.is_conditional_graph_supported():
                pytest.skip("CUDA conditional graphs unavailable")
    states = []
    for graph in (False, True):
        model = _pulse(device, hu=0.1)
        for _ in range(2):
            report = model.run_device_loop(
                duration=1.0,
                use_cuda_graph=graph and model.device.is_cuda,
                use_cpu_graph=graph and model.device.is_cpu,
            )
            assert report["local_steps"] > 0
        states.append(model.get_conservative_state())
    np.testing.assert_array_equal(*states)
    if wp.get_device(device).is_cuda:
        cpu = _pulse("cpu", hu=0.1)
        for _ in range(2):
            _loop(cpu, 1.0)
        np.testing.assert_allclose(
            states[0], cpu.get_conservative_state(), atol=1.0e-9, rtol=1.0e-7
        )
