"""Device work scheduling must preserve the full Hancock transaction."""

import numpy as np
import pytest
import warp as wp

from floodwarp import fv2_kernels as k
from floodwarp.fv2_solver import HancockSolver


DEVICES = ("cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable",
)))


@pytest.mark.parametrize("device", DEVICES)
def test_limited_neighbours_share_one_flux_even_when_the_donor_list_wraps(device):
    # Every active cell owns at least one positive discharge. The x faces
    # include pressure-only ties and reverse flow. The inactive hole has
    # an apparent outflow, but cannot limit a prescribed ghost inflow.
    ny, nx = 87, 101
    rng = np.random.default_rng(487)
    mask = np.ones((ny, nx), dtype=bool)
    mask[40, 20] = False
    solver = HancockSolver(ny=ny, nx=nx, dx=2.0, dy=3.0, active_mask=mask,
                           bed_elevation=0.0, manning_n=0.02, device=device)
    solver.set_water_depth(depth=0.01)
    f = solver._fields
    x = rng.normal(size=(ny, nx + 1, 3))
    x[:, ::3, 0] = 0.0
    y = rng.normal(size=(ny + 1, nx, 3))
    y[..., 0] = 1.0
    raw = [wp.array(a.reshape(-1, 3), dtype=wp.vec3d, device=device) for a in (x, y)]
    limited = [wp.clone(a) for a in raw]
    ctrl = np.zeros(solver.ctrl.size)
    ctrl[2] = ctrl[17] = 1.0
    solver.ctrl.assign(ctrl)
    assert solver._donors.ptr == solver._inverse.ptr
    work = solver._work_indices
    wp.launch(k.donor_budget, dim=nx * ny, device=device, inputs=[
        solver.q, f["theta"], *raw, solver.ctrl, nx, solver.dx, solver.dy,
        f["active"], solver._donors, solver._donor_count, solver._metrics, work[0],
    ])
    assert int(solver._donor_count.numpy()[0]) == mask.sum() > 8192
    wp.launch(k.limit_donors, dim=8192, device=device, inputs=[
        *limited, f["theta"], solver._donors, solver._donor_count, nx, 8192,
    ])
    for axis, face in enumerate(raw):
        wp.launch(k.limit_faces, dim=face.size, device=device, inputs=[
            face, f["theta"], f["active"], nx, ny, axis, work[axis + 1],
        ])
        np.testing.assert_array_equal(limited[axis].numpy(), face.numpy())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,policy", [("dense", "legacy"), ("tiles", "directional"),
                                         ("sparse", "legacy"), ("dynamic", "legacy")])
@pytest.mark.parametrize("graded", [False, True])
def test_compact_step_matches_two_stage_knots_rain_retries_and_restart(device, mode, policy, graded):
    y, x = np.indices((13, 99))
    mask = (y != 7) | (x < 40)
    options = dict(ny=13, nx=99, dx=1.25, dy=2.5, active_mask=mask, bed_elevation=50.0 - 0.002 * x,
                   manning_n=0.035, maximum_dt=1.0, device=device, cfl_policy=policy,
                   execution_mode=mode, manning_precision="fp32_power")
    if graded:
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
        np.testing.assert_array_equal(reference.predictor_fallback_cells(), candidate.predictor_fallback_cells())
        if end == 1.2:
            candidate.restore_state(state=old)
    assert abs(candidate.cumulative_accounting()["residual"]) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ("sparse", "tiles"))
def test_split_faces_match_dense_on_masked_rain_front(device, mode):
    # Deliberately cross tile edges, an active-mask hole and a stage boundary.
    # Force several passes through the device work list even on a large GPU.
    ny, nx = 67, 161
    y, x = np.indices((ny, nx))
    mask = ~((x >= 32) & (x < 44) & (y >= 15) & (y < 33))
    depth = np.where((x < 39) & (y < 28), 0.65, 0.0)
    options = dict(nx=nx, ny=ny, dx=1.25, dy=2.5, bed_elevation=1.0 - 0.002*x,
                   active_mask=mask, manning_n=0.035, maximum_dt=0.75,
                   cfl_policy="directional", manning_precision="fp32_power", device=device)
    reference = HancockSolver(**options, compact_step=False)
    candidate = HancockSolver(**options, execution_mode=mode)
    if mode == "tiles":
        for grid in candidate._tiles.grids:
            grid.stride = 256
    expected_count = 2 * (nx + ny) + 2 * (12 + 18)
    assert candidate.execution_diagnostics()["boundary_indices"] == expected_count
    bx = np.zeros((ny, nx + 1), dtype=np.int32)
    bx[8:12, 0] = 3
    by = np.zeros((ny + 1, nx), dtype=np.int32)
    by[0, :30] = 2
    for s in (reference, candidate):
        s.set_water_depth(depth=depth)
        s.set_momentum(hu=depth * 0.12, hv=depth * -0.08)
        s.set_boundary_type_qx(boundary_type=bx)
        s.set_boundary_type_qy(boundary_type=by)
        s.set_stage_series(axis="x", series=([0.0, 0.48, 2.0], [1.7, 1.85, 1.6]))
        s.set_exponential_infiltration(f0=1.0e-5, fd=0.01, conductivity=2.0e-6)
    for pos in (139, 89, 29):
        for s in (reference, candidate):
            s.set_source_rates(rain=np.where((x == pos) & (y > 50), 3e-5, 0.0))
            s.run_device_loop(duration=0.5)
        a, b = reference.capture_state(), candidate.capture_state()
        np.testing.assert_array_equal(a["control"], b["control"])
        for name, values in a["arrays"].items():
            np.testing.assert_array_equal(values, b["arrays"][name], err_msg=name)
        np.testing.assert_array_equal(reference.predictor_fallback_cells(), candidate.predictor_fallback_cells())
    report = candidate.execution_diagnostics()
    if mode == "tiles":
        assert 2 < report["work_tiles"] < report["total_tiles"]
    else:
        assert report["scheduled_indices"][0] == mask.sum()
    assert abs(candidate.cumulative_accounting()["residual"]) < 1e-9


def test_fragmented_mask_keeps_general_face_solver_without_perimeter_storage():
    y, x = np.indices((70, 73))
    mask = (x + y) % 2 == 0
    s = HancockSolver(nx=73, ny=70, dx=2.0, dy=2.0, active_mask=mask, device="cpu",
                      bed_elevation=0.0, manning_n=0.035, maximum_dt=0.125)
    assert s.execution_diagnostics()["boundary_indices"] == 0
    s.set_water_depth(depth=0.25)
    s.run_device_loop(duration=0.5)
    np.testing.assert_array_equal(s.get_water_depth(), 0.25 * mask)
    assert s.cumulative_accounting()["residual"] == 0.0
