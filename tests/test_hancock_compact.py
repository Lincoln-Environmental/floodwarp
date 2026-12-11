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
        f["active"], solver._donors, solver._donor_count, work[0],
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
def test_compact_step_matches_two_stage_knots_rain_retries_and_restart(device, mode, policy):
    y, x = np.indices((13, 99))
    mask = (y != 7) | (x < 40)
    options = dict(ny=13, nx=99, dx=1.25, dy=2.5, active_mask=mask, bed_elevation=50.0 - 0.002 * x,
                   manning_n=0.035, maximum_dt=1.0, device=device, cfl_policy=policy,
                   execution_mode=mode, manning_precision="fp32_power")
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
