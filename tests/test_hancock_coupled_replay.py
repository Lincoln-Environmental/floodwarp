"""Conservative split sources and predictor restoration in Hancock interval replay."""
import numpy as np
import pytest
import warp as wp

from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.solver_factory import create_overland_solver


def make_surface(*, device, bed, depth, maximum_dt):
    """Build a compensated Hancock surface with open east and north faces."""
    terrain = terrain_from_array(elevation=bed, dx=10., dy=10., row_order="south_to_north", vertical_datum="local")
    solver = create_overland_solver(ny=bed.shape[0], nx=bed.shape[1], dx=10., dy=10., bed_elevation=bed,
        manning_n=.03, active_mask=terrain.active, device=device, explicit_maximum_dt=maximum_dt,
        explicit_minimum_dt=0., compensated_water=True, align_step_clock=True)
    bx, by = boundary_faces(terrain=terrain)
    bx[:, -1] = 2
    by[-1, :] = 2
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_water_depth(depth=depth)
    return solver


@pytest.mark.parametrize("device", ("cpu","cuda:0"))
def test_hancock_replay_preserves_cell_water_and_cfl(device, tmp_path):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    y, x = np.indices((7,9))
    bed = .01*(8-x)
    depth = np.where(x < 5, .2, .001)
    solver = make_surface(device=device,bed=bed,depth=depth,maximum_dt=4.)
    solver.set_source_rates(rain=np.where(y%2, .00001, 0.), infil=np.where(x%2, .00002, 0.))
    workspace, _ = solver.capture_interval_state()
    checkpoint = tmp_path/'entry.npz'
    solver.save_checkpoint(path=checkpoint)
    solver.run_device_loop(duration=12.)
    first = solver.capture_state()
    solver.restore_interval_state(workspace=workspace)
    assert solver._fields['fv2_cfl_predictor'].numpy()[0] == 0.
    solver.run_device_loop(duration=12.)
    resumed = make_surface(device=device,bed=bed,depth=depth,maximum_dt=4.)
    resumed.load_checkpoint(path=checkpoint)
    resumed.run_device_loop(duration=12.)
    for model in (solver,resumed):
        fields = model.capture_state()['arrays']
        for name in ('q','soil','rain_sum','volume_x','volume_y','inflow','outflow','water_remainder','fv2_cfl_predictor'):
            np.testing.assert_array_equal(fields[name], first['arrays'][name], err_msg=name)
    volumes = solver.get_cumulative_face_volumes()
    changes = solver.get_water_depth()-depth + (fields['soil']-fields['rain_sum']).reshape(depth.shape)
    np.testing.assert_allclose(changes*100.+np.diff(volumes['qx'],axis=1)+np.diff(volumes['qy'],axis=0),0.,atol=2.e-13)
    assert fields['outflow'].sum() > 0.
    assert np.any(fields['water_remainder'])


def test_hancock_accumulates_sub_ulp_half_sources():
    """The two Hancock source half steps must recover water below one stored depth ulp."""
    shape = (4,4)
    rate = float(2.**-54)
    model = create_overland_solver(ny=shape[0], nx=shape[1], dx=10., dy=10.,
        bed_elevation=0., manning_n=.03, active_mask=np.ones(shape,dtype=bool), device="cpu",
        explicit_minimum_dt=0., explicit_maximum_dt=1., compensated_water=True)
    model.set_water_depth(depth=1.)
    model.set_source_rates(rain=rate)
    model.run_device_loop(duration=16.)
    np.testing.assert_array_equal(model.get_water_depth(), 1.+16.*rate)
