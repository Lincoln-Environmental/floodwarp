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
    reference = storm("cpu", timestep_predictor=predictor)
    direct = storm("rust:cpu", threads=4, execution_mode="compact", timestep_predictor=predictor)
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
        solver.restore_device_state(state=initial)
        assert solver.steps == 0 and solver.time == 0.
    resumed = storm("rust:cpu", threads=1, execution_mode="dense", timestep_predictor=predictor)
    with resumed.solver:
        load_checkpoint(model=resumed, path=tmp_path/"middle.npz")
        advance(model=resumed, end_time=.7)
        np.testing.assert_array_equal(resumed.solver.get_conservative_state(), endpoint)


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
