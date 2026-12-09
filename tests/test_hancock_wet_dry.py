"""Analytical wet/dry face, routed contact and CUDA replay tests."""

import numpy as np
import pytest
import warp as wp

from floodwarp.fv2_kernels import primitive_contact
from floodwarp.solver_factory import create_overland_solver


@wp.kernel
def face_fluxes(left: wp.array(dtype=wp.vec3d), right: wp.array(dtype=wp.vec3d),
                dry: wp.float64, continuous: int, result: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    a, b = left[i], right[i]
    flux = primitive_contact(a, b, wp.float64(9.81), dry, 1, continuous)
    result[i] = wp.vec3d(flux[0], flux[1], flux[2])


def evaluate_flux(*, left, right, dry, continuous):
    states = [wp.array(data=group, dtype=wp.vec3d, device="cpu") for group in (left, right)]
    result = wp.empty(shape=len(left), dtype=wp.vec3d, device="cpu")
    wp.launch(kernel=face_fluxes, dim=len(left),
              inputs=[*states, dry, int(continuous), result], device="cpu")
    return result.numpy()


def test_contact_flux_is_continuous_through_numerical_dry_threshold():
    dry, epsilon = 1.e-4, 1.e-11
    options = dict(left=[(.03, .1, -.02)]*3,
                   right=[(dry-epsilon, .2, .1), (dry+epsilon, .2, .1), (0., .2, .1)], dry=dry)
    historical = evaluate_flux(**options, continuous=False)
    corrected = evaluate_flux(**options, continuous=True)
    assert abs(historical[0, 0]-historical[1, 0]) > 1.e-3
    np.testing.assert_allclose(corrected[0], corrected[1], atol=1.e-9, rtol=0.)
    assert corrected[2, 0] > 0.  # Inundation of the right dry bed.
    shock = dict(left=[(.6, 1.4, .3)], right=[(.13, -.8, -.4)], dry=dry)
    np.testing.assert_array_equal(evaluate_flux(**shock, continuous=True),
                                  evaluate_flux(**shock, continuous=False))


def test_transport_tends_to_zero_with_positive_film():
    depths = np.array([1.e-6, 1.e-8, 1.e-10])
    left = [(h, .5, -.2) for h in depths]
    right = [(h/2., -.1, .3) for h in depths]
    flux = evaluate_flux(left=left, right=right, dry=1.e-4, continuous=True)
    assert np.all(np.linalg.norm(flux, axis=1) < depths)


def make_surface(*, bed, depth, device, carried=False, scheme="continuous"):
    height, width = bed.shape
    solver = create_overland_solver(ny=height, nx=width, dx=1., dy=1.,
        bed_elevation=bed, manning_n=.03, active_mask=np.ones_like(bed, dtype=bool), device=device,
        solver_method="fv1_hancock", explicit_minimum_dt=0., explicit_maximum_dt=.01,
        compensated_water=True, wet_dry_formulation=scheme, routed_contact_infiltration=carried)
    solver.set_water_depth(depth=depth)
    return solver


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_lake_at_rest_across_shoreline_with_positive_films(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    level = .08
    bed = np.tile(np.array([.06, .0797, .07985, .07995, .081, .1]), (5, 1))
    depth = np.maximum(level-bed, 0.)
    solver = make_surface(bed=bed, depth=depth, device=device)
    receipt = solver.run_device_loop(duration=.2)
    assert receipt["steps"] > 1
    if device.startswith("cuda"):
        with wp.ScopedDevice(device=device):
            if wp.is_conditional_graph_supported():
                assert receipt["graph_capture_seconds"] > 0.
                assert solver.last_cuda_graph
    np.testing.assert_allclose(solver.get_water_depth(), depth, atol=4e-17, rtol=0.)
    np.testing.assert_allclose(solver.get_conservative_state()[..., 1:], 0., atol=4e-17)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_routed_infiltration_can_take_water_first_delivered_by_a_face(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    bed = np.zeros((4, 6))
    depth = bed.copy()
    depth[:, :3] = .05
    dt = .001
    baseline = make_surface(bed=bed, depth=depth, device=device)
    baseline.step(fixed_dt=dt)
    supplied = baseline.get_water_depth()
    sink = np.zeros_like(depth)
    sink[:, 3] = supplied[:, 3]/dt
    historical = make_surface(bed=bed, depth=depth, device=device)
    corrected = make_surface(bed=bed, depth=depth, device=device, carried=True)
    for solver in (historical, corrected):
        solver.set_source_rates(rain=0., infil=sink)
        solver.step(fixed_dt=dt)
    assert np.all(historical.get_water_depth()[:, 3] > 0.)
    np.testing.assert_allclose(corrected.get_water_depth()[:, 3], 0., atol=1.e-16)
    state = corrected.capture_state()["arrays"]
    assert corrected.get_water_depth().min() >= 0.
    np.testing.assert_allclose(corrected.get_water_depth().sum()+state["soil"].sum(), depth.sum(), atol=1.e-15)
