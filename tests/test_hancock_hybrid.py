"""Device-only schedule changes must preserve the original Hancock transaction."""

import numpy as np
import pytest
import warp as wp

from floodwarp.fv2_solver import HancockSolver
from validation.hancock_channel import channel, fingerprint


DEVICES = ("cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable",
)))


@pytest.mark.parametrize("device", DEVICES)
def test_channel_wakes_for_rain_and_releases_after_dense_fallback(device):
    dense, river = channel(nx=69, ny=30, mode="dense", device=device)
    hybrid, _ = channel(nx=69, ny=30, mode="hybrid", device=device)
    # The first call crosses rainfall onset in the captured device loop.
    for end in (120., 210., 240., 330., 480.):
        for s in (dense, hybrid):
            s.run_device_loop(duration=end - s.time)
        assert fingerprint(dense) == fingerprint(hybrid)
        report = hybrid.execution_diagnostics()
        assert report["dense_fallback"] == (end == 240.)
        plain = hybrid.get_water_depth()[~river]
        if end == 120.:
            assert 0.0 < plain.min() <= plain.max() < hybrid.dry_depth
            assert report["full_cells"] < report["film_or_dry_cells"]
        elif end == 240.:
            assert plain.min() > hybrid.dry_depth
            assert report["full_cells"] == river.size
            hybrid.restore_state(state=dense.capture_state())
        else:
            assert plain.max() == 0.
            assert report["evaluated_cells"] < river.size
    water = hybrid.cumulative_accounting()
    assert water["boundary_inflow"] > 0 and water["boundary_outflow"] > 0
    assert abs(water["residual"]) < 1.e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("graded", [False, True])
def test_contact_pressure_and_film_transport_at_mask_and_run_edges(device, graded):
    ny, nx = 19, 117
    rng = np.random.default_rng(87)
    z = rng.uniform(-0.00002, 0.00002, (ny, nx))
    active = np.ones_like(z, dtype=bool)
    active[5:9, 11:14] = False
    h = rng.uniform(0, 1.e-4, z.shape)
    h[::3, ::2] = 0.
    # Wet and dry owners on either side of a run or tile boundary.
    h[3, 31] = 0.025
    h[8, 64] = 0.04
    h[13, 39:42] = [1.e-4, np.nextafter(1.e-4, np.inf), 0.]
    args = dict(nx=nx, ny=ny, dx=2., dy=1.25, manning_n=0.04, bed_elevation=z,
                active_mask=active, device=device, maximum_dt=0.125, cfl_policy="directional")
    if graded:
        args.update(dx=np.linspace(1.5, 2.5, nx), dy=np.linspace(1., 1.5, ny))
    dense = HancockSolver(**args, compact_step=False)
    hybrid = HancockSolver(**args, execution_mode="hybrid")
    for s in (dense, hybrid):
        s.set_water_depth(depth=h)
        s.run_device_loop(duration=0.5)
    assert fingerprint(dense) == fingerprint(hybrid)
    assert hybrid.execution_diagnostics()["film_runs"] > 0
    assert np.max(np.abs(hybrid.get_cumulative_face_volumes()["qx"][-1])) > 0.
    # Remove the original water, then introduce a remote film on the last
    # partial run. Move between dry, fully absorbed and partially wet states.
    for s in (dense, hybrid):
        s.set_source_rates(infil=1.)
        s.run_device_loop(duration=0.5)
        rain = np.zeros_like(h)
        rain[1, -1] = 2.e-5
        s.set_source_rates(rain=rain)
        s.run_device_loop(duration=0.5)
        assert s.get_water_depth()[1, -1] == 0.
        s.set_source_rates(rain=rain, infil=0.)
        s.run_device_loop(duration=0.5)
    assert fingerprint(dense) == fingerprint(hybrid)
    assert 0. < hybrid.get_water_depth()[1, -2] < hybrid.dry_depth


def test_hybrid_cannot_silently_change_the_numerical_configuration():
    args = dict(nx=16, ny=8, dx=1., dy=1., bed_elevation=0., manning_n=0.03,
                active_mask=np.ones((8, 16)), execution_mode="hybrid")
    for incompatible in (dict(compact_step=False), dict(limiter="mc"), dict(flux_precision="fp32_wet")):
        with pytest.raises(ValueError, match="compact adaptive Hancock"):
            HancockSolver(**args, **incompatible)
    with pytest.raises(ValueError, match="dense_fraction"):
        HancockSolver(**args, dense_fraction=0.)
