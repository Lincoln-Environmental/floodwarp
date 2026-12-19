"""Accuracy checks for the validation-only, fully wet pressure solve."""

import numpy as np
import pytest
import warp as wp

from validation.warp_gravity import ImplicitBasin


@pytest.fixture
def graph_device(device):
    with wp.ScopedDevice(device):
        if wp.get_device(device).is_cuda and not wp.is_conditional_graph_supported():
            pytest.skip("The gravity experiment requires CUDA conditional graphs")
    return device


def test_still_lake_and_dry_guard(graph_device):
    y, x = np.indices((13, 33))
    bed = (x + y) / 64.0
    depth = 1.0 - bed
    model = ImplicitBasin(depth=depth, bed=bed, dx=2.0, dt=4.0, rough=0.03, device=graph_device)
    final, _, iterations, _ = model.run(depth, 4)
    assert iterations == 0
    np.testing.assert_array_equal(final, depth)
    depth[1, 3] = 0.0
    with pytest.raises(ValueError, match="fully wet"):
        model.run(depth, 1)


def test_small_standing_wave_matches_discrete_midpoint_solution(graph_device):
    ny, nx = 17, 33
    dx, dt, steps = 2.0, 2.0, 5
    y, x = np.indices((ny, nx))
    mode = np.cos(np.pi * (x + 0.5) / nx) * np.cos(np.pi * (y + 0.5) / ny)
    depth = 1.0 + 1.0e-5 * mode
    # Linearized, constant-depth Neumann eigenmode on the staggered grid.
    frequency = 2.0 * np.sqrt(9.80665 * (np.sin(np.pi / (2 * nx)) ** 2 + np.sin(np.pi / (2 * ny)) ** 2)) / dx
    phase = 2.0 * np.arctan(0.5 * dt * frequency)
    expected = 1.0 + (depth - 1.0) * np.cos(steps * phase)
    results = []
    for use_mg in (True, False):
        model = ImplicitBasin(
            depth=depth,
            bed=np.zeros_like(depth),
            dx=dx,
            dt=dt,
            rough=0.0,
            device=graph_device,
            multigrid=use_mg,
        )
        final, _, _, fraction = model.run(depth, steps)
        assert fraction <= 1.01
        np.testing.assert_allclose(final, expected, rtol=0.0, atol=3.0e-10)
        assert abs((final - depth).sum()) < 1.0e-11
        results.append(final)
    np.testing.assert_allclose(*results, rtol=0.0, atol=3.0e-11)
