"""Closed-form settling and finite-bed exhaustion for the native package."""

import numpy as np
import pytest

from floodwarp.sediment import SedimentTransportSolver
from floodwarp.transport import FlowInterval, StructuredGrid3D


@pytest.mark.parametrize("backend", ["numpy", "warp"])
def test_settling_exact_exponential_and_finite_bed_exhaustion(backend):
    grid = StructuredGrid3D(3, 1, 1, x_faces=[0.0, 1.0, 2.0, 3.0])
    settling = SedimentTransportSolver(
        grid,
        backend=backend,
        device="cpu",
        settling_velocity=0.02,
        maximum_time_step=0.3,
    )
    water = np.array([[[0.4, 0.8, 2.0]]])
    concentration = np.array([[[1.0, 2.0, 0.5]]])
    settling.reset(concentration, water_volume=water, bed_inventory=0.1)
    report = settling.advance(FlowInterval(0.0, 3.0, water, water, 0.0, 0.0, 0.0))
    exact = concentration * np.exp(-0.02 * 3.0 / water)
    np.testing.assert_allclose(
        settling.snapshot()["concentration"], exact, rtol=2.0e-14
    )
    np.testing.assert_allclose(
        settling.snapshot()["bed_mass"],
        0.1 + water * (concentration - exact),
        rtol=2.0e-14,
    )
    assert abs(report.budget.mass_error) < 1.0e-14

    eroding = SedimentTransportSolver(
        grid,
        settling_velocity=np.array([[[0.0, 0.1, 0.2]]]),
        erosion_coefficient=np.array([[[0.1, 1.0, 0.2]]]),
        critical_shear_stress=1.0,
        backend=backend,
        device="cpu",
    )
    eroding.reset(
        [[[1.0, 0.2, 0.5]]], water_volume=1.0, bed_inventory=[[[0.5, 0.3, 0.5]]]
    )
    report = eroding.advance(
        FlowInterval(0.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0), bed_shear_stress=2.0
    )
    state = eroding.snapshot()
    np.testing.assert_allclose(
        state["suspended_mass"], [[[1.2, 0.5, 1.0 - 0.5 * np.exp(-0.4)]]], rtol=2.0e-14
    )
    np.testing.assert_allclose(
        state["suspended_mass"] + state["bed_mass"], [[[1.5, 0.5, 1.0]]], rtol=2.0e-14
    )
    assert state["bed_mass"][0, 0, 1] == 0.0
    exhaustion_time = np.log1p(0.1 * 0.3 / (1.0 - 0.1 * 0.5)) / 0.1
    eroded = exhaustion_time + 0.1 * 0.5 * (2.0 - exhaustion_time)
    np.testing.assert_allclose(state["eroded_mass"][0, 0, 1], eroded, rtol=2.0e-14)
    assert abs(report.budget.mass_error) < 1.0e-14
