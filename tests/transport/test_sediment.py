"""Analytical settling, infiltration and bed exchange."""

from __future__ import annotations

import numpy as np
import pytest
from floodwarp.sediment import SedimentTransportSolver, advance_floodwarp_sediment_step
from floodwarp.transport import FlowInterval, StructuredGrid3D


@pytest.fixture
def native_classes():
    from floodwarp import FullSWESolver
    from floodwarp.fv2_solver import FV2Solver

    return {"fv1": FullSWESolver, "fv2": FV2Solver}


def _pair(factory, *, settling_velocity=0.0, erosion_coefficient=0.0):
    hydraulics = factory(
        nx=1,
        ny=1,
        dx=2.0,
        dy=3.0,
        bed_elevation=0.0,
        manning_n=0.025,
        active_mask=np.ones((1, 1), dtype=bool),
        device="cpu",
        maximum_dt=0.1,
    )
    hydraulics.set_water_depth(depth=0.2)
    grid = StructuredGrid3D(1, 1, 1, x_faces=[0.0, 2.0], y_faces=[0.0, 3.0])
    sediment = SedimentTransportSolver(
        grid,
        settling_velocity=settling_velocity,
        erosion_coefficient=erosion_coefficient,
        critical_shear_stress=0.1,
        backend="warp",
        device="cpu",
    )
    sediment.reset(2.0, water_volume=hydraulics.get_water_depth()[None, ...] * 6.0, bed_inventory=0.1)
    return hydraulics, sediment


def test_actual_infiltration_retains_sediment_through_dry_and_rewet(native_classes):
    method = 'fv2'
    hydraulic, sediment = _pair(native_classes[method])
    initial = sediment.last_budget.initial_mass
    hydraulic.set_source_rates(rain=0.0, infil=100.0)
    drained = advance_floodwarp_sediment_step(hydraulic, sediment, fixed_dt=0.01, bed_shear_stress=0.0)
    state = sediment.snapshot()
    assert drained.transport.budget.extraction == 0.0
    assert abs(drained.transport.budget.mass_error) < 1.0e-12
    np.testing.assert_allclose(state["suspended_mass"], 0.0, atol=1.0e-13)
    np.testing.assert_allclose(np.sum(state["bed_mass"]), initial, atol=1.0e-12)
    hydraulic.set_source_rates(rain=0.01, infil=0.0)
    advance_floodwarp_sediment_step(hydraulic, sediment, fixed_dt=0.1, bed_shear_stress=0.0)
    np.testing.assert_array_equal(sediment.snapshot()["suspended_mass"], 0.0)
    np.testing.assert_allclose(sediment.last_budget.final_mass, initial, atol=1.0e-12)
    assert hydraulic.time == sediment.current_time


def test_native_sediment_failure_restores_hydraulics_bed_and_process_ledgers(native_classes, monkeypatch):
    hydraulic, sediment = _pair(native_classes["fv1"], settling_velocity=0.01, erosion_coefficient=0.02)
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    before_hydraulic = hydraulic.capture_state()
    before_sediment = sediment.snapshot()
    before_budget = sediment.last_budget
    original = sediment.backend.trial_step

    def fail_after_trial(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("sediment joint rollback probe")

    monkeypatch.setattr(sediment.backend, "trial_step", fail_after_trial)
    with pytest.raises(RuntimeError, match="joint rollback probe"):
        advance_floodwarp_sediment_step(hydraulic, sediment, fixed_dt=0.01, bed_shear_stress=0.4)
    assert hydraulic.time == sediment.current_time == 0.0
    assert hydraulic.steps == sediment.accepted_steps == 0
    assert sediment.last_budget == before_budget
    after_hydraulic = hydraulic.capture_state()
    for name, values in before_hydraulic["arrays"].items():
        np.testing.assert_array_equal(after_hydraulic["arrays"][name], values)
    for name, values in before_sediment.items():
        np.testing.assert_array_equal(sediment.snapshot()[name], values)


def test_settling_exact_exponential_and_finite_bed_exhaustion():
    backend = 'warp'
    grid = StructuredGrid3D(3, 1, 1, x_faces=[0.0, 1.0, 2.0, 3.0])
    settling = SedimentTransportSolver(
        grid, backend=backend, device="cpu", settling_velocity=0.02, maximum_time_step=0.3
    )
    water = np.array([[[0.4, 0.8, 2.0]]])
    concentration = np.array([[[1.0, 2.0, 0.5]]])
    settling.reset(concentration, water_volume=water, bed_inventory=0.1)
    report = settling.advance(FlowInterval(0.0, 3.0, water, water, 0.0, 0.0, 0.0))
    exact = concentration * np.exp(-0.02 * 3.0 / water)
    np.testing.assert_allclose(settling.snapshot()["concentration"], exact, rtol=2.0e-14)
    np.testing.assert_allclose(
        settling.snapshot()["bed_mass"], 0.1 + water * (concentration - exact), rtol=2.0e-14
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
    eroding.reset([[[1.0, 0.2, 0.5]]], water_volume=1.0, bed_inventory=[[[0.5, 0.3, 0.5]]])
    report = eroding.advance(FlowInterval(0.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0), bed_shear_stress=2.0)
    state = eroding.snapshot()
    np.testing.assert_allclose(
        state["suspended_mass"], [[[1.2, 0.5, 1.0 - 0.5 * np.exp(-0.4)]]], rtol=2.0e-14
    )
    np.testing.assert_allclose(state["suspended_mass"] + state["bed_mass"], [[[1.5, 0.5, 1.0]]], rtol=2.0e-14)
    assert state["bed_mass"][0, 0, 1] == 0.0
    exhaustion_time = np.log1p(0.1 * 0.3 / (1.0 - 0.1 * 0.5)) / 0.1
    eroded = exhaustion_time + 0.1 * 0.5 * (2.0 - exhaustion_time)
    np.testing.assert_allclose(state["eroded_mass"][0, 0, 1], eroded, rtol=2.0e-14)
    assert abs(report.budget.mass_error) < 1.0e-14
