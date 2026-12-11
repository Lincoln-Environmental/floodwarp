"""Actual FloodWarp receipts: sediment filtering, deposition and joint rollback."""

from __future__ import annotations

import numpy as np
import pytest

from floodwarp.sediment import (
    SedimentTransportSolver,
    advance_floodwarp_sediment_step,
    floodwarp_sediment_interval,
    manning_bed_shear,
)
from floodwarp.transport import StructuredGrid3D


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
    sediment.reset(
        2.0,
        water_volume=hydraulics.get_water_depth()[None, ...] * 6.0,
        bed_inventory=0.1,
    )
    return hydraulics, sediment


@pytest.mark.parametrize("method", ["fv1", "fv2"])
def test_actual_infiltration_retains_sediment_through_dry_and_rewet(
    native_classes, method
):
    hydraulic, sediment = _pair(native_classes[method])
    initial = sediment.last_budget.initial_mass
    hydraulic.set_source_rates(rain=0.0, infil=100.0)
    drained = advance_floodwarp_sediment_step(
        hydraulic, sediment, fixed_dt=0.01, bed_shear_stress=0.0
    )
    state = sediment.snapshot()
    assert drained.transport.budget.extraction == 0.0
    assert abs(drained.transport.budget.mass_error) < 1.0e-12
    np.testing.assert_allclose(state["suspended_mass"], 0.0, atol=1.0e-13)
    np.testing.assert_allclose(np.sum(state["bed_mass"]), initial, atol=1.0e-12)
    hydraulic.set_source_rates(rain=0.01, infil=0.0)
    advance_floodwarp_sediment_step(
        hydraulic, sediment, fixed_dt=0.1, bed_shear_stress=0.0
    )
    np.testing.assert_array_equal(sediment.snapshot()["suspended_mass"], 0.0)
    np.testing.assert_allclose(sediment.last_budget.final_mass, initial, atol=1.0e-12)
    assert hydraulic.time == sediment.current_time


def test_actual_transmission_fraction_and_manning_shear(native_classes):
    hydraulic, sediment = _pair(native_classes["fv1"], settling_velocity=0.003)
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    hydraulic.set_momentum(hu=0.02, hv=0.01)
    start_h = hydraulic.get_water_depth()
    start_hu, start_hv = hydraulic.get_momentum()
    start_shear = manning_bed_shear(start_h, start_hu, start_hv, 0.025)
    result = advance_floodwarp_sediment_step(
        hydraulic,
        sediment,
        fixed_dt=0.01,
        manning_n=0.025,
        infiltration_transmission=0.25,
    )
    packet = floodwarp_sediment_interval(
        sediment.grid, result.receipt, infiltration_transmission=0.25
    )
    infiltration = result.receipt.to_host().extraction_depth[None, ...] * 6.0
    np.testing.assert_allclose(packet.extraction_volume.numpy().reshape(sediment.grid.shape), 0.25 * infiltration)
    np.testing.assert_allclose(packet.evaporation_volume.numpy().reshape(sediment.grid.shape), 0.75 * infiltration)
    final_hu, final_hv = hydraulic.get_momentum()
    final_shear = manning_bed_shear(
        hydraulic.get_water_depth(), final_hu, final_hv, 0.025
    )
    np.testing.assert_allclose(
        result.bed_shear_stress.numpy()[0], 0.5 * (start_shear + final_shear)
    )
    assert sediment.last_budget.extraction > 0.0
    assert abs(sediment.last_budget.mass_error) < 1.0e-11
    np.testing.assert_array_equal(manning_bed_shear(0.0, 1.0, 0.0, 0.03), 0.0)
    with pytest.raises(ValueError, match="transmission"):
        floodwarp_sediment_interval(
            sediment.grid, result.receipt, infiltration_transmission=1.1
        )


def test_native_sediment_failure_restores_hydraulics_bed_and_process_ledgers(
    native_classes, monkeypatch
):
    hydraulic, sediment = _pair(
        native_classes["fv1"], settling_velocity=0.01, erosion_coefficient=0.02
    )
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
        advance_floodwarp_sediment_step(
            hydraulic, sediment, fixed_dt=0.01, bed_shear_stress=0.4
        )
    assert hydraulic.time == sediment.current_time == 0.0
    assert hydraulic.steps == sediment.accepted_steps == 0
    assert sediment.last_budget == before_budget
    after_hydraulic = hydraulic.capture_state()
    for name, values in before_hydraulic["arrays"].items():
        np.testing.assert_array_equal(after_hydraulic["arrays"][name], values)
    for name, values in before_sediment.items():
        np.testing.assert_array_equal(sediment.snapshot()[name], values)
