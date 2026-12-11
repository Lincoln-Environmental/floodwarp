"""All native surface consumers share one Warp CPU step and one rollback."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from floodwarp.solver_factory import create_overland_solver


def _hydraulics(method):
    options = {} if method == "default" else {"solver_method": method}
    solver = create_overland_solver(
        nx=3, ny=1, dx=1.0, dy=1.0,
        bed_elevation=0.0, manning_n=0.02,
        active_mask=np.ones((1, 3), dtype=bool),
        explicit_maximum_dt=0.1, device="cpu", **options,
    )
    solver.set_water_depth(depth=[[0.3, 0.2, 0.1]])
    solver.set_momentum(hu=0.015, hv=0.0)
    solver.set_source_rates(rain=0.002, infil=0.001)
    return solver


def _transaction(hydraulics):
    solute = hydraulics.create_solute_transport(2.0, backend="warp", device="cpu")
    particles = hydraulics.create_particle_tracker(
        [[0.5, 0.5], [1.5, 0.5]], sink_policy="pass", backend="warp", device="cpu",
    )
    walk = hydraulics.create_random_walk(
        [[0.5, 0.5], [1.5, 0.5]], [0.3, 0.2], seed=918,
        particles_per_source=2, maximum_time_step=0.01, backend="warp", device="cpu",
    )
    sediment = hydraulics.create_sediment_transport(
        0.4, bed_inventory=0.3, settling_velocity=0.01,
        erosion_coefficient=0.002, critical_shear_stress=1.0,
        backend="warp", device="cpu",
    )
    return hydraulics.create_transport_transaction(
        solute=solute, particles=particles, random_walk=walk, sediment=sediment,
    )


def _advance(transaction):
    return transaction.advance(
        fixed_dt=0.02,
        solute_options={"injection_concentration": 2.0, "dispersion": 0.002},
        random_walk_options={"injection_concentration": 0.7, "dispersion": 0.002},
        sediment_options={
            "bed_shear_stress": 2.0, "injection_concentration": 0.3,
            "dispersion": 0.001, "infiltration_transmission": 0.25,
        },
    )


def _assert_exact(first, second):
    """Check full public checkpoints, including device arrays and dataclass reports."""
    if first is second:
        return
    if isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif hasattr(first, "numpy"):
        np.testing.assert_array_equal(first.numpy(), second.numpy())
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for name in first:
            _assert_exact(first[name], second[name])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second):
            _assert_exact(left, right)
    elif is_dataclass(first):
        assert type(first) is type(second)
        for item in fields(first):
            _assert_exact(getattr(first, item.name), getattr(second, item.name))
    else:
        assert first == second


@pytest.mark.parametrize("method", ["fv1", "default"])
def test_all_four_consumers_advance_one_native_step(method):
    hydraulics = _hydraulics(method)
    reference = _hydraulics(method)
    transaction = _transaction(hydraulics)
    reference.step(fixed_dt=0.02)
    report = _advance(transaction)
    _assert_exact(hydraulics.capture_state(), reference.capture_state())
    assert hydraulics.steps == 1
    assert report.receipt.method == ("fv1_hancock" if method == "default" else method)
    assert transaction.receipts == (report.receipt,)
    assert report.reversal_retries == 0
    assert transaction.last_report is report
    assert transaction.current_time == hydraulics.time == report.receipt.end_time
    for consumer in (transaction.solute, transaction.random_walk, transaction.sediment):
        assert consumer.backend_name == "warp"
        assert consumer.device == "cpu"
        assert consumer.current_time == hydraulics.time
        assert abs(consumer.last_budget.mass_error) < 1.0e-12
    assert transaction.particles.backend == "warp"
    assert transaction.particles.time == hydraulics.time
    assert report.solute.step_times[-1] == report.particles.end_time == report.random_walk.end_time
    assert report.sediment.step_times[-1] == report.receipt.end_time
    np.testing.assert_allclose(transaction.solute.snapshot()["concentration"], 2.0, atol=1e-12)
    assert transaction.random_walk.snapshot().particle_ids.size > 2
    assert report.sediment.cumulative_deposition > 0.0
    assert report.sediment.cumulative_erosion > 0.0


@pytest.mark.parametrize("method", ["fv1", "default"])
def test_last_consumer_failure_restores_water_forcing_all_inventories_and_replays(
    method, monkeypatch
):
    hydraulics = _hydraulics(method)
    transaction = _transaction(hydraulics)
    _advance(transaction)
    saved = transaction.checkpoint()
    original = transaction.sediment.advance
    seen = []

    def fail_after_sediment(interval, **options):
        report = original(interval, **options)
        seen.append(report)
        assert transaction.random_walk._next_id > saved["consumers"][2]["next_id"]
        hydraulics.set_source_rates(rain=0.4, infil=0.3)
        raise RuntimeError("last shared sediment consumer failed")

    monkeypatch.setattr(transaction.sediment, "advance", fail_after_sediment)
    with pytest.raises(RuntimeError, match="last shared sediment"):
        _advance(transaction)
    assert len(seen) == 1
    _assert_exact(saved, transaction.checkpoint())
    monkeypatch.setattr(transaction.sediment, "advance", original)
    accepted = _advance(transaction)
    expected = transaction.checkpoint()
    transaction.restore(saved)
    replayed = _advance(transaction)
    _assert_exact(expected, transaction.checkpoint())
    _assert_exact(accepted, replayed)


def test_shared_options_and_clock_fail_before_native_mutation():
    hydraulics = _hydraulics("default")
    transaction = _transaction(hydraulics)
    saved = transaction.checkpoint()
    with pytest.raises(ValueError, match="fixed_dt"):
        transaction.advance(fixed_dt=np.nan, sediment_options={"bed_shear_stress": 0.0})
    _assert_exact(saved, transaction.checkpoint())
    with pytest.raises(TypeError, match="water_balance_atol"):
        transaction.advance(solute_options={"water_balance_atol": 1.0})
    with pytest.raises(AttributeError):
        transaction.sediment = None
    _assert_exact(saved, transaction.checkpoint())
    transaction.particles.time = 1.0
    with pytest.raises(ValueError, match="same time"):
        _advance(transaction)
    _assert_exact(saved["native"], hydraulics.capture_device_state())
    transaction.restore(saved)
    _assert_exact(saved, transaction.checkpoint())


def test_all_consumers_share_the_shortened_fv2_reversal_retry():
    hydraulics = _hydraulics("fv2")
    hydraulics.set_water_depth(depth=1.0)
    hydraulics.set_momentum(hu=0.0, hv=0.0)
    hydraulics.set_source_rates(rain=0.0, infil=0.0)
    hydraulics.set_boundary_type_qx(boundary_type=np.array([[3, 0, 0, 0]], dtype=np.int32))
    hydraulics.set_stage_series(
        axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99])),
    )
    transaction = _transaction(hydraulics)
    report = transaction.advance(
        fixed_dt=0.04,
        solute_options={"inflow_concentrations": {"xmin": 2.0}},
        random_walk_options={"inflow_concentrations": {"xmin": 0.0}},
        sediment_options={
            "bed_shear_stress": 0.0, "inflow_concentrations": {"xmin": 0.4},
        },
    )
    assert report.reversal_retries > 0
    assert not report.receipt.has_stage_reversal()
    assert hydraulics.steps == len(transaction.receipts) == 1
    assert 0.0 < transaction.current_time < 0.04
    assert transaction.solute.current_time == transaction.particles.time
    assert transaction.random_walk.current_time == transaction.sediment.current_time
    assert transaction.solute.current_time == transaction.random_walk.current_time
