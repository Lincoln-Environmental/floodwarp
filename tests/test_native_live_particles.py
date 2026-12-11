"""Live public ordinary/RWPT transactions on the native FV1/FV2 solvers."""

from dataclasses import fields, replace

import numpy as np
import pytest

from floodwarp import FullSWESolver
from floodwarp.fv2_solver import FV2Solver
from floodwarp.particles import ParticleStatus
from floodwarp.transport import floodwarp_receipt_interval, transport_grid


def _hydraulics(method="fv1", nx=3, ny=1):
    factory = FullSWESolver if method == "fv1" else FV2Solver
    solver = factory(
        nx=nx,
        ny=ny,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((ny, nx), dtype=bool),
        maximum_dt=0.04,
        device="cpu",
    )
    solver.set_water_depth(depth=0.2)
    return solver


def _particles(hydraulics, kind, backend="warp"):
    positions = [[0.5, 0.5]]
    if kind == "ordinary":
        return hydraulics.create_particle_tracker(positions, backend=backend)
    return hydraulics.create_random_walk(positions, [0.4], backend=backend, seed=82)


def _advance(hydraulics, consumer, kind, **options):
    if kind == "ordinary":
        return hydraulics.advance_particles(consumer, **options)
    return hydraulics.advance_random_walk(consumer, **options)


def _assert_snapshots_equal(first, second):
    for field in fields(first):
        np.testing.assert_array_equal(
            getattr(first, field.name), getattr(second, field.name)
        )


@pytest.mark.parametrize("method", ["fv1", "fv2"])
@pytest.mark.parametrize(
    "kind,backend", [("ordinary", "numpy"), ("ordinary", "warp"), ("walk", "warp")]
)
def test_live_uniform_translation_uses_native_discharge(method, kind, backend):
    hydraulics = _hydraulics(method)
    hydraulics.set_momentum(hu=0.02, hv=0.0)
    hydraulics.set_boundary_type_qx(
        boundary_type=np.array([[3, 0, 0, 3]], dtype=np.int32)
    )
    hydraulics.set_boundary_stage_qx(stage=np.full((1, 4), 0.2))
    consumer = _particles(hydraulics, kind, backend)
    options = (
        {}
        if kind == "ordinary"
        else {"inflow_concentrations": {"xmin": 0.0, "xmax": 0.0}}
    )
    result = _advance(hydraulics, consumer, kind, fixed_dt=0.02, **options)
    np.testing.assert_allclose(result.receipt.qx_volume, 0.02 * 0.02, atol=1.0e-17)
    np.testing.assert_allclose(
        consumer.snapshot().positions, [[0.502, 0.5, 0.5]], atol=1.0e-14
    )
    assert consumer.snapshot().time == hydraulics.time == result.receipt.end_time
    if kind == "walk":
        np.testing.assert_allclose(consumer.snapshot().masses, [0.4], atol=1.0e-15)
        assert abs(result.transport.budget.mass_error) < 1.0e-14


@pytest.mark.parametrize("kind", ["ordinary", "walk"])
def test_particle_failure_restores_flow_and_every_consumer_field(monkeypatch, kind):
    hydraulics = _hydraulics(nx=1)
    reference_flow = _hydraulics(nx=1)
    for flow in (hydraulics, reference_flow):
        flow.set_source_rates(rain=0.002, infil=0.0)
    consumer = _particles(hydraulics, kind)
    reference = _particles(reference_flow, kind)
    water_before = hydraulics.capture_state()
    particles_before = consumer.snapshot()
    original = consumer.advance

    def fail_after_advance(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("failure after accepted particle mutation")

    monkeypatch.setattr(consumer, "advance", fail_after_advance)
    options = (
        {}
        if kind == "ordinary"
        else {"dispersion": 0.02, "injection_concentration": 2.0}
    )
    with pytest.raises(RuntimeError, match="accepted particle mutation"):
        _advance(hydraulics, consumer, kind, fixed_dt=0.02, **options)
    assert hydraulics.steps == consumer.accepted_steps == 0
    for name, value in water_before["arrays"].items():
        np.testing.assert_array_equal(hydraulics.capture_state()["arrays"][name], value)
    _assert_snapshots_equal(consumer.snapshot(), particles_before)
    monkeypatch.setattr(consumer, "advance", original)
    _advance(hydraulics, consumer, kind, fixed_dt=0.02, **options)
    _advance(reference_flow, reference, kind, fixed_dt=0.02, **options)
    _assert_snapshots_equal(consumer.snapshot(), reference.snapshot())


@pytest.mark.parametrize("kind", ["ordinary", "walk"])
def test_live_fv2_particles_restore_and_reduce_opposing_stage_fluxes(kind):
    hydraulics = _hydraulics("fv2", nx=1)
    hydraulics.set_water_depth(depth=1.0)
    hydraulics.set_boundary_type_qx(boundary_type=np.array([[3, 0]], dtype=np.int32))
    hydraulics.set_stage_series(
        axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99]))
    )
    consumer = _particles(hydraulics, kind)
    options = {} if kind == "ordinary" else {"inflow_concentrations": {"xmin": 0.0}}
    result = _advance(hydraulics, consumer, kind, fixed_dt=0.04, **options)
    assert result.reversal_retries > 0
    assert not result.receipt.has_stage_reversal()
    assert hydraulics.steps == 1
    assert hydraulics.time == consumer.snapshot().time


def test_live_random_walk_actual_infiltration_exports_mass_and_marker_sink_stops():
    hydraulics = _hydraulics(nx=1)
    walk = hydraulics.create_random_walk([[0.5, 0.5]], [0.4], seed=6)
    hydraulics.set_source_rates(rain=0.0, infil=100.0)
    result = hydraulics.advance_random_walk(walk, fixed_dt=0.01)
    np.testing.assert_allclose(result.transport.budget.extraction, 0.4, atol=1.0e-14)
    np.testing.assert_array_equal(walk.snapshot().mobile_mass, 0.0)
    assert abs(result.transport.budget.mass_error) < 1.0e-14

    marker_flow = _hydraulics(nx=1)
    markers = marker_flow.create_particle_tracker([[0.5, 0.5]])
    marker_flow.set_source_rates(rain=0.0, infil=0.001)
    marker_flow.advance_particles(markers, fixed_dt=0.01)
    assert markers.snapshot().status.item() == ParticleStatus.SINK


def test_schema_compatibility_uses_api_version_not_historical_commit():
    hydraulics = _hydraulics(nx=1)
    grid = transport_grid(hydraulics)
    receipt = hydraulics.step_with_receipt(fixed_dt=0.01)
    future = replace(receipt, source_revision="future-compatible-native-revision")
    assert floodwarp_receipt_interval(grid, future).end_time == receipt.end_time
    with pytest.raises(ValueError, match="API version 1"):
        floodwarp_receipt_interval(grid, replace(receipt, api_version=2))


def test_native_scalar_dispersion_is_horizontal_for_walks_and_sediment():
    hydraulics = _hydraulics(nx=1)
    walk = hydraulics.create_random_walk([[0.5, 0.5]], [0.4], seed=9)
    result = hydraulics.advance_random_walk(walk, fixed_dt=0.02, dispersion=0.05)
    assert walk.snapshot().positions[0, 2] == 0.5
    assert np.any(walk.snapshot().positions[0, :2] != [0.5, 0.5])
    tensor_flow = _hydraulics(nx=1)
    tensor_walk = tensor_flow.create_random_walk([[0.5, 0.5]], [0.4], seed=9)
    tensor_flow.advance_random_walk(
        tensor_walk, fixed_dt=0.02, dispersion=np.diag([0.05, 0.05, 0.0])
    )
    _assert_snapshots_equal(walk.snapshot(), tensor_walk.snapshot())
    packet = floodwarp_receipt_interval(walk.grid, result.receipt, dispersion=0.05)
    packet = packet.to_host() if getattr(packet, "device_resident", False) else packet
    np.testing.assert_array_equal(packet.dispersion[..., 2, :], 0.0)
    tensor = np.array([[0.05, 0.02, 0.0], [0.02, 0.03, 0.0], [0.0, 0.0, 0.0]])
    packet = floodwarp_receipt_interval(walk.grid, result.receipt, dispersion=tensor)
    packet = packet.to_host() if getattr(packet, "device_resident", False) else packet
    np.testing.assert_allclose(packet.dispersion[0, 0, 0], tensor)
    with pytest.raises(ValueError, match="horizontal components"):
        floodwarp_receipt_interval(
            walk.grid, result.receipt, dispersion=(0.05, 0.03, 0.01)
        )

    sediment_flow = _hydraulics(nx=1)
    sediment = sediment_flow.create_sediment_transport(0.1, settling_velocity=0.01)
    report = sediment_flow.advance_sediment(
        sediment, fixed_dt=0.02, dispersion=0.05, bed_shear_stress=0.0
    )
    assert abs(report.transport.budget.mass_error) < 1.0e-14


def test_live_backward_paths_and_static_blocks_reject_before_mutation(monkeypatch):
    hydraulics = _hydraulics(nx=1)
    tracker = hydraulics.create_particle_tracker([[0.5, 0.5]], direction="backward")
    with pytest.raises(ValueError, match="forward markers"):
        hydraulics.advance_particles(tracker, fixed_dt=0.01)
    original_configuration = hydraulics.numerical_configuration()

    def static_configuration():
        return dict(
            original_configuration,
            spatial_discretisation="experimental_static_block_fv1",
        )

    monkeypatch.setattr(hydraulics, "numerical_configuration", static_configuration)
    with pytest.raises(ValueError, match="Static-block"):
        hydraulics.step_with_receipt(fixed_dt=0.01)
    assert hydraulics.time == 0.0
    assert hydraulics.steps == 0
