"""Solute sources, reversing flow and terrain interchange."""

from __future__ import annotations

import numpy as np
import pytest
from floodwarp.transport import (
    StructuredGrid3D,
    TerrainGrid3D,
    TransientTransportSolver,
    TransportProblem,
    advance_floodwarp_step,
    floodwarp_receipt_interval,
    import_transport_grid,
)


@pytest.fixture
def native_classes():
    from floodwarp import FullSWESolver
    from floodwarp.fv2_solver import FV2Solver

    return {"fv1": FullSWESolver, "fv2": FV2Solver}


def _hydraulics(factory, *, nx=1, ny=1, maximum_dt=0.1):
    solver = factory(
        nx=nx,
        ny=ny,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((ny, nx), dtype=bool),
        device="cpu",
        maximum_dt=maximum_dt,
    )
    solver.set_water_depth(depth=0.2)
    return solver


def _transport(hydraulics, concentration=2.0):
    grid = StructuredGrid3D(
        hydraulics.nx,
        hydraulics.ny,
        1,
        x_faces=np.arange(hydraulics.nx + 1, dtype=float),
        y_faces=np.arange(hydraulics.ny + 1, dtype=float),
    )
    solver = TransientTransportSolver(grid, backend="warp", device="cpu")
    solver.reset(concentration, water_volume=hydraulics.get_water_depth()[None, ...])
    return solver


def test_actual_native_sources_and_availability_limited_drain(native_classes):
    method = 'fv1'
    hydraulic = _hydraulics(native_classes[method])
    hydraulic.set_source_rates(rain=0.002, infil=0.001)
    transport = _transport(hydraulic)
    advance = advance_floodwarp_step(hydraulic, transport, fixed_dt=0.1, injection_concentration=2.0)
    assert advance.receipt.device_resident
    receipt = advance.receipt.to_host()
    assert receipt.method == method
    assert len(receipt.stages) == (1)
    assert len(receipt.sources) == (1)
    assert not receipt.water_depth_end.flags.writeable
    np.testing.assert_allclose(receipt.injection_depth, 0.0002, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(receipt.extraction_depth, 0.0001, rtol=0.0, atol=1.0e-18)
    np.testing.assert_allclose(transport.snapshot()["concentration"], 2.0, atol=1.0e-12)
    assert abs(advance.transport.budget.mass_error) < 1.0e-14
    external = floodwarp_receipt_interval(
        transport.grid,
        advance.receipt,
        injection_concentration=2.0,
        linked_injection_volume=receipt.injection_depth,
        linked_extraction_volume=receipt.extraction_depth,
    ).to_host()
    np.testing.assert_array_equal(external.extraction_volume, 0.0)
    np.testing.assert_array_equal(external.injection_volume, 0.0)
    np.testing.assert_allclose(external.water_volume_end, receipt.water_depth_end[None, ...])

    # The requested sink exceeds available water. The receipt must carry the
    # native accepted amount, and the solute event must drain completely.
    before = hydraulic.get_water_depth()
    hydraulic.set_source_rates(rain=0.0, infil=100.0)
    drained = advance_floodwarp_step(hydraulic, transport, fixed_dt=0.01)
    drained_receipt = drained.receipt.to_host()
    np.testing.assert_array_equal(drained_receipt.extraction_depth, before)
    np.testing.assert_array_equal(drained_receipt.water_depth_end, 0.0)
    np.testing.assert_array_equal(transport.snapshot()["solute_mass"], 0.0)
    assert drained.transport.dry_event_steps == 1
    assert hydraulic.time == transport.current_time


def test_native_fv2_opposing_stages_restore_and_retry(native_classes):
    hydraulic = _hydraulics(native_classes["fv2"], maximum_dt=0.04)
    hydraulic.set_water_depth(depth=1.0)
    types = np.zeros((1, 2), dtype=np.int32)
    types[0, 0] = 3
    hydraulic.set_boundary_type_qx(boundary_type=types)
    hydraulic.set_stage_series(axis="x", series=(np.array([0.0, 0.04]), np.array([1.01, 0.99])))
    checkpoint = hydraulic.capture_state()
    original = hydraulic.step_with_receipt(fixed_dt=0.04)
    assert original.has_stage_reversal()
    assert np.any(original.absolute_face_volumes[0] > np.abs(original.qx_volume))
    hydraulic.restore_state(state=checkpoint)
    transport = _transport(hydraulic)
    accepted = advance_floodwarp_step(
        hydraulic, transport, fixed_dt=0.04, inflow_concentrations={"xmin": 2.0}
    )
    assert accepted.reversal_retries > 0
    assert hydraulic.steps == 1
    assert accepted.receipt.duration < original.duration
    assert not accepted.receipt.has_stage_reversal()
    np.testing.assert_allclose(transport.snapshot()["concentration"], 2.0, atol=1.0e-10)
    assert abs(accepted.transport.budget.mass_error) < 1.0e-12


def test_foreign_terrain_payload_retains_physical_geometry_and_tensor_flux():
    surface = np.array([[0.0, 0.2], [-0.1, 0.1]])
    sides = np.empty((2, 2, 4))
    sides[:] = [-0.1, 0.1, 0.05, -0.05]
    source = TerrainGrid3D(
        2,
        2,
        2,
        x_faces=[0.0, 1.0, 2.0],
        y_faces=[0.0, 1.0, 2.0],
        z_faces=[-1.0, -0.4, 0.0],
        surface_elevation=surface,
        side_height=sides,
        elevation_datum=1234.5,
    )
    payload = source.transport_payload()
    grid = import_transport_grid(payload)
    assert type(grid) is TerrainGrid3D
    assert grid.elevation_datum == 1234.5
    payload["fields"]["surface_elevation"][:] = 42.0
    np.testing.assert_array_equal(grid.surface_elevation, surface)
    centres, area_vectors = grid.physical_face_geometry()
    gradient = np.array([0.2, -0.1, 0.3])
    concentration = 2.0 + grid.physical_cell_centres() @ gradient
    topology = TransportProblem(grid, grid.cell_volumes, 0.0, 0.0, 0.0)
    boundary = {}
    for name, indices in topology._side_face_indices.items():
        boundary[name] = 2.0 + centres[indices] @ gradient
    dispersion = np.array([[0.03, 0.004, 0.002], [0.004, 0.02, -0.001], [0.002, -0.001, 0.01]])
    problem = TransportProblem(
        grid, grid.cell_volumes, 0.0, 0.0, 0.0, dispersion=dispersion, dispersion_boundaries=boundary
    )
    flux = problem.dispersion_offset.copy()
    for face in range(problem.n_faces):
        start, end = problem.dispersion_indptr[face : face + 2]
        flux[face] += np.dot(
            problem.dispersion_data[start:end], concentration[problem.dispersion_indices[start:end]]
        )
    np.testing.assert_allclose(flux, -area_vectors @ dispersion @ gradient, rtol=0.0, atol=3.0e-16)
    malformed = source.transport_payload()
    malformed["kind"] = "structured_grid3d"
    with pytest.raises(ValueError, match="fields do not match"):
        import_transport_grid(malformed)
