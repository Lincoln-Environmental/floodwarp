import numpy as np
import pytest
import warp as wp

from floodwarp.fv2_solver import HancockSolver
from floodwarp.stationary import StationarySWE


def grid(*, bed, order=2, device="cpu", mask=None, roughness=0.03):
    if device != "cpu":
        pytest.importorskip("cupy")
        if not wp.is_cuda_available():
            pytest.skip("requires CUDA")
    return HancockSolver(
        ny=bed.shape[0],
        nx=bed.shape[1],
        dx=1.0,
        dy=0.8,
        bed_elevation=bed,
        manning_n=roughness,
        active_mask=np.ones_like(bed, dtype=bool) if mask is None else mask,
        device=device,
        wet_dry_formulation="continuous",
        routed_contact_infiltration=True,
        spatial_order=order,
    )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_irregular_lake_dry_margins_and_production_restoration(order, device):
    y, x = np.indices((5, 11))
    bed = 0.25 * np.cos(0.6 * x) + 0.05 * np.sin(0.8 * y)
    q = np.zeros((*bed.shape, 3))
    q[..., 0] = np.maximum(0.12 - bed, 0.0)
    s = grid(bed=bed, device=device, order=order)
    op = StationarySWE(surface=s, order=order)
    result = op.solve(q=q, tolerance=1.0e-12)
    assert result.converged and not result.history
    assert result.diagnostics["scaled_momentum_max_m_s"] < 1.0e-13
    assert result.diagnostics["global_balance"]["defect_m3_s"] == 0.0
    assert s.steps == 0
    np.testing.assert_array_equal(s.get_water_depth(), 0.0)
    s.set_water_depth(depth=q[..., 0])
    s.step(fixed_dt=0.002)
    np.testing.assert_allclose(s.get_conservative_state(), q, atol=1.0e-14)


def test_zero_storage_infiltration_and_closed_component_compatibility():
    s = grid(bed=np.zeros((1, 5)))
    q = np.zeros((1, 5, 3))
    q[0, 1, 0] = 0.04
    capacity = np.zeros((1, 5))
    capacity[0, 2] = 1.0
    op = StationarySWE(surface=s, infiltration=capacity)
    op.set_state(q=q)
    mass_flux = op.faces[0].numpy()[2, 0]
    assert 0.0 < mass_flux < 1.0
    assert op.uptake.numpy()[2] == pytest.approx(mass_flux)
    assert op.r.numpy()[2, 0] == pytest.approx(0.0)
    q[0, 2, 0] = s.dry_depth / 2
    op.set_state(q=q)
    assert op.uptake.numpy()[2] == 1.0
    assert np.linalg.norm(op.film.numpy()[2]) > 0.0
    op.set_forcing(source=0.1, infiltration=0.01)
    result = op.solve(q=q)
    assert not result.converged and result.reason == "closed_component_source_exceeds_capacity"
    assert result.diagnostics["unavoidable_surplus_m3_s"] == pytest.approx(0.36)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_muscl_jacobian_matches_same_branch_and_independent_film_row(device):
    from floodwarp.stationary_linear import CellStencil, host, libraries

    y, x = np.indices((4, 10))
    bed = 0.004 * x + 0.002 * np.cos(0.4 * y)
    s = grid(bed=bed, device=device)
    op = StationarySWE(surface=s)
    q = np.zeros((*bed.shape, 3))
    q[..., 0] = 0.19 + 0.025 * np.sin(0.6 * x + 0.2 * y)
    q[..., 1] = 0.023 * np.sin(0.22 * x + 0.5 * y)
    q[..., 2] = 0.011 * np.cos(0.35 * y - 0.3 * x)
    q[2, 4] = [0.7 * s.dry_depth, 0.0, 0.0]
    op.set_state(q=q)
    with op.stream:
        xp, sp, _ = libraries(gpu=s.device.is_cuda)
        base = op.state.copy()
        rates = op.residual.copy()
        weight = xp.ones_like(base)
        layout = CellStencil(mask=op.domain, radius=3, xp=xp)
        film_cell = 24
        row = xp.asarray([film_cell])
        jac, b = layout.assemble(op=op, base=base, rates=rates, scale=weight, sparse=sp, film_rows=row)
        # Smooth, wet donor beside the film. Both ordinary momentum and the
        # constrained film reaction depend on its flux.
        direction = xp.zeros_like(base)
        direction[25] = xp.asarray([0.012, -0.008, 0.003])
        eps = 1.0e-5
        f = op.film_force[row].copy()
        op.state[:] = base + eps * direction
        op.evaluate()
        dr = host((op.residual - rates) / eps)
        df = host((op.film_force[row] - f) / eps)
        np.testing.assert_allclose(host(jac @ direction.ravel()).reshape(-1, 3), dr, rtol=6.0e-4, atol=2.0e-7)
        np.testing.assert_allclose(host(b @ direction.ravel()), df.ravel(), rtol=6.0e-4, atol=2.0e-7)
        assert np.linalg.norm(df) > 1.0e-5


def test_uniform_positive_film_can_be_projection_supported_without_force_balance():
    bed = np.broadcast_to(np.arange(7)[::-1] * 0.0002, (1, 7)).copy()
    fixed = np.zeros(bed.shape, dtype=bool)
    fixed[:, [0, -1]] = True
    op = StationarySWE.from_grid(
        bed_elevation=bed,
        manning_n=0.025,
        active_mask=np.ones_like(fixed),
        dx=1.0,
        dy=1.0,
        prescribed=fixed,
        order=1,
    )
    q = np.zeros((*bed.shape, 3))
    q[..., 0] = op.surface.dry_depth / 2.0
    result = op.solve(q=q, max_iterations=0, tolerance=1e-10)
    assert result.diagnostics["continuity_max_m_s"] < 1e-16
    assert result.diagnostics["scaled_momentum_max_m_s"] == 0.0
    assert result.diagnostics["scaled_film_max_m_s"] > 1e-8
    assert not result.converged
    from validation.stationary_swe import transient_check

    probe = transient_check(op=op, state=q, duration=0.01)
    assert max(probe["dt_probes"][-1]["max_by_component"]) < 1e-12
    assert op.surface.steps == 0


def test_dry_spillway_reaches_balance_and_preserves_isolated_pool():
    from validation.stationary_swe import benchmark, build

    case = benchmark(name="spillway", count=24, start="dry")
    op = build(case=case, device="cpu", order=1)
    r = op.solve(q=case.initial, tolerance=1e-7, max_iterations=95, regions=case.regions)
    assert r.converged
    np.testing.assert_allclose(r.state[-1, :, 0].sum(), case.initial[-1, :, 0].sum(), atol=2e-13, rtol=0.0)
    supply = case.source[op.domain].sum() * case.dx**2
    assert r.diagnostics["global_balance"]["export_m3_s"] == pytest.approx(supply, rel=1e-5)
    assert r.state[3, case.bed.shape[1] // 2, 0] > 0.0
