import numpy as np
import pytest
import warp as wp

from floodwarp.fv2_solver import HancockSolver
from floodwarp.stationary import StationarySWE


def grid(*, bed, order=2, device="cpu", mask=None, roughness=.03):
    if device != "cpu":
        pytest.importorskip("cupy")
        if not wp.is_cuda_available():
            pytest.skip("requires CUDA")
    return HancockSolver(ny=bed.shape[0],nx=bed.shape[1],dx=1.,dy=.8,
        bed_elevation=bed,manning_n=roughness,active_mask=np.ones_like(bed,dtype=bool) if mask is None else mask,
        device=device,wet_dry_formulation="continuous",routed_contact_infiltration=True,spatial_order=order)


@pytest.mark.parametrize("order",[1,2])
@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_irregular_lake_dry_margins_and_production_restoration(order,device):
    y,x = np.indices((5,11))
    bed = .25*np.cos(.6*x)+.05*np.sin(.8*y)
    q = np.zeros((*bed.shape,3))
    q[...,0] = np.maximum(.12-bed,0.)
    s = grid(bed=bed,device=device,order=order)
    op = StationarySWE(surface=s,order=order)
    result = op.solve(q=q,tolerance=1.e-12)
    assert result.converged and not result.history
    assert result.diagnostics["scaled_momentum_max_m_s"] < 1.e-13
    assert result.diagnostics["global_balance"]["defect_m3_s"] == 0.
    assert s.steps == 0
    np.testing.assert_array_equal(s.get_water_depth(),0.)
    s.set_water_depth(depth=q[...,0])
    s.step(fixed_dt=.002)
    np.testing.assert_allclose(s.get_conservative_state(),q,atol=1.e-14)


def test_zero_storage_infiltration_and_closed_component_compatibility():
    s = grid(bed=np.zeros((1,5)))
    q = np.zeros((1,5,3));q[0,1,0]=.04
    capacity = np.zeros((1,5));capacity[0,2]=1.
    op = StationarySWE(surface=s,infiltration=capacity)
    op.set_state(q=q)
    mass_flux = op.faces[0].numpy()[2,0]
    assert 0.<mass_flux<1.
    assert op.uptake.numpy()[2] == pytest.approx(mass_flux)
    assert op.r.numpy()[2,0] == pytest.approx(0.)
    q[0,2,0]=s.dry_depth/2
    op.set_state(q=q)
    assert op.uptake.numpy()[2] == 1.
    assert np.linalg.norm(op.film.numpy()[2]) > 0.
    op.set_forcing(source=.1,infiltration=.01)
    result=op.solve(q=q)
    assert not result.converged and result.reason=="closed_component_source_exceeds_capacity"
    assert result.diagnostics["unavoidable_surplus_m3_s"]==pytest.approx(.36)


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_muscl_jacobian_matches_same_branch_and_independent_film_row(device):
    from floodwarp.stationary_linear import CellStencil,host,libraries

    y,x=np.indices((4,10))
    bed=.004*x+.002*np.cos(.4*y)
    s=grid(bed=bed,device=device)
    op=StationarySWE(surface=s)
    q=np.zeros((*bed.shape,3))
    q[...,0]=.19+.025*np.sin(.6*x+.2*y)
    q[...,1]=.023*np.sin(.22*x+.5*y)
    q[...,2]=.011*np.cos(.35*y-.3*x)
    q[2,4]=[.7*s.dry_depth,0.,0.]
    op.set_state(q=q)
    with op.stream:
        xp,sp,_=libraries(gpu=s.device.is_cuda)
        base=op.state.copy()
        rates=op.residual.copy()
        weight=xp.ones_like(base)
        layout=CellStencil(mask=op.domain,radius=3,xp=xp)
        film_cell=24
        row=xp.asarray([film_cell])
        jac,b=layout.assemble(op=op,base=base,rates=rates,scale=weight,sparse=sp,film_rows=row)
        # Smooth, wet donor beside the film. Both ordinary momentum and the
        # constrained film reaction depend on its flux.
        direction=xp.zeros_like(base)
        direction[25]=xp.asarray([.012,-.008,.003])
        eps=1.e-5
        f=op.film_force[row].copy()
        op.state[:]=base+eps*direction
        op.evaluate()
        dr=host((op.residual-rates)/eps)
        df=host((op.film_force[row]-f)/eps)
        np.testing.assert_allclose(host(jac@direction.ravel()).reshape(-1,3),dr,rtol=6.e-4,atol=2.e-7)
        np.testing.assert_allclose(host(b@direction.ravel()),df.ravel(),rtol=6.e-4,atol=2.e-7)
        assert np.linalg.norm(df)>1.e-5
