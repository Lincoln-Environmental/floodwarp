"""Order, balance and signed stage transfers on locally refined SWE meshes."""
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from floodwarp import (
    GridBuilder, LocalHancockSolver, create_local_solver, create_overland_solver,
)

pytest.importorskip("shapely", minversion="2")


@pytest.fixture(params=["blocks", "quadtree"])
def method(request):
    return request.param


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA device required"))])
def device(request):
    return request.param


@pytest.fixture
def mesh(method):
    builder = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
    return builder.refine_points([(4.1, 3.4)], cell_size=.25).build(method=method, block_size=2)


def _simple_wave(grid, t):
    # A right-going characteristic has u=2(c-c0), speed 3c-2c0 and
    # constant c along its path. Invert before shock formation and
    # integrate the exact depth and discharge over each leaf.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    x = grid.centres[:, 0, None]+.5*grid.widths[:, 0, None]*nodes
    c0 = np.sqrt(9.81)
    x0 = x-c0*t
    for _ in range(16):
        c = c0+.12*np.sin(np.pi*np.clip((x0-.15)/.45, 0., 1.))**4
        x0 = x-(3.*c-2.*c0)*t
    h = c*c/9.81
    return .5*h @ weights, (h*(c-c0)) @ weights


@pytest.mark.parametrize("solver", ["hancock", "fv2"])
def test_simple_wave_convergence(method, solver, device):
    errors = []
    for n in (40, 80, 160):
        builder = GridBuilder(extent=(0., 0., 1., .125), base_size=1./n)
        builder.refine_lines([[(.5, 0.), (.5, .125)]], cell_size=.5/n, buffer=.095)
        g = builder.build(method=method, block_size=2)
        assert (g.level[g.left] != g.level[g.right]).any()
        flow = create_overland_solver(**g.solver_kwargs, solver_method=solver, device=device, manning_n=0.)
        h, hu = _simple_wave(g, 0.)
        flow.set_water_depth(h)
        flow.set_momentum(hu=hu, hv=0.)
        flow.run_device_loop(duration=.05)
        expected, _ = _simple_wave(g, .05)
        errors.append(abs(flow.get_water_depth()-expected) @ g.areas/g.areas.sum())
        assert abs(flow.cumulative_accounting()["residual"]) < 1.e-12
    assert errors[0]/errors[1] > 3.
    assert errors[1]/errors[2] > 3.5
    assert errors[-1] < 4.e-5


@pytest.mark.parametrize("solver", ["hancock", "fv2", "fv1_muscl_euler"])
def test_shoreline_and_timestep_rollback(mesh, solver, device):
    x, y = mesh.centres.T
    grid = mesh.restrict((x-.3*y > .9) & (np.sin(x+2*y) > 0.))
    bed = (50000.+.05*x+.02*y+.1*np.sin(x+y))[grid.parent_ids]
    h = np.maximum(50000.3-bed, 0.)
    assert h.min() == 0. < h.max()
    flow = create_local_solver(grid, solver_method=solver, bed_elevation=bed, device=device)
    flow.set_water_depth(h)
    with pytest.raises(ArithmeticError, match="CFL"):
        flow.step_with_receipt(fixed_dt=10.)
    np.testing.assert_array_equal(flow.get_water_depth(), h)
    assert flow.time == flow.steps == 0
    flow.run_device_loop(duration=1.)
    np.testing.assert_allclose(flow.get_water_depth(), h, atol=2.e-14, rtol=0.)
    np.testing.assert_allclose(flow.get_conservative_state()[:, 1:], 0., atol=2.e-14)


def test_tangential_correction_preserves_affine_fields(mesh, device):
    assert isinstance(create_overland_solver(grid=mesh, device=device), LocalHancockSolver)
    f = create_local_solver(mesh, solver_method="fv1_muscl_euler", manning_n=0., device=device)
    x, y = mesh.centres.T
    h = 1.+.02*x+.015*y
    f.set_water_depth(h)
    f.set_momentum(hu=h*(.3+.1*x), hv=0.)
    f.step_with_receipt(fixed_dt=.005)
    keep = f._geometry.complete.numpy() == 3
    for axis, data, expected in ((0, f._geometry.sx, [.02, 0., .1, 0.]),
                                 (1, f._geometry.sy, [.015, 0., 0., 0.])):
        slopes = data.numpy()[keep]/mesh.widths[keep, axis, None]
        np.testing.assert_allclose(slopes-expected, 0., atol=3.e-14)


def test_adaptive_wetting_and_open_receipts(mesh, device):
    x, y = mesh.centres.T
    flow = create_local_solver(mesh, solver_method="fv2", bed_elevation=.08*x+.06*y,
                               boundaries={"west": .5, "east": "free"}, device=device)
    flow.set_source_rates(rain=2.e-5, infil=3.e-6)
    tracer = flow.create_solute_transport()
    sediment = flow.create_sediment_transport(settling_velocity=.002)
    exported = 0.
    for _ in range(6):
        r = flow.step_with_receipt(remaining_time=1.)
        assert 1.e-4 < r.duration_s < 1.
        np.testing.assert_allclose(r.defect(), 0., atol=2.e-14)
        budget = tracer.advance(r, inflow=2.)
        exported += budget["exported"]
        assert abs(sediment.advance(r, inflow=.2)["mass_error"]) < 1.e-11
    volumes = flow.cumulative_accounting()
    assert volumes["boundary_inflow"] > 0.
    assert abs(volumes["residual"]) < 1.e-12
    assert abs(budget["inventory"]+exported-2.*(volumes["rain"]+volumes["boundary_inflow"])) < 1.e-10


def test_rk2_stage_reversal(mesh, device):
    flow = create_local_solver(mesh, solver_method="fv2", device=device)
    x, y = mesh.centres.T
    flow.set_water_depth(.3+.05*np.sin(4.*x)*np.cos(3.*y))
    solute = flow.create_solute_transport(2.)
    for _ in range(15):
        r = flow.step_with_receipt(remaining_time=.03)
        np.testing.assert_allclose(r.defect(), 0., atol=1.e-14)
        solute.advance(r, dispersion=.02, inflow=2.)
        if r.counterflow_m3.numpy().max() > 0.:
            break
    assert r.counterflow_m3.numpy().max() > 0.
    np.testing.assert_allclose(solute.concentration(), 2., rtol=1.e-11)


@pytest.mark.parametrize("dispersion", [0., .1])
def test_opposing_transfers_mix_despite_zero_net(device, dispersion):
    grid = GridBuilder(extent=(0., 0., 2., 1.), base_size=1.).build_local()
    f = create_local_solver(grid, solver_method="fv2", device=device)
    f.set_water_depth(.2)
    c = f.create_solute_transport([1., 0.])
    r = f.step_with_receipt(fixed_dt=.05)
    gross = wp.clone(r.counterflow_m3)
    gross.fill_(.04)
    budget = c.advance(replace(r, counterflow_m3=gross), dispersion=dispersion)
    contrast = .2/(.2+2.*(.04+dispersion*.05*.2))
    np.testing.assert_allclose(c.concentration(), [.5+.5*contrast, .5-.5*contrast], atol=1.e-12)
    assert abs(budget["mass_error"]) < 1.e-12


def test_factory_preserves_local_minimum_dt_and_grid_identity(mesh):
    flow = create_overland_solver(grid=mesh, explicit_minimum_dt=.2)
    assert flow.grid is mesh
    flow.set_water_depth(1.)
    with pytest.raises(ArithmeticError, match="minimum_dt"):
        flow.run_device_loop(duration=1.)
    assert flow.time == 0.
    np.testing.assert_array_equal(flow.get_water_depth(), 1.)
    assert flow.step_with_receipt(fixed_dt=.001).duration_s == .001
    with pytest.raises(ValueError, match="grid alone"):
        create_overland_solver(grid=mesh, nx=4)


@pytest.mark.parametrize("solver", ["hancock", "fv2", "fv1_muscl_euler"])
def test_flat_uniform_limit_matches_structured_scheme(solver, device):
    grid = GridBuilder(extent=(0., 0., 16., 12.), base_size=1.).build_local()
    options = dict(explicit_minimum_dt=0., explicit_maximum_dt=.01, solver_method=solver,
                   manning_n=0., bed_elevation=0., limiter="mc", device=device)
    native = create_overland_solver(nx=16, ny=12, dx=1., dy=1.,
                                     active_mask=np.ones((12, 16), bool), **options)
    local = create_overland_solver(grid=grid, **options)
    x, y = grid.centres.T
    h = .3+.1*np.exp(-((x-7.)**2+(y-5.)**2)/10.)
    native.set_water_depth(depth=h.reshape(12, 16))
    local.set_water_depth(h)
    native.run_device_loop(duration=.1)
    local.run_device_loop(duration=.1)
    np.testing.assert_allclose(local.get_conservative_state(), native.get_conservative_state().reshape(-1, 3),
                               atol=5.e-14, rtol=0.)
