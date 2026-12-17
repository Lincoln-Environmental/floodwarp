"""Physical checks for the fixed block and quadtree implementations."""
import numpy as np
import pytest
import warp as wp

from floodwarp import GridBuilder, LocalGrid, RectilinearGrid, LocalFV1Solver

sh = pytest.importorskip("shapely", minversion="2")
devices = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA device required"))]


@pytest.fixture(params=["quadtree", "blocks"])
def method(request):
    return request.param


def plan(method):
    builder = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
    builder.refine_points([(3.1, 3.4)], cell_size=.25)
    return builder.build(method=method, block_size=2)


def test_geometry_and_transfer(method):
    g = plan(method)
    assert isinstance(g, LocalGrid)
    assert g.n == (72 if method == "quadtree" else 168)
    assert g.areas.sum() == 60.
    assert np.abs(g.level[g.left]-g.level[g.right]).max() == 1
    assert g.disv()["ncpl"] == g.n
    assert any(row[3] > 4 for row in g.disv()["cell2d"])
    # Both sides of every leaf must be covered once in each direction.
    for axis, sides in enumerate((("east", "west"), ("north", "south"))):
        keep = g.axis == axis
        span = g.widths[:, 1-axis]
        for ids, side in zip((g.left, g.right), sides):
            total = np.bincount(ids[keep], g.span[keep], minlength=g.n)
            ids = g.boundary_cells(side)
            total[ids] += span[ids]
            np.testing.assert_allclose(total, span)
    coarse = RectilinearGrid.uniform(nx=10, ny=6, dx=1.)
    values = np.arange(120.).reshape(2, 6, 10)
    local = g.remap(values, source=coarse)
    mass = g.remap(values, source=coarse, extensive=True)
    np.testing.assert_allclose(local*g.areas, mass)
    np.testing.assert_allclose(coarse.remap(mass, source=g, extensive=True), values)
    other = plan("blocks" if method == "quadtree" else "quadtree")
    np.testing.assert_allclose(other.remap(mass, source=g, extensive=True).sum(1), values.sum((1, 2)))
    np.testing.assert_allclose(other.remap(local, source=g), other.remap(values, source=coarse))
    point = (3.1, 3.4)
    i = g.world_to_cell(*point)
    assert g.well_entries([(*point, 1, -4.)]*2) == [((1, i), -4.)]*2
    line = g.line_entries([(-2., 3.), (12., 3.)], layer=0, conductance_per_length=2.,
                          levels=lambda distance: (distance,))
    assert sum(q for _, q, _ in line) == pytest.approx(20.)
    assert sum(q*h for _, q, h in line) == pytest.approx(140.)
    assert g.intersect_polygon(sh.box(2., 2., 5., 4.))[1].sum() == pytest.approx(6.)


def test_overlapping_features_and_cap(method):
    b = GridBuilder(extent=(100., 200., 109.8, 206.1), base_size=1.)
    b.refine_polygons([sh.box(102., 202., 103., 203.)], cell_size=.45)
    b.refine_lines([[(101., 201.), (108., 205.)]], cell_size=.25)
    b.refine_points([(102., 202.)], cell_size=.125)
    g = b.build_local(method=method, block_size=2)
    assert np.allclose(g.extent, b.extent)
    assert g.widths[g.world_to_cell(102., 202.)].max() <= .125
    assert np.abs(g.level[g.left]-g.level[g.right]).max() == 1
    with pytest.raises(ValueError, match="max_cells"):
        b.build(method=method, block_size=2, max_cells=g.n-1)


@pytest.mark.parametrize("device", devices)
def test_analytical_dispersion(method, device):
    errors = []
    for n in (8, 16, 32):
        b = GridBuilder(extent=(0., 0., 1., 1.), base_size=1/n)
        b.refine_points([(.41, .44)], cell_size=.5/n, radius=.15)
        g = b.build(method=method, block_size=2)
        mode = .5*np.sinc(.5*g.widths[:, 0])*np.cos(np.pi*g.centres[:, 0])
        s = lake(g, device)
        t = s.create_solute_transport(1.+mode)
        heat = s.create_heat_transport(-2.+mode, solid_capacity_m3=.1*g.areas)
        dt, diffusivity = .0005, .1
        r = take_step(s, dt)
        for scalar in (t, heat):
            budget = scalar.advance(r, dispersion=diffusivity)
            assert not budget["limited_dispersion"]
            assert abs(budget["mass_error"]) < 1.e-10
            with pytest.raises(ValueError, match="start time"):
                scalar.advance(r)
        numerical = t.concentration().ravel()
        np.testing.assert_allclose(heat.temperature().ravel(), numerical-3., atol=1.e-9, rtol=0.)
        exact = 1.+mode*np.exp(-np.pi**2*diffusivity*dt)
        errors.append(abs(numerical-exact) @ g.areas)
    assert errors[2] < .5*errors[1] < .25*errors[0]
    assert errors[2] < 1.1e-6


def lake(g, device):
    s = LocalFV1Solver(g, device=device)
    s.set_water_depth(.4)
    return s


def take_step(s, dt):
    return s.step_with_receipt(fixed_dt=dt)


@pytest.mark.parametrize("device", devices)
def test_ritter_convergence(method, device):
    errors = []
    for n in (40, 80, 160):
        b = GridBuilder(extent=(-10., 0., 10., 2.), base_size=20/n)
        b.refine_lines([[(0., 0.), (0., 2.)]], cell_size=10/n, buffer=.7)
        g = b.build(method=method, block_size=2)
        x = g.centres[:, 0]
        s = LocalFV1Solver(g, manning_n=0., device=device)
        s.set_water_depth(x < 0.)
        result = s.run_device_loop(duration=1.)
        assert result["cuda_graph"] == wp.get_device(device).is_cuda
        h = s.get_water_depth()
        exact = np.clip((2.-x/np.sqrt(9.81))/3., 0., 1.)**2
        assert h.min() >= 0.
        assert abs(s.cumulative_accounting()["residual"]) < 1.e-11
        errors.append(abs(h-exact) @ g.areas/g.areas.sum())
        if n == 40:
            tracer = s.create_solute_transport(abs(x) < 1.)
            for _ in range(4):
                r = s.step_with_receipt(remaining_time=.05)
                budget = tracer.advance(r)
                assert abs(budget["mass_error"]) < 1.e-11
                assert tracer.concentration().min() >= 0.
                assert tracer.concentration().max() <= 1.+1.e-11
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < .006


@pytest.mark.parametrize("device", devices)
def test_lake_at_rest_and_motion(method, device):
    g = plan(method)
    x, y = g.centres.T
    bed = .05*np.sin(x)*np.cos(y)
    s = LocalFV1Solver(g, bed_elevation=bed, device=device)
    s.set_water_depth(.2-bed)
    s.run_device_loop(duration=.4)
    np.testing.assert_allclose(s.get_water_depth()+bed, .2, atol=1.e-14, rtol=0.)
    assert np.max(abs(s.get_conservative_state()[:, 1:])) < 1.e-14
    s.set_source_rates(rain=.03*(x < 3.3), infil=.001)
    a = s.create_solute_transport(2.)
    b = s.create_solute_transport(1.+x)
    for _ in range(5):
        r = s.step_with_receipt(remaining_time=.04)
        assert abs(r.defect()).max() < 1.e-14
        assert abs(a.advance(r, inflow=2.)["mass_error"]) < 1.e-10
        assert abs(b.advance(r, dispersion=.02)["mass_error"]) < 1.e-9
    assert np.max(abs(r.face_volumes.numpy())) > 1.e-6
    assert np.max(abs(a.concentration()-2.)) < 1.e-11
    assert np.max(abs(b.concentration()-1.-x)) > 1.e-4
    assert abs(s.cumulative_accounting()["residual"]) < 1.e-11


def test_boundaries_and_rollback(method):
    g = plan(method)
    s = LocalFV1Solver(g, boundaries={"west": .6, "east": "free"})
    s.set_water_depth(.3)
    s.set_momentum(hu=.02, hv=0.)
    start = s.get_conservative_state()
    before = s.cumulative_accounting()
    for call in (lambda: take_step(s, 1.), lambda: s.run_device_loop(duration=1., max_steps=2)):
        with pytest.raises(ArithmeticError):
            call()
        assert s.steps == s.time == 0
        assert s.cumulative_accounting() == before
        np.testing.assert_array_equal(s.get_conservative_state(), start)
    t = s.create_solute_transport(.7)
    receipt = s.step_with_receipt()
    assert abs(receipt.defect()).max() < 1.e-14
    assert abs(t.advance(receipt, inflow=.7)["mass_error"]) < 1.e-11
    np.testing.assert_allclose(t.concentration(), .7)
    budget = s.cumulative_accounting()
    assert budget["boundary_inflow"] > 0 and budget["boundary_outflow"] > 0
    assert abs(budget["residual"]) < 1.e-11


def test_single_cell_drain_and_rewet(method):
    g = GridBuilder(extent=(0., 0., 1., 1.), base_size=1.).build(method=method)
    s = lake(g, "cpu")
    t = s.create_solute_transport(3.)
    s.set_source_rates(infil=100.)
    r = take_step(s, .01)
    assert r.face_volumes.size == 0 and s.get_water_depth()[0] == 0.
    assert t.advance(r)["exported"] == pytest.approx(1.2)
    s.set_source_rates(rain=.01)
    r = take_step(s, .01)
    with pytest.raises(ValueError):
        t.advance(r, maxiter=0)
    assert t.time_s == r.start_time_s
    assert abs(t.advance(r, inflow=2.)["mass_error"]) < 1.e-13
    np.testing.assert_allclose(t.concentration(), 2.)


@pytest.mark.parametrize("device", devices)
def test_discontinuous_solute_is_bounded_and_conservative(method, device):
    b = GridBuilder(extent=(0., 0., 1., 1.), base_size=.05)
    b.refine_points([(.425, .475)], cell_size=.0125, radius=.1)
    g = b.build(method=method, block_size=2)
    s = lake(g, device)
    initial = (g.centres[:, 0] < .4).astype(float)
    t = s.create_solute_transport(initial)
    r = take_step(s, .001)
    budget = t.advance(r, dispersion=.01)
    assert budget["limited_dispersion"]
    assert t.concentration().min() >= 0.
    assert t.concentration().max() <= 1.+1.e-12
    assert abs(budget["mass_error"]) < 1.e-11
    np.testing.assert_allclose(budget["inventory"], initial @ r.water_start.numpy(), atol=1.e-11)
