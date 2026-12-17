"""Analytical hydraulic and accepted-transport checks on asymmetric axes."""
import numpy as np
import pytest
import warp as wp

from examples.refined_flow import run
from floodwarp import create_overland_solver
from floodwarp.full_swe_reference import numpy_step
from floodwarp.diagnostics import compute_diagnostics

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable"))]
METHODS = ("fv1", "fv2", "fv1_muscl_euler", "hancock")
DX = np.array([.9, .65, .5, .7, .95, 1.2])
DY = np.array([.8, 1., 1.3])
AREA = np.outer(DY, DX)


def solver(method, device, bed=0., **options):
    s = create_overland_solver(nx=len(DX), ny=len(DY), dx=DX, dy=DY, device=device,
        explicit_minimum_dt=0., explicit_maximum_dt=.02, solver_method=method,
        active_mask=np.ones(AREA.shape, bool), manning_n=0., bed_elevation=bed, **options)
    s.set_water_depth(depth=.4-bed)
    return s


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
def test_lake_and_rain(method, device):
    bed = np.sin(np.arange(AREA.size).reshape(AREA.shape))*.05
    s = solver(method, device, bed)
    s.set_source_rates(rain=.003, infil=.001)
    s.run_device_loop(duration=.13)
    q = s.get_conservative_state()
    np.testing.assert_allclose(q[:, :, 0]+bed, .4+.002*.13, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(q[:, :, 1:], 0., atol=1.e-14)
    report = s.cumulative_accounting()
    np.testing.assert_allclose(report["rain"], AREA.sum()*.003*.13, atol=1.e-15)
    assert abs(report["residual"]) < 1.e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
def test_dry_break(method, device):
    coarse, fine = [run(n, method, device) for n in (80, 160)]
    assert fine["mean_error_m"] < coarse["mean_error_m"] < .035
    assert fine["min_depth_m"] >= 0.
    assert abs(fine["volume_defect_m3"]) < 1.e-11


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["fv1", "fv2", "hancock"])
def test_midpoint_water_and_mass(method, device):
    s = solver(method, device)
    s.set_water_depth(depth=.4+np.arange(AREA.size).reshape(AREA.shape)*.001)
    s.set_momentum(hu=.025, hv=-.01)
    s.set_source_rates(rain=.003, infil=.001)
    tracer = s.create_solute_transport(2., backend="warp", device=device)
    accepted = s.advance_transport(tracer, fixed_dt=.01, injection_concentration=2.)
    step = accepted.receipt.to_host()
    defect = AREA*(step.water_depth_end-step.water_depth_start-step.injection_depth+step.extraction_depth)
    defect += np.diff(step.qx_volume, axis=1)+np.diff(step.qy_volume, axis=0)
    np.testing.assert_allclose(defect, 0., atol=1.e-14)
    np.testing.assert_allclose(tracer.snapshot()["concentration"], 2., atol=1.e-12, rtol=0.)
    assert abs(accepted.transport.budget.mass_error) < 1.e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["markers", "walk", "sediment"])
def test_advection(kind, device):
    s = solver("hancock", device)
    s.set_momentum(hu=.04, hv=0.)
    types = np.zeros((len(DY), len(DX)+1), np.int32)
    types[:, [0, -1]] = 3
    s.set_boundary_type_qx(boundary_type=types)
    s.set_boundary_stage_qx(stage=np.full(types.shape, .4))
    kw = dict(backend="warp", device=device)
    if kind == "markers":
        t = s.create_particle_tracker([[.8995, .5]], **kw)
        step = s.advance_particles(t, fixed_dt=.01)
    elif kind == "walk":
        t = s.create_random_walk([[.8995, .5]], [.4], seed=82, **kw)
        step = s.advance_random_walk(t, fixed_dt=.01, inflow_concentrations={"xmin": 0., "xmax": 0.})
    else:
        t = s.create_sediment_transport(2., settling_velocity=0., **kw)
        step = s.advance_sediment(t, fixed_dt=.01, bed_shear_stress=0.,
                                  inflow_concentrations={"xmin": 2., "xmax": 2.})
        np.testing.assert_allclose(t.snapshot()["concentration"], 2., atol=1.e-12)
    if kind != "sediment":
        np.testing.assert_allclose(t.snapshot().positions, [[.9005, .5, .5]], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(step.receipt.to_host().qx_volume, np.broadcast_to(DY[:, None]*.0004, types.shape),
                               atol=1.e-15, rtol=0.)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_numpy_reference(mode):
    bed = .01 * np.cos(np.arange(AREA.size).reshape(AREA.shape))
    s = solver("fv1", "cpu", bed, bed_reconstruction="constant", execution_mode=mode)
    s.set_momentum(hu=.03, hv=-.02)
    u = s.get_conservative_state()
    args = {f"boundary_{name}_{axis}": np.zeros(shape, dtype)
            for axis, shape in (("x", (3, 7)), ("y", (4, 6)))
            for name, dtype in (("type", int), ("stage", float))}
    ref, _ = numpy_step(state=u, bed=bed, active=np.ones_like(bed, bool), manning=np.zeros_like(bed),
        dx=DX, dy=DY, gravity=s.gravity, dry_depth=s.dry_depth, dt=.01,
        rain_rate=0., infiltration_rate=0., **args)
    s.step(fixed_dt=.01)
    np.testing.assert_allclose(s.get_conservative_state(), ref, atol=1.e-14, rtol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduced", ["0", "1"])
@pytest.mark.parametrize("loop", [False, True])
def test_local_inertia(loop, device, reduced, monkeypatch):
    monkeypatch.setenv("OVERLANDER_REDUCE_MASS", reduced)
    bed = .003*np.sin(np.arange(AREA.size)).reshape(AREA.shape)
    rain = .001*(1.+bed)
    s = create_overland_solver(nx=len(DX), ny=len(DY), dx=DX, dy=DY, device=device,
        explicit_minimum_dt=1.e-6, explicit_maximum_dt=.01, solver_method="li",
        active_mask=np.ones(AREA.shape, bool), manning_n=np.full_like(bed, .03),
        bed_elevation=bed, track_cumulative_face_volumes=True)
    s.set_water_depth(.1-bed)
    s.set_source_rates(rain=rain)
    if loop:
        s.run_device_loop(duration=.03)
    else:
        for _ in range(3):
            s.step(fixed_dt=.01)
    ledger = s.cumulative_accounting()
    assert abs(compute_diagnostics(s)["mass_balance_residual"]) < 1.e-13
    np.testing.assert_allclose(ledger["rain"], np.sum(.03*AREA*rain), atol=1.e-14, rtol=0.)
    volumes = s.get_cumulative_face_volumes()
    defect = AREA*(s.get_water_depth()+bed-.1-.03*rain)
    defect += np.diff(volumes["cumulative_net_qx_volume_m3"], axis=1)
    defect += np.diff(volumes["cumulative_net_qy_volume_m3"], axis=0)
    np.testing.assert_allclose(defect, 0., atol=1.e-14)
    np.testing.assert_allclose(s.initial_volume, np.sum(AREA*(.1-bed)), atol=1.e-14)


@pytest.mark.parametrize("device", DEVICES)
def test_cosine_dispersion(device):
    from examples.refined_flow import dispersion_error

    coarse, middle, fine = [dispersion_error(n, device) for n in (12, 24, 48)]
    assert coarse > 3.5*middle and middle > 3.5*fine
    assert fine < 3.2e-7
