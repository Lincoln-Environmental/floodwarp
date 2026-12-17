"""Ritter dry-bed dam break, using a graded, flat, frictionless channel."""
import numpy as np
from floodwarp import RectilinearGrid, create_overland_solver


def run(n=80, method="hancock", device="cpu"):
    # Place x=0 exactly on a face and concentrate cells near the release.
    edges = 10. * np.sinh(1.5 * np.linspace(-1., 1., n+1)) / np.sinh(1.5)
    plan = RectilinearGrid(delr=np.diff(edges), delc=[1.25, .75], x_origin=-10.)
    h0 = (plan.x_centres < 0.).astype(float)
    solver = create_overland_solver(**plan.solver_kwargs, device=device, solver_method=method,
        explicit_minimum_dt=0., explicit_maximum_dt=.1, manning_n=0., bed_elevation=0.,
        active_mask=np.ones((2, n), bool))
    solver.set_water_depth(depth=np.tile(h0, (2, 1)))
    duration = 1.
    solver.run_device_loop(duration=duration)
    c = np.sqrt(solver.gravity)
    exact = np.clip((2. - plan.x_centres / (duration*c)) / 3., 0., 1.)**2
    depth = solver.get_water_depth()
    l1 = np.sum(np.abs(depth-exact) * plan.to_native(plan.cell_areas)) / plan.cell_areas.sum()
    return dict(cells=2*n, mean_error_m=float(l1), min_depth_m=float(depth.min()),
                volume_defect_m3=solver.cumulative_accounting()["residual"])


def dispersion_error(n, device="cpu"):
    """Maximum cell-average error for one closed, diffusing cosine mode."""
    edges = np.linspace(0., 1., n+1)
    edges += .05*np.sin(2.*np.pi*edges)
    dx = np.diff(edges)
    dy = np.array([.8, 1., 1.3])
    mode = np.diff(np.sin(np.pi*edges))/(np.pi*dx)
    solver = create_overland_solver(nx=n, ny=3, dx=dx, dy=dy, device=device,
        solver_method="hancock", explicit_minimum_dt=0., explicit_maximum_dt=.02,
        manning_n=0., bed_elevation=0., active_mask=np.ones((3, n), bool))
    solver.set_water_depth(depth=.4)
    initial = np.broadcast_to(1. + .5*mode, (1, 3, n))
    tracer = solver.create_solute_transport(initial, backend="warp", device=device)
    coefficient, duration = .002, .016
    for _ in range(16):
        step = solver.advance_transport(tracer, fixed_dt=duration/16, dispersion=coefficient)
        assert abs(step.transport.budget.mass_error) < 1.e-12
    np.testing.assert_allclose(solver.time, duration, rtol=1.e-12, atol=0.)
    concentration = tracer.snapshot()["concentration"]
    exact = 1. + .5*mode*np.exp(-np.pi**2*coefficient*duration)
    return float(np.max(np.abs(concentration-exact)))


if __name__ == "__main__":
    for count in (80, 160, 320):
        print(run(count))
    for n in (12, 24, 48):
        print(dict(columns=n, max_concentration_error=dispersion_error(n)))
