"""Run the masked, 200 m Orton Bradley Park installation crop on local meshes.

The terrain, mask and illustrative storm come from examples/purau. See
purau/README.md, purau/provenance.json and THIRD_PARTY_NOTICES.md for
survey attribution and CC BY 4.0 licensing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from floodwarp import DEFAULT_LOCAL_ADVECTION, GridBuilder, create_local_solver, RectilinearGrid


def run(method, device="cpu", solver_method="hancock", advection=DEFAULT_LOCAL_ADVECTION):
    data = Path(__file__).parent / "purau"
    metadata = json.loads((data / "provenance.json").read_text())
    step, _, x0, _, _, y1 = metadata["transform"][:6]
    mask = np.load(data / "active.npy")
    terrain = np.load(data / "native_terrain.npy")
    times, rates = np.loadtxt(data / "rainfall.csv", delimiter=",", skiprows=1).T
    width, height = step*mask.shape[1], step*mask.shape[0]
    y0 = y1-height
    builder = GridBuilder(extent=(x0, y0, x0+width, y1), base_size=step)
    builder.refine_lines([[(x0+.3*width, y0), (x0+.7*width, y1)]], cell_size=step/4, buffer=step/2)
    parent = builder.build(method=method, block_size=2)
    # The supplied arrays are south-first. North is the positive y direction.
    ix, iy = np.floor((parent.centres-[x0, y0])/step).astype(int).T
    grid = parent.restrict(mask[iy, ix])
    assert grid.areas.sum() == mask.sum()*step**2
    raster = RectilinearGrid.uniform(nx=terrain.shape[1], ny=terrain.shape[0], dx=1.,
                                     x_origin=x0, y_origin=y0)
    bed = grid.remap(terrain[::-1], source=raster)
    flow = create_local_solver(grid, solver_method=solver_method, bed_elevation=bed, manning_n=.035, device=device,
                               boundaries={"north": "free"}, maximum_dt=.5)
    tracer = flow.create_solute_transport(advection=advection)
    exported = 0.
    dt = .5
    # The breakpoints of the supplied piecewise-linear storm align with dt.
    for t in np.arange(0., times[-1], dt):
        flow.set_source_rates(rain=np.interp(t+.5*dt, times, rates))
        # Keep the same integrated rainfall if a stage shortens the step.
        while flow.time < t+dt:
            water = flow.step_with_receipt(remaining_time=t+dt-flow.time)
            mass = tracer.advance(water, inflow=2.)
            exported += mass["exported"]
    volumes = flow.cumulative_accounting()
    expected = grid.areas.sum()*np.trapezoid(rates, times)
    defect = mass["inventory"]+exported-2.*expected
    assert flow.get_water_depth().min() >= 0.
    assert abs(volumes["rain"]-expected) < 1.e-10
    assert abs(volumes["residual"]) < 1.e-10 and abs(defect) < 1.e-9
    print(f"{method}  {grid.n} leaves  rain {expected:.6f} m³  outflow {volumes['boundary_outflow']:.6f} m³  "
          f"water error {volumes['residual']:.3g} m³  tracer error {defect:.3g} kg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--solver", choices=["hancock", "fv2", "fv1_muscl_euler", "fv1"],
                        default="hancock")
    parser.add_argument("--advection", choices=["muscl", "upwind"], default=DEFAULT_LOCAL_ADVECTION,
                        help="Tracer advection (default: %(default)s)")
    args = parser.parse_args()
    for method in ("blocks", "quadtree"):
        run(method, args.device, args.solver, args.advection)
