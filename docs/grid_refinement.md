# Rectilinear grid refinement

Use smaller cells near a point, river or polygon. A refinement extends through
whole rows and columns. The topology stays structured and fixed for the run.
Use `max_cells` to limit the horizontal cell count before allocating the solver.
For coupled models, build one grid and use its `solver_kwargs` for both solvers.

Install `python -m pip install -e ".[grid]"` for geometry features and polygon
intersections. Direct widths and overlap transfers only need the core installation.

```python
import numpy as np
from floodwarp import GridBuilder, RectilinearGrid

builder = GridBuilder(extent=(0., 0., 9., 7.), base_size=1.)
builder.refine_points([(3.5, 2.5)], cell_size=.4, radius=.25)
plan = builder.build(max_growth_ratio=1.4, max_cells=500)
source = RectilinearGrid.uniform(nx=9, ny=7, dx=1.)
elevation = plan.to_native(plan.remap(np.zeros((7, 9)), source=source))
from floodwarp import create_overland_solver

solver = create_overland_solver(**plan.solver_kwargs, solver_method="hancock",
    bed_elevation=elevation, manning_n=.03, active_mask=np.ones_like(elevation, bool),
    explicit_maximum_dt=.02, explicit_minimum_dt=0., device="cpu")
solver.set_water_depth(depth=.2)
solver.run_device_loop(duration=1.)
print(solver.cumulative_accounting())
```

## Coordinates and field transfers

* A plan uses DarcyWarp DIS ordering. `delr` runs west to east and `delc` north
  to south. The origin is the lower left in projected metres. Direct construction
  accepts `RectilinearGrid(delr=[1., .7, 1.], delc=[.8, 1.2])`.
* Native solver arrays run south to north. Use `plan.solver_kwargs` and call
  `plan.to_native(field)` once on each north-first field, including masks.
  It reverses the penultimate axis and also converts output back. Native widths
  `dx` and `dy` can independently be scalars or positive vectors of lengths
  `nx` and `ny`. Constant vectors take the scalar path.
* Transfer finite north-first fields with matching extents. The default overlap
  average preserves area-integrated depth. Use `extensive=True` to split cell
  totals such as volume or mass. Transfer mass and water separately before
  reconstructing concentrations. Explicitly classify masks and materials.
* Use `native_cell(x, y)` for a point source. `intersect_line` returns ordered
  north-first cell intervals along the line. `intersect_polygon` returns rows,
  columns and overlap areas. Particle x and y coordinates are relative to the
  lower-left corner. Subtract the map origin when releasing particles.
* Derivatives treat grid geometry as fixed. Rebuild solver and transport state
  after changing widths. Grid transfer does not migrate integrator histories.

## Surface flow and transport

Plan area is `dx[i] × dy[j]`. Integrated x-face volumes multiply the unit
discharge by the time interval and the local row height. Y faces use the
column width. The solver uses the smaller adjacent width for face stability
bounds and rescales reconstructed differences by the actual centre separation.

FV1, FV2, MUSCL–Euler and Hancock accept graded widths. Coarse local inertia
supports global stepping without structures. Subgrid geometry, local time
stepping and the experimental fixed-block FV1 mode require uniform spacing.
For array inputs, `terrain_from_array` reads `dy` in the supplied row order
and converts it with the elevation. An ordinary affine raster cannot store
unequal cell widths. Keep the two axes with exported array data.

Use FV1, FV2 or Hancock with native transport receipts. Their device stages
use local face lengths for solute, particles, random walks and sediment.
The existing transport restrictions on structures and execution modes still
apply. Use identical axes for native RichardsWarp surface and soil exchange.

## Checks and timing

Run from the checkout after installation.

```sh
python -m examples.refined_flow
python -m pytest -q tests/test_refinement.py tests/test_refined_flow.py tests/test_hancock_compact.py
python -m benchmarks.refined_grid --device cuda:0 --size 512 --steps 64
```

The example compares the depth after one second with Ritter's dry-bed solution
for a one-metre reservoir. With `c = sqrt(g × 1 m)`, depth in metres is
`clip((2 − x / (c t)) / 3, 0, 1)²`. The error is weighted by physical area.

The full SWE kernels reuse one on-device FP64 table of widths and slope
multipliers per axis. Coarse local inertia caches its centre distances and
face limits. Uniform grids use empty tables. The benchmark compares equal
cell counts and accepted step counts, reports graph use and host synchronizations,
and excludes compilation and graph capture. Use `--device cpu --size 20`
for a small smoke test.

The same example transports a cosine concentration in a closed one-metre
domain. It compares cell averages with the exact solution
`1 + 0.5 cos(π x) exp(−π² D t)`. Both packages use `D t = 0.000032 m²`.
Halving the nominal spacing should reduce maximum error by about four.

### CUDA resource checks

The benchmark defaults to Hancock. Pass `--method fv1` for sparse FV1 or
`--method li` for coarse local inertia. Measure these on the target GPU since
an additional kernel launch can matter on small grids.

On Warp 1.17.0 and the CUDA 12.9 assembler with `-O3 -arch=sm_80 -v`, reusing
one Riemann solve site for sparse interior and perimeter faces reduced the
forward kernel from 255 registers per thread to 158. The graded FP64 local
inertia loop launches x and y momentum separately, using 194 registers each
against 255 for the fused graded version. The assembler reported zero spill
loads and stores for these three optimized forward kernels. These are static
compiler measurements against the first graded implementation (52a1148a).
