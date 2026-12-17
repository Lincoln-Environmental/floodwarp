# Grid refinement

Use smaller cells near a point, river or polygon. Choose a graded
rectilinear grid or [local blocks and quadtrees](#local-blocks-and-quadtrees).
Each mesh is fixed for the run.

## Rectilinear grids

The default method grades whole rows and columns.
Use `max_cells` to limit the horizontal cell count before allocating the solver.
For coupled models, build one grid and use its `solver_kwargs` for both solvers.

Install `python -m pip install -e ".[grid]"` for geometry features and polygon
intersections. Direct widths and rectilinear overlap transfers only need the core installation.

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

## Local blocks and quadtrees

Install the `grid` extra. Local meshes keep a single fixed leaf per plan cell
and split a shared face wherever two fine cells meet a coarse neighbour.
A face joins levels differing by at most one. All cells are active. The
builder covers the supplied extent exactly, including partial edge tiles.

| `builder.build(method=...)` | Where refinement applies |
| --- | --- |
| `"rectilinear"` (default) | Graded widths spanning whole rows and columns |
| `"blocks"` | Uniform subdivision of each intersecting tile, plus balance tiles |
| `"quadtree"` | Intersecting leaves and any neighbours needed for 2:1 balance |

`block_size` counts base cells per tile edge and defaults to 4. A smaller
value confines block refinement more closely to the feature. The default
local cap is one million leaves per layer. `max_growth_ratio` applies only to
rectilinear grids. Choose one plan before allocating the solver.

Local fields follow leaf IDs. `grid.centres[:, 0]` is easting and
`grid.centres[:, 1]` is northing. Use `grid.areas` for volume calculations.
`grid.left` and `grid.right` index the upstream and downstream ends of the
positive coordinate direction, independently of the flow direction.
`grid.axis` is 0 for east and 1 for north. `grid.span` gives the length of each
shared face. `grid.disv()` includes the extra vertices on coarse cells.

Use `target.remap(field, source=source)` with common extents. This accepts
both north-first structured arrays and leaf vectors, with optional leading
dimensions. Set `extensive=True` for cell totals. Recompute well and line
locations using `well_entries` and `line_entries`. A local plan goes directly
into the local solver, with no row reversal or `solver_kwargs`.

### Surface flow

```python
from floodwarp import GridBuilder, LocalFV1Solver

builder = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
builder.refine_points([(3.1, 3.4)], cell_size=.25)
grid = builder.build(method="blocks", block_size=2)
water = LocalFV1Solver(grid, bed_elevation=0., manning_n=.025, device="cpu")
water.set_water_depth(.2)
water.set_source_rates(rain=1.e-5, infil=2.e-6)
tracer = water.create_solute_transport(1.)
receipt = water.step_with_receipt(remaining_time=.1)
budget = tracer.advance(receipt, inflow=.5)
print(receipt.duration_s, abs(receipt.defect()).max(), budget)
```

This opt-in solver uses first-order hydrostatic reconstruction, the HLL
flux, a shared donor draining limit, rainfall and infiltration in m/s,
and a semi-implicit Manning update. Each face transfers the same volume
between its two cells. Exterior sides default to reflective walls.
For example, `boundaries={"west": .4, "east": "free"}` imposes a stage
of 0.4 m on the west and allows one-way outflow on the east. Arrays for
a side follow `grid.boundary_cells(side)`. Use `cumulative_accounting()`
to inspect accepted rainfall, infiltration and open-boundary exchanges.

Use `remaining_time` for a single CFL-limited step, or `fixed_dt` to require
an exact interval and reject it if unsafe. For water alone,
`run_device_loop(duration=...)` batches CUDA graph launches. A failed call
restores water and accounting. This path is separate from the experimental
fixed-block raster solver. Higher-order reconstruction, local inertia,
structures, sediment and particles keep their existing structured paths.
For prescribed infiltration into layered soil, see RichardsWarp's
`advance_local_infiltration` and share the same grid object.

### Local transport and verification

Each water receipt stores starting and ending water volumes, gross injection
and extraction, and signed interior volumes in m³. Positive directions are
east, north and down. Horizontal faces appear layer by layer before vertical
faces. `defect()` downloads the closure error per cell for diagnostics.
Create a separate tracer for each species and advance each once per receipt.
`inflow` is the volume-weighted concentration of all incoming external water
in each cell. `dispersion` is a scalar diffusivity in m²/s, defaulting to zero.
Use `create_heat_transport(initial_temperature, solid_capacity_m3=...)`
for passive temperature with optional immobile, water-equivalent heat
capacity in m³ per cell. `temperature()` returns the signed field.
Heat budgets are in temperature times water-equivalent volume.

Implicit upwind transport iterates nonnegative mixtures using accepted water
transfers. With diffusion, the solver uses the corrected split-face stencil.
If the solute develops new extrema, the entire interval is recomputed with
the primary two-cell terms, retaining one conservative flux per subface.
The budget reports this with `limited_dispersion`. Reduce the interval or
increase `maxiter` if the linear iteration cannot converge. A failed transport
call can be retried with the same receipt. Individual water and transport
calls commit separately.

The fixed mesh and sparse face lists are built on the host. Warp keeps
flow and transport arrays on the selected device. CUDA uses block reductions
and graph replay for repeated operations. Run these checks from the checkout.

```sh
python -m examples.local_refinement
python -m pytest -q tests/test_local_refinement.py
python -m examples.local_refinement --device cuda:0
python -m benchmarks.local_refinement --device cuda:0 --size 64 --steps 20
```

The benchmark excludes mesh construction, compilation and warmup. It
synchronizes before and after timing accepted water and solute steps.
Use `--device cpu` for a host run. The tests include cell-averaged cosine
diffusion and a discontinuous tracer crossing split faces.
The example checks convergence to the Ritter dry-bed dam-break solution
and releases a tracer into the moving water after one second.
