# Grid refinement

Use smaller cells near a point, river or polygon. Choose a graded
rectilinear grid or [local blocks and quadtrees](#local-blocks-and-quadtrees).
Each mesh is fixed for the run.

## Rectilinear grids

The default method grades whole rows and columns.
Use `max_cells` to limit the horizontal cell count before allocating the solver.
For structured coupling, build one grid and use its `solver_kwargs` for both solvers.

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

## Using one plan across solvers

`as_local_grid(plan)` accepts a rectilinear, block or quadtree plan built
by DarcyWarp, FloodWarp or RichardsWarp. You can pass the original plan
directly to either package's `create_local_solver`. To share one mesh for
surface and soil, pass the same returned view to both factories.

```python
from floodwarp import GridBuilder, as_local_grid

plan = GridBuilder(extent=(0., 0., 8., 4.), base_size=1.).build()
grid = as_local_grid(plan)
x, y = grid.centres.T
print(grid.n, grid.areas.sum(), grid.boundary_cells("north"))
```

The local solver uses **flat** fields. On a DIS plan, index
`row * plan.nx + column` preserves north-first row order. Flatten a DIS
field with `field.reshape(-1)`, or `field.reshape(layers, -1)` for soil.
Existing local plans keep their leaf IDs. Interior volumes are positive
east, north and down. The structured solver interface below still uses
south-first native arrays.

Both refinement benchmarks default to CPU. The CPU tracer iteration packs
the incoming donors once per interval, in the same order as the device
kernel. It reuses storage and checks convergence every four sweeps or at
the exact iteration limit. Use `--device cuda:0` to benchmark on NVIDIA hardware.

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
python -m benchmarks.refined_grid --device cpu --size 20 --steps 8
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
Adjacent levels differ by at most one. The initial mesh covers the
supplied extent, including partial edge tiles.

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
locations using `well_entries` and `line_entries`. Local solvers read leaf
order directly. For a FloodWarp local plan, `grid.solver_kwargs` supplies
the grid object to `create_overland_solver`.

Both local solvers can also use an unmasked block or quadtree grid
constructed by DarcyWarp. They derive the exposed lengths directly
from its internal faces, preserving the original leaf IDs.

### Active masks and transfers

To exclude cells, use `grid = parent.restrict(active)` before constructing
the solvers. Supply a Boolean vector in parent leaf order. Gather a field
with `values[..., grid.parent_ids]`. The compact grid keeps the original
extent and excludes inactive cells from volumes, line intersections and
internal flows. A line keeps its original chainage across a gap. In a
layered model the same plan mask applies at every depth.

Each exposed segment takes the boundary condition for its outward
direction, including the edges of holes. For a coarse cell with one
missing fine neighbour only half its face is exposed. Use
`grid.boundary_spans(side)` alongside `grid.boundary_cells(side)` for
the actual lengths. Split faces with too few neighbours to estimate
a tangential gradient use the normal half-cell resistances.

Remap between grids with a common outer extent. The overlap calculation
uses relative coordinates to preserve small cells at projected origins.
Uncovered target area contributes zero. Extensive transfers retain the
portion inside the common active footprint.

### Surface flow

```python
from floodwarp import GridBuilder, create_overland_solver

builder = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
builder.refine_points([(3.1, 3.4)], cell_size=.25)
grid = builder.build(method="blocks", block_size=2)
water = create_overland_solver(grid=grid, solver_method="hancock",
                               bed_elevation=0., manning_n=.025, device="cpu")
water.set_water_depth(.2)
water.set_source_rates(rain=1.e-5, infil=2.e-6)
tracer = water.create_solute_transport(1.)
receipt = water.step_with_receipt(remaining_time=.1)
budget = tracer.advance(receipt, inflow=.5)
print(receipt.duration_s, abs(receipt.defect()).max(), budget)
```

Use `grid=grid` for either `"blocks"` or `"quadtree"`, including a mesh
from DarcyWarp or RichardsWarp. Omit the raster dimensions and pass fields
in active leaf order. The following choices also work with
`create_local_solver(grid, solver_method=...)`.

| Method | Direct constructor | Spatial reconstruction and time update |
| --- | --- | --- |
| `"hancock"` or `"fv1_hancock"` (default) | `LocalHancockSolver` | MUSCL with an unsplit half-time predictor and one accepted flux |
| `"fv2"` | `LocalFV2Solver` | MUSCL at both stages of SSP-RK2 |
| `"fv1_muscl_euler"` | `LocalMUSCLEulerSolver` | MUSCL in space, first-order Euler in time |
| `"fv1"` | `LocalFV1Solver` | Piecewise constant hydrostatic reconstruction and Euler |

The MUSCL methods reconstruct surface elevation, bed and velocity. On
a split face the solver removes transverse variation from the directional
slopes and evaluates both traces at the subface midpoint. A blocked or
dry neighbour disables the affected directional slope. Traces at risk
of negative depth fall back to constant reconstruction. Choose
`limiter="adaptive"` (default), `"mc"` or `"minmod"`. Rainfall,
infiltration and Manning drag bracket the conservative flux update.
Rain and infiltration rates use m/s. The contact HLL flux and donor
limit are shared by the two cells on each subface.

Exterior sides default to reflective walls.
For example, `boundaries={"west": .4, "east": "free"}` imposes a stage
of 0.4 m on the west and allows one-way outflow on the east. Arrays for
a side follow `grid.boundary_cells(side)`. Use `cumulative_accounting()`
to inspect accepted rainfall, infiltration and open-boundary exchanges.

### Prescribed river inflow

Call `water.set_boundary_inflow(side="west", discharge_m3_s=10.)` to
replace the west boundary with 10 m³/s distributed by exposed length.
To feed only the channel, pass an array of face discharges in m³/s
ordered like `water.grid.boundary_cells("west")`. Use zero for a wall.
The array must be finite and nonnegative. A call replaces the whole side
and holds those rates until the next call. The total enters the
`boundary_inflow` account. See the [six-week river](six_week_flood.md).

With inward velocity positive, the inlet matches the outgoing characteristic
`u − 2√(gh)` to the inside state. Dry entry or a characteristic incompatible
with a subcritical root uses critical depth. Normal momentum flux includes
hydrostatic pressure. Inflow has no tangential momentum. For known
supercritical inlet states this single prescribed quantity cannot specify
depth and velocity independently.

### Normal-depth outlet

For a sloping channel, `water.set_boundary_normal_depth(side="east", friction_slope=0.0004)`
replaces that side with a one-way outlet. Each face uses the positive
Manning n of its interior cell. With outward velocity positive, the
solver matches `u + 2√(gh)` to the wide-channel relation
`u = √S × h^(2/3) / n`. It limits a steep rating to critical control and
passes outward supercritical states through unchanged. The rating assumes
a known energy slope and negligible downstream backwater. Use a prescribed
stage when the receiving water controls the level.

### Water-only stepping

For a mostly dry mesh use
`water.run_device_loop(duration=900., sparse=True)` on local Hancock.
The device counts every nonzero state, rain source, stage and inflow,
plus two rings of neighbours. Every forcing interval starts a fresh check.
If this footprint is empty or includes at least half the mesh, the solver uses
the full grid. The result reports `packs`, `active_cells` and `active_faces`
for the number of list builds and the final work sizes. The default is
`sparse=False`. Single steps with transport receipts always use the full grid.

The compact update initially advances the source and state cells plus
likely receivers. A neighbouring dry bed within 1.1 times the local
depth above the donor bed qualifies. That margin only affects performance.
Every face touching the list is still evaluated. If any mass flux crosses
its edge, the solver discards the trial before committing a transfer and
retries with both rings. In this wider mode, water reaching the outer ring
triggers another rebuild. After 128 accepted steps without such a signal
it tries the narrow list again. The [baseflow comparison](../validation/warp_efficiency_review/LEAF_COMPACT.md)
checks all seven state and accounting fields against the earlier method.

Use `budget, depth = water.cumulative_accounting(return_depth=True)`
to reuse the independent depth snapshot that was read for storage.

For FloodWarp blocks or quadtrees, `grid = grid.with_cell_ordered_faces()`
places faces of nearby cells together in memory. Choose this before
constructing flow and transport. The returned mesh has the same leaf IDs
and may have different interior face IDs. Use it consistently for all
face fields and receipts.

Use `remaining_time` for a single CFL-limited step, or `fixed_dt` to require
an exact interval and reject it if unsafe. For water alone,
`run_device_loop(duration=...)` batches CUDA graph launches. A failed call
restores water and accounting. Each MUSCL stage checks reconstructed
wave speeds against the local face width. Unsafe proposals retry on
device before publishing any transfer. Set `explicit_minimum_dt` and
`explicit_maximum_dt` at the overland factory or `minimum_dt` and
`maximum_dt` at the local factory. The local minimum defaults to zero
and permits a shorter final interval to hit the requested end time.
Local inertia, structures and particle tracking use structured grids.

On FV2 the receipt contains the half-weighted sum of both accepted
stage volumes. If the flow reverses, `counterflow_m3` retains the smaller
of the two opposing volumes. Gross positive and negative transfers are
`max(±face_volumes, 0) + counterflow_m3`. The solute, heat and sediment
solvers use both donors with either advection scheme. Choose the
[tracer order](#local-transport-and-verification) independently of the water solver.

Use RichardsWarp's `advance_local_infiltration` for layered soil.
The local grids can differ in cell size and layout. Give them the same
outer extent, active footprint and consistent terrain. The grid extra
provides the overlap mapping. Each overlap can infiltrate or return water
independently. Surface momentum leaves with the gross infiltrating volume.
Groundwater returns at rest. The surface receipt reports net infiltration
per cell, and cumulative accounting reports both gross directions.
See the [paired CPU benchmarks](https://github.com/Lincoln-Environmental/RichardsWarp/blob/dev/docs/cpu_refinement.md).

The default transfers actual prescribed infiltration. With `mode="head"` set surface infiltration
to zero and let the solver determine infiltration and return flow from
ponding and soil pressure. Both modes support paired solute and heat
states. Select the same `advection` on both sides of each pair. The
receipt separates `rainfall_m3` and `interface_m3` (positive
downward) from total injection and extraction. The cumulative ledger
counts infiltration and exfiltration separately.

### Local pressure and time steps

Local MUSCL–Hancock accepts two independent experimental options.
`implicit_gravity=True` solves for the change in water surface while
retaining both momentum equations. `subcycle_mask` assigns short steps to
a fixed region. For example, on the six-week case grid use

```python
from floodwarp import create_local_solver

fast = grid.widths[:, 0] <= 10.
water = create_local_solver(
    grid, solver_method="hancock", device="cpu",
    bed_elevation=bed, manning_n=roughness,
    implicit_gravity=True, pressure_preconditioner="packed",
    subcycle_mask=fast,
)
water.set_water_depth(depth)
stats = water.run_device_loop(duration=60.)
```

Both masks are boolean vectors in leaf order. Omit `subcycle_mask` for
one common time step. If supplied, it must leave some cells outside and
have at least one shared face. `pressure_mask` selects a subset of these
fast cells. By default the pressure solve covers every fast cell, or
all cells when a single step is used. Cells outside this selection
remain explicit. Face eligibility is recomputed on each trial. A steep
front, an exposed bed or a supercritical normal velocity uses the
original contact-HLL face and its CFL bound. A face can return to
implicit gravity as the flow changes. The two masks themselves stay
fixed until a new solver is built.

Each subface has one flux. The pressure matrix uses the actual face
span, centre spacing and cell area, including across a 2:1 transition.
The packed V-cycle approximates the inverse for PCG. Choose
`pressure_preconditioner="diagonal"` to remove the coarse levels.
Both paths check the true residual on the leaf equations before
accepting a step. NumPy builds the topology once. The evolving
state, pressure coefficients, Krylov vectors and multigrid operations
stay on the selected Warp device. CUDA needs support for conditional
graph nodes (CUDA 12.4 or later).

In a two-rate interval the small-step side computes all transfers across
the interface. It accumulates accepted water, momentum and both pressure
corrections. The other side uses these integrals exactly once and reserves
the water needed for its other outflows before funding interface transfers.
If an arriving wave makes the large step unsafe, the solver rolls back
the short steps and retries. `steps` and `max_steps` count synchronised
steps, while `substeps` counts the accepted shorter steps. The pressure
diagnostics report the number of rows, hierarchy levels, PCG iterations
and the largest true residual divided by its tolerance.

Two-rate stepping is for water-only intervals. A call to
`step_with_receipt` always takes a single common step, so transport
receives a single directed transfer per face. Use `sparse=True` only
with single-rate explicit water steps.

### Automatic switching on local meshes

Pass `auto_switch=True` with `implicit_gravity=True` to allow compact
explicit Hancock on a mostly dry mesh. To use two-rate packed pressure
during floods, supply the short-step mask as in the example above.
The [six-week case](six_week_flood.md) exposes this as `--integration auto`.

```python
water = create_local_solver(
    grid, device="cpu", bed_elevation=bed, manning_n=roughness,
    implicit_gravity=True, pressure_preconditioner="packed",
    subcycle_mask=fast, auto_switch=True,
)
water.set_water_depth(depth)
stats = water.run_device_loop(duration=900.)
print(stats["schedules"])
```

The decision uses a count of cells that would require explicit work,
including thin films, momentum, rain, stage or discharge boundaries
and two rings of neighbours. The denominator is the total leaf count.
The device builds the lists. The host reads four integers for the cell
and face counts, the skipped dry cells and an irregular-stencil flag.

* Each call starts from its current fields. The solver uses compact
  explicit when at most one eighth of the leaves are active. Otherwise
  it uses implicit stepping. Rain on every cell guarantees full coverage, so
  the solver skips list construction until the next forcing update.
* Water reaching the outer ring triggers a new decision before another
  explicit step. During implicit stepping with no rain or local rain,
  the solver checks again after every 32 accepted common steps. It
  returns to compact explicit at 10% or less. This gap limits repeated
  switching during a call. These are performance heuristics, independent
  of the wet/dry tolerance and pressure convergence checks.
* When the compact list still covers more than 10% of the mesh, the
  solver rebuilds it after 128 explicit steps to trim newly dry cells.
* A switch occurs after all short steps have synchronised. Both schedules
  share the same device state, ledgers and interval backup. A failed call
  rolls back the entire interval. An empty list requires only the clock
  kernels. A new call can reactivate the grid.

`schedules` reports the initial mode and subsequent changes. `elapsed_s`
and `step` are relative to the start of the call. `list_cells` includes
the safety rings. `packs` counts list builds, and `active_cells` and
`active_faces` describe the final schedule. The guarded work list can be
smaller than the footprint used for switching. Pressure and substep counters
cover only the parts of the call using those operations. Omit `sparse=True`
in automatic mode. The single-step transport receipt API is unchanged.

### Local Vulkan gauge histories

For steady forcing between changes, group observation times in one
`run_gauges` call on a local Vulkan solver. For example, from time zero

```python
record = water.run_gauges(
    times=[60., 120., 180.],
    gauges=[("depth", [7, 14]), ("hu", [7]), ("volume", [5])],
)
history = record["gauges"]
```

The four columns follow the supplied order, including repeated indices.
Times are absolute seconds, strictly increasing beyond the current time.
Depth in m and hu and hv in m²/s use cell IDs. The cumulative cell
ledgers `rain`, `infiltration`, `boundary_inflow` and `boundary_outflow`
use m³. `volume` uses face IDs and integrates signed discharge in m³ from
the beginning of this call. End a call at each forcing change and rebind
before continuing. Within one call only the final endpoint returns the
whole state. Intermediate samples come from the accepted device planes.

Each time remains a hydraulic endpoint, including CFL review and the
usual automatic schedule selection. The `max_steps` budget covers the
whole call. A failed window restores the state and face ledger at entry.
The reply includes `window_steps`, `window_seconds` (worker loop times),
and the combined step statistics. Use ordinary `run_device_loop` when
every window needs a full spatial field.

### Suspended sediment

Create the sediment state before the flow step to capture Manning shear
at both ends of the interval. The flow solver skips shear recording until
requested. The following continues the surface example.

```python
sediment = water.create_sediment_transport(
    .2, bed_inventory=.1, settling_velocity=.002,
    critical_shear_stress=1., erosion_coefficient=.0001)
interval = water.step_with_receipt(remaining_time=.05)
report = sediment.advance(interval, infiltration_transmission=0.)
print(report["suspended_mass"], report["bed_mass"], report["mass_error"])
```

Concentrations use kg/m³ and bed inventory uses kg/m². Half steps of
settling and erosion surround the transport step. Settling velocity is
in m/s. Erosion is limited by finite bed stock and scales with positive
excess shear relative to the critical stress. Supply `bed_shear_pa` to
override the endpoint mean. Infiltration carries the specified fraction
of local concentration into the soil. The rest stays mobile while wet
and deposits on complete drying. Exports include boundary outflow.
The hydraulic bed stays fixed. This tracer does not update a soil
sediment state.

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

Pass `mass_loading` to `tracer.advance` for additional mass per cell over
the accepted interval. A positive `dispersion` allows fixed exterior
concentrations, for example `dispersion_boundaries={"west": 0., "east": 1.}`.
On a heat state use `temperature_boundaries` for prescribed temperatures,
`power_w` for cell power and `heat_flux` for inward W/m² by side. Use one
thermal condition per side. The default volumetric `water_capacity` is
4.18 million J/(m³ K). Lateral heat flux uses the final water depth
times the exposed edge length. Top and bottom heat fluxes use plan area.
Prescribed temperatures apply to lateral faces.

For each scalar, `inventory + exported - supplied` is the mass or heat
balance error. `supplied` includes starting inventory and sources.
Prescribed boundary values add a source and an implicit removal. Read
their net effect from the balance. Replaying an unbalanced receipt or
one with a different mesh or clock fails before committing the tracer.

Local `create_solute_transport` and `create_heat_transport` default to
`advection="muscl"` for second-order advection in smooth wet regions.
Pass `advection="upwind"` to reproduce the previous implicit donor scheme.
For suspended sediment the same option affects the mobile mass between
bed exchanges. Use its report for the total export.

MUSCL first computes the implicit concentration `c*` using the accepted
water transfers. It reconstructs `(c_old + c*) / 2` with monotonized
central slopes. At a split face, both sides use the same subface midpoint.
For each direction, the gross water transfer times the difference between
this trace and the implicit donor gives a mass correction. A flux limiter
uses the two cells' available mass and concentration bounds. Each internal
correction enters the two budgets with opposite signs.

For full accuracy keep gross outgoing volume below half the starting
capacity and gross incoming volume below half the ending capacity.
Capacity includes stationary storage for heat. The correction tapers to
zero as either ratio rises from 0.5 to 1. An empty cell at either endpoint
uses implicit mixing on all its faces. Sharp fronts also engage the limiter.
Dispersion stays implicit. The second-order result applies to advection.

Use `tracer.exported_mass()` for external exports per cell from the last
accepted step, including any implicit boundary removal. MUSCL time-centres
advective withdrawals, so the final concentration times extracted volume
can give the wrong export. The per-cell exports sum to `budget["exported"]`.

Implicit upwind transport iterates nonnegative mixtures using accepted water
transfers. With diffusion, the solver uses the corrected split-face stencil.
If a corrected solute update becomes negative or exceeds the unforced
upper bound, the solver recomputes the interval with
the primary two-cell terms, retaining one conservative flux per subface.
The budget reports this with `limited_dispersion`. Reduce the interval or
increase `maxiter` if the linear iteration cannot converge. A failed transport
call can be retried with the same receipt. Individual water and transport
calls commit separately.

The fixed mesh and sparse face lists are built on the host. Warp keeps
flow and transport arrays on the selected device. CUDA uses block reductions
and graph replay for repeated operations. With conditional graph support
(CUDA toolkit and driver 12.4 or newer) and an iteration limit divisible
by four, the implicit mixing solver checks convergence on the GPU every
four sweeps. It reads the iteration count with the final budget. Other
configurations use host convergence checks.

### Checking accuracy and performance

The local tests run on CPU and the first CUDA device when available. The routine
run compares the default and upwind on the same 80-cell base resolution.
`--full-refinement` includes the 160-cell cases used in CI. Add `-s -k pulse`
to print water-volume-weighted absolute errors relative to the exact
tracer mass, plus the loss in peak concentration.

```sh
python -m examples.local_refinement
python -m examples.local_refinement --solver hancock --advection upwind
python -m examples.local_terrain --solver fv2
python -m pytest -q tests/local
python -m pytest -q tests/local --full-refinement
python -m examples.local_refinement --device cuda:0
python -m benchmarks.local_refinement --device cpu --size 20 --steps 8 --solver fv2
```

The benchmark excludes mesh construction, compilation and warmup. It
synchronizes before and after timing accepted water and solute steps.
Add `--tracer-only` to replay steady water transfers and time just the
tracer. Compare with `--advection upwind` on the same device and mesh.
Use `--device cpu` for a host run. The tests also cover cell-averaged
cosine diffusion and a discontinuous tracer crossing split faces.

The [pulse test](../tests/local/test_tracers.py) compares cell averages
with the analytical translation of a smooth unit pulse, integrated by
quadrature. Both schemes use identical accepted water transfers.
The surface velocity is 1 m/s and the duration is 0.2 s. The pulse
crosses two 2:1 transitions. At 160 base columns the CPU results were

| Mesh | MUSCL mean absolute error | MUSCL relative error | Upwind relative error | MUSCL peak loss |
| --- | ---: | ---: | ---: | ---: |
| Blocks | 0.000420 | 0.249% | 9.860% | 0.781% |
| Quadtree | 0.000433 | 0.256% | 10.067% | 0.796% |

The example checks convergence to the Ritter dry-bed dam-break solution
and releases a tracer into the moving water after one second.

The [masked terrain example](../examples/local_terrain.py) runs the
[Orton Bradley installation crop](../examples/purau/README.md) on
both meshes. It applies the supplied storm for 120 s over 18,975 m²,
opens north-facing edges and checks water and tracer balances. The
storm and boundary conditions are illustrative.

The smooth-wave test integrates the exact nonlinear shallow-water
characteristic solution over each leaf before shock formation. It moves
the crest across a 2:1 transition. With 80 and 160 base columns the
area-weighted mean absolute depth error fell from 6.36×10⁻⁵ to 1.55×10⁻⁵ m
for Hancock and from 1.12×10⁻⁴ to 3.03×10⁻⁵ m for SSP-RK2. These rates
apply to smooth flow. The dry-bed Ritter test separately checks convergence
at a wetting front, where limiting reduces the order.
