# Native solute, particles and sediment

FloodWarp owns and ships its solute, particle and suspended-sediment solvers.
They are imported from `floodwarp.transport`, `floodwarp.particles`,
`floodwarp.random_walk` and `floodwarp.sediment`. Installing the native package
installs the implementation; a universal solver checkout, package or path is
not needed. Its adapted-source notices and component licence texts are shipped
inside the wheel. FloodWarp's existing code remains AGPL-3.0-only.

## Supported hydraulic paths

The live API supports coarse Cartesian **HancockSolver/MUSCL-Hancock**, the
development factory/UI default, **FullSWESolver/FV1**, and
**FV2Solver/MUSCL-SSPRK2**. These classes provide accepted-water receipt API
version 1. Hancock dense/tiled execution, FV1 dense/sparse execution and FV2
are covered by native Warp CPU receipt and transport tests.

Local inertia, traditional/enhanced SGS, MUSCL–Euler, experimental
static blocks, culverts and other hydraulic structures are outside the live
receipt contract. Unsupported inherited methods reject before advancing flow.
No geometry, missing structural flux or temporal quadrature is guessed.

The hydrodynamic equations, boundary conditions, wet/dry rules, accepted time
step and native stability controls remain those of the chosen water solver.
Transport does not solve the water equations. Its physical inventory is
`mass = concentration * water_volume`, with native water volume equal to
`depth * dx * dy`. Solute conservation remains distinct from hydraulic storage.

## A live transient solute calculation

```python
import numpy as np
from floodwarp.solver_factory import create_overland_solver

flow = create_overland_solver(
    nx=20, ny=4, dx=2.0, dy=2.0,
    bed_elevation=0.0, manning_n=0.03,
    active_mask=np.ones((4, 20), dtype=bool),
    explicit_maximum_dt=0.1, device="cpu",
)
flow.set_water_depth(depth=0.2)
flow.set_source_rates(rain=0.002, infil=0.001)

solute = flow.create_solute_transport(
    initial_concentration=2.0,
    backend="warp",
    method="ssprk2",
    advection="muscl",
)
while flow.time < 1.0:
    accepted = flow.advance_transport(
        solute,
        remaining_time=1.0 - flow.time,
        injection_concentration=2.0,
        dispersion=0.01,
    )

print(solute.snapshot()["concentration"])
print(accepted.transport.budget)
```

The constructor derives the active mask, horizontal grid, actual initial water
volume and current clock directly from the native solver. Set the initial flow
state before constructing transport. `backend="numpy"` uses the reference
transport implementation on CPU; `backend="warp"` defaults to the native
hydraulic device. Explicit `device=` overrides remain available.

Native source rates are water rates. `injection_concentration` supplies the
concentration of water actually added during the accepted step, including rain.
`mass_loading_rate` is additional nonnegative solute mass per cell per second.
Infiltration removes local concentration using the **actual availability-limited
water extraction**, which can be less than the requested infiltration.
Advective inflow requires explicit concentrations on the physical sides that
receive water, for example `inflow_concentrations={"xmin": 1.0}`.
`dispersion_boundaries` is a separate diffusive concentration boundary mapping.

### Numerical and physical conventions

Arrays use `(nz, ny, nx)`, with increasing x east and increasing y north. The
native factories use local horizontal coordinates starting at `(0, 0)`; convert
map coordinates to this origin before releasing particles. Surface grids have
one layer and a bookkeeping z interval `[0, 1]`. This z interval is
not water depth and never supplies physical water inventory. Array factories
accept surface or three-dimensional fields where documented by each API.

Transport supports explicit SSP-RK2 with MUSCL or upwind advection and implicit
backward Euler, with conservative source, sink and dry-event accounting.
The default is SSP-RK2/MUSCL. NumPy and Warp implementations share the physical
operator and acceptance tolerances; the implicit Warp path uses native FGMRES.

Implicit CPU solute, coupled transport and suspended sediment use
`linear_preconditioner="auto"` to select a packed V-cycle. Use `"diagonal"`
for the original scaling. See [CPU transport](CPU_TRANSPORT.md) for the
supported paths, conservation checks and one-step measurements.

### Parallel diffusion cycle

For stationary diffusion on CPU or CUDA, select the parallel V-cycle explicitly.

```python
solver = TransportSolver(
    problem, backend="warp", device="cuda:0", method="backward_euler",
    advection="upwind", linear_preconditioner="warp_multigrid",
)
```

Use a fully active single-layer `StructuredGrid3D`, positive cell water volumes,
FP64 storage, zero face flow and diagonal dispersion with at least one
interior link. Other configurations raise an error when this option is requested.
The CPU and CUDA defaults are unchanged. Diagonal scaling can be cheaper for
weak diffusion. For stiff diffusion, compare complete solves including setup.

Both packed cycles use the same coarse operators. The parallel variant smooths
with damped Jacobi, gathers each coarse residual in one thread and keeps
corrections on device. It refreshes all shifted diagonals when the timestep
changes. FGMRES still applies the full face operator to check convergence.

Warp FGMRES batches both modified Gram–Schmidt passes into one coefficient
readback per Arnoldi column. Each FP64 reduction uses fixed groups of 256
values. CUDA sums across 32 lanes, so roundoff and convergence near a threshold
can differ from serial chunk sums. See the [timings and numerical controls](../validation/warp_efficiency_review/REPORT.md).

### Surface dispersion

For live surface receipts, scalar dispersion `D` means `diag(D, D, 0)` in m²/s.
Explicit diagonal coefficients and full symmetric horizontal tensors preserve
the x–y cross term. Set every vertical component to zero, for example:

```python
dispersion = np.array([
    [0.02, 0.005, 0.0],
    [0.005, 0.01, 0.0],
    [0.0, 0.0, 0.0],
])
```

Explicit nonzero vertical components reject rather than introducing vertical
surface motion. A constant `(3, 3)` array denotes a tensor; use full
`(1, ny, nx)` shape for an isotropic cell field when its two-dimensional shape
would be ambiguous. The generic `TransportProblem` API also supports genuine
three-dimensional grids and full three-dimensional tensors.

Pure water removal concentrates solute. Drying retains non-extracted solute
as residue; subsequent wetting can redissolve that residue. Hydraulic dry-depth
thresholds do not delete physical water or mass from the transport inventory.
Complete extraction can export the remaining dissolved mass. Hidden
dry-throughout injection/extraction cannot be represented by a single affine
water interval and is rejected; provide chronological resolved water intervals.
No decay, sorption or chemical reaction is implied by the passive-solute API.

## Accepted receipts and rollback

`flow.step_with_receipt()` performs an actual native step and returns an owned,
immutable `AcceptedHydraulicStep`. The receipt carries endpoint depths, actual
source increments and integrated face water volumes in m³. Hancock retains its
one accepted midpoint flux evaluation with quadrature weight **1**, bracketed
by the actual source half-steps. Its predictor reconstruction is not an
additional water transfer. FV2 retains both MUSCL/SSPRK2 stage contributions
with their half weights. Do not substitute final native discharge in m²/s for
these accepted integrated volumes.

Receipt API version 1 defines compatibility. The `source_revision` field records
provenance; consumers do not require one historical Git commit. A future schema
version must be handled explicitly.

When opposing FV2 stage fluxes would hide a within-step direction reversal,
the live helpers restore the entire hydraulic and transport states and retry
a shorter native step. A reversal is never silently cancelled into one net
transfer. Other errors also restore both states, then propagate. Budgets,
accepted counters, source ledgers, particle IDs and random-walk state participate
in the rollback. Ordinary hydraulic `step()` calls retain their original path.

### One hydraulic transaction for several consumers

Construct each consumer at the same native clock, then bind the selected
consumers with `flow.create_transport_transaction(...)`. One transaction
`advance()` takes **one hydraulic step**, distributes that same accepted
receipt, and commits every selected consumer together. A failure in the last
consumer also restores the earlier consumers, native water and forcing,
sediment bed stock, random-walk counters and IDs, and committed receipt history.

```python
markers = flow.create_particle_tracker(
    [[5.0, 3.0], [9.0, 5.0]], backend="warp", sink_policy="pass",
)
walk = flow.create_random_walk(
    [[5.0, 3.0], [9.0, 5.0]], [0.25, 0.75], backend="warp", seed=2026,
)
sediment = flow.create_sediment_transport(
    0.05, bed_inventory=0.2, settling_velocity=0.001, backend="warp",
)
transaction = flow.create_transport_transaction(
    solute=solute, particles=markers, random_walk=walk, sediment=sediment,
)
accepted = transaction.advance(
    fixed_dt=0.05,
    solute_options={"injection_concentration": 2.0, "dispersion": 0.01},
    random_walk_options={"dispersion": 0.01},
    sediment_options={
        "bed_shear_stress": 0.0,
        "infiltration_transmission": 0.0,
        "dispersion": 0.01,
    },
)
print(accepted.receipt.method, accepted.receipt.end_time)
print(accepted.solute.budget, accepted.random_walk.budget, accepted.sediment.budget)
```

At least one consumer is required; omitted consumers have `None` reports.
Each participating consumer keeps its own inventory and numerical settings.
The transaction does not exchange mass between solute, parcels and sediment.
The provider and consumer bindings are read-only; construct another transaction
at a common clock to change the participants. The equivalent module factory is
`floodwarp.transport.create_transport_transaction(flow, ...)`.

`solute_options` and `random_walk_options` accept dispersion, physical inflow
concentrations, dispersion boundaries, injection concentration and mass loading.
Solute also accepts `observation_cells`. Sediment accepts those fields plus
`infiltration_transmission`, `observation_cells`, and either
`bed_shear_stress` or `manning_n` with optional `water_density`. Ordinary marker
policies are configured at construction. Each consumer's own water-balance
tolerances remain in force, and the strictest participating FV2 reversal check
controls hydraulic shortening.

`transaction.receipts` contains committed receipts in chronological order;
`transaction.last_report` and `transaction.current_time` describe the latest
commit. `checkpoint()` and `restore(saved)` provide an explicit complete
rollback point for that transaction. Each single-consumer `advance_transport`,
`advance_particles`, `advance_random_walk` or `advance_sediment` helper still
takes one hydraulic step of its own.

Saved accepted receipts also support offline histories through
`floodwarp_receipt_interval`, `floodwarp_particle_interval` and
`floodwarp_sediment_interval`. If manually advancing several consumers from
these packets, the caller owns their collective checkpoints and restoration.
Model-level rainfall and boundary scheduling remains with `Model` or the caller;
convenience methods are available on `model.solver` and do not run a separate
forcing scheduler.
`step_with_receipt()` remains an explicit host export. The live Warp helpers
use the device receipt path described below.

## Resident Warp execution

Live solute, markers, random walks, sediment and shared transactions select
resident receipts automatically when every participating consumer uses Warp
on the hydraulic device. `device_resident=True` requires that configuration;
`device_resident=False` selects the explicit host/reference path. For a shared
transaction, set this option on `create_transport_transaction(...)`. The
single-consumer `advance_*` helpers also accept it.

`flow.step_with_device_receipt()` returns an owned `DeviceAcceptedHydraulicStep`.
Its endpoint states, source increments and signed/gross face transfers stay
on the device. `receipt.to_host()` explicitly exports the established host
receipt for analysis. Native capture and restore also have device versions:
`capture_device_state(slot=None)` and `restore_device_state(state=...)`.
A named slot reuses its allocation and overwrites that slot's previous saved
state. Omitting the slot produces an independent checkpoint.

The resident numerical path includes:

- Water-ledger checks, boundary/source conversion, affine water stages and
  full-tensor ADE coefficient, diagonal and stability-rate assembly.
- Conservative explicit and implicit transport updates and wet/dry inventories.
- Ordinary trajectory integration, parcel source enumeration, stratified births,
  tensor factors, random increments and deterministic replay state.
- Manning shear, erosion, infiltration filtration, settling and finite bed stock.
- Joint surface/subsurface exchange, fixed CSR assembly and signed donor changes.

Geometry, masks and sparse structure are prepared once. Each live controller
reuses its source, coefficient, trial and checkpoint buffers; random-walk
capacity grows geometrically as new parcels are required. Retained receipts
and requested reports own their historical arrays, so keeping a long receipt
history still consumes device memory. Accepted history is never overwritten by
scratch-buffer reuse.

`DeviceFlowInterval` is the public device packet for direct integrations. Its
water/source/face fields are FP64 Warp arrays on one device; cell order is
`(nz, ny, nx)` flattened, and dynamic tensors have shape `(N, 3, 3)`.
Scalar and fixed host configuration are uploaded during setup. Borrowed Warp
fields must remain unchanged until the consuming transaction completes.
`packet.to_host()` provides explicit interchange/output. `DeviceExchangeLinks`
holds fixed host-declared connectivity and device water volumes;
`links.with_volumes(...)` reuses the connectivity for subsequent intervals.
The joint solver accepts resident packets from either native package and
validates the imported geometry once.

Python still schedules native steps and retries, handles user forcing callbacks,
and reads compact acceptance, CFL and linear-solver diagnostics. Snapshot,
observation and receipt exports transfer only the output requested by the
caller. This is a resident field-data path, not a device-only Python controller.
Initial host geometry/configuration and explicit output remain host operations.

The resident tests run Warp CPU, block unexpected full-field downloads during
advancement, compare against the existing host preparation, and exercise
terrain tensors, wet/dry transitions, direction changes, late failure and exact
replay. They verify numerical behaviour and transfer boundaries; they do not
measure CUDA performance.

## Ordinary particle paths

```python
markers = flow.create_particle_tracker(
    [[5.0, 3.0], [9.0, 5.0]],
    backend="warp", sink_policy="stop",
)
accepted = flow.advance_particles(markers, fixed_dt=0.05)
print(markers.snapshot().positions)
```

Two-column xy release coordinates receive bookkeeping z=0.5. Three-column xyz
coordinates are also accepted. Ordinary paths use the accepted face water
transfers and changing water volumes. They represent passive advective markers,
without dispersion or a concentration budget. Optional `weights` are statistical
marker weights. The default sink policy terminates markers in distributed
extraction cells; `sink_policy="pass"` ignores that interception. Neither policy
estimates fractional captured solute mass or a subsurface particle trajectory.

Live stepping requires `direction="forward"`. Backward paths use a
`ParticleTracker(direction="backward")` and saved chronological receipts in
reverse order; the live hydraulic solver is never integrated backward. Markers
also carry status, cell ownership, source identifiers, release times and face
crossing counts.

## Mass-carrying random walks

```python
walk = flow.create_random_walk(
    [[5.0, 3.0], [9.0, 5.0]], [0.25, 0.75],
    backend="warp", seed=2026, particles_per_source=16,
)
accepted = flow.advance_random_walk(
    walk, fixed_dt=0.05, dispersion=0.01,
    injection_concentration=0.1,
)
print(accepted.transport.budget)
```

These are forward solute parcels with explicit masses, source births,
infiltration extraction, boundary export and dry-cell residue. Concentration is
reconstructed from mobile parcel mass divided by physical cell water volume.
Reflection and absorption are explicit diffusion-boundary choices. The
counter-based seeded sequence and particle identifiers are restored on failure,
so retrying the same accepted history is reproducible on the same backend.
Statistical sampling error remains distinct from exact mass accounting.

The live converter keeps surface scalar/tensor dispersion horizontal, leaving
existing parcel bookkeeping z unchanged. Source parcels may have distinct
bookkeeping z values without representing resolved vertical water structure.
The underlying random-walk operator supports symmetric positive semidefinite
tensor dispersion and checks unsupported coefficient/boundary combinations.
Use a sufficient parcel count and time/space refinement for a concentration
prediction; ordinary marker path tests do not establish random-walk convergence.

For a concentration-based initial release, construct `RandomWalkTransportSolver`
with `transport_grid(flow)` and use its `reset_concentration` method with
`water_volume=flow.get_water_depth()[None, ...] * flow.dx * flow.dy` and
`start_time=flow.time`.

## Suspended sediment and finite bed stock

```python
sediment = flow.create_sediment_transport(
    initial_concentration=0.05,
    bed_inventory=0.2,
    settling_velocity=0.001,
    erosion_coefficient=0.0001,
    critical_shear_stress=0.1,
    backend="warp",
)
accepted = flow.advance_sediment(
    sediment, fixed_dt=0.05,
    manning_n=0.03,
    infiltration_transmission=0.0,
    dispersion=0.01,
)
```

Concentration is kg/m³; `bed_inventory` is kg/m² of horizontal area; settling
velocity is m/s; the erosion coefficient is kg/m²/s; critical shear is Pa.
Settling and excess-shear erosion exchange mass conservatively with a finite
available bed inventory. The erosion law is
`E = M * max(tau / tau_critical - 1, 0)`, bounded by that stock. It is a cohesive
excess-shear closure, not a universal sediment-transport law.

Supply either explicit `bed_shear_stress` or explicit `manning_n`. The Manning
option estimates shear from the arithmetic average of the native starting and
ending public states. This is an endpoint approximation; refine hydraulic time
steps when flow changes quickly. It is not claimed to be FV2 stage quadrature.

`infiltration_transmission=0` keeps suspended particles in the surface domain
while water infiltrates; `1` exports local suspended concentration; an
intermediate fraction transmits that proportion. The generic packet calls the
non-transmitting removal channel `evaporation_volume`, meaning water-only
removal here, not physical evaporation. Retained sediment can settle, and
complete drying deposits remaining suspended mass into the bed. Rewetting alone
does not resuspend it: explicit erosion is required. No receiving subsurface
sediment store or filter-cake model is invented.

Hydraulic bed elevation remains fixed. There is no bedload or Exner morphology,
bed-armouring closure, multi-grain feedback, density feedback or turbidity-current
physics in this sediment API. Separate named instances can represent independent
grain classes. The convenience transaction accepts one sediment consumer;
coordinating additional classes remains with the caller.

## Shared surface/subsurface solute exchange

`CoupledTransportSolver` and `ExchangeLinks` implement one conservative joint
solute system over named domains. A shared hydraulic link has one signed water
volume and one donor concentration, producing equal and opposite mass changes.
An infiltration link is not also counted as an external surface extraction and
external subsurface injection.

Use `floodwarp_receipt_interval(..., linked_extraction_volume=...)` to reserve
the linked subset of actual native infiltration. It cannot exceed the accepted
extraction. A corresponding subsurface adapter reserves the receiving injection.
The complete native water receipt is validated before removing the subset;
each external-only packet closes only with its joint links. Pass the actual
signed exchange volumes once to `ExchangeLinks` and then
`coupled.advance(packets, exchanges=[links], record_exchange=True)`.

The native FloodWarp and RichardsWarp copies exchange explicit versioned grid,
flow and link payloads through `transport_payload()` and
`import_transport_grid`, `import_flow_interval`, `import_exchange_links`.
`CoupledTransportSolver` normalises these payloads before physical validation,
so either native package can own the joint solute solve without sharing Python
class identity or depending on a universal package.

The explicit `terrain_grid3d` payload preserves RichardsWarp's default terrain
slab, including its relative elevations, native face moments and elevation
datum. The joint Eulerian solve evaluates physical dispersion on those faces;
accepted shared water volumes are never multiplied by another slope factor.
This extension requires the corresponding RichardsWarp terrain receipt API 2.
FloodWarp's own surface grid and hydraulic methods retain their existing paths.

Accepted hydraulic coupling, interval scheduling and restoration of both water
models remain the caller's responsibility. All domains must describe the same
chronological interval, and gross-volume receipts must expose hidden reversals.
The joint solute solver checkpoints all its domains together. This API does not
create a new surface/subsurface flow scheduler or infer exchange volumes from
head differences.

## Verification and execution

Run the installed example:

```bash
python examples/run_native_transport.py
```

The explicit `__main__` parameters select Warp CPU and ten native steps.
It uses one default Hancock hydraulic instance and one transaction for solute,
ordinary paths, random walks and sediment. Rain and infiltration affect the
shared water history; uniform solute concentration, clock agreement, receipt
count and physical mass budgets are checked. Ordinary markers use
`sink_policy="pass"` so the demonstration retains their surface paths while
mass-carrying consumers apply their own extraction rules.

The native test suite checks exact Hancock dense/tiled, FV1 dense/sparse and
FV2 flow state equality with ordinary stepping, accepted source limits,
midpoint/RK quadrature, stage reversal retries, dry/rewet behaviour, uniform
translation, source/export mass accounting, shared last-consumer failure
rollback and exact random replay. Closed-form settling and finite-bed
exhaustion run on both NumPy and Warp CPU. Shared core tests cover Gaussian
ADE, tensor covariance, source/transport accounting and cross-copy schema
validation.

The `native-transport.yml` workflow builds the current development wheel,
installs only that native package and its dependencies, and runs the example
and tests outside the source checkout with isolated Python imports. Separate
CUDA tests are conditional on actual device availability. CPU results are not
CUDA verification or performance measurements. The repository's Python 3.14
dependency requirements remain unchanged by this integration.
