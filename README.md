# FloodWarp

**Development checkout: 0.2.0.dev0.** Main carries the v0.1.3 release within
the private repository; visibility remains with the owner. Experimental fixed-block FV1 and
its reconstruction investigations remain on dev, with their original evidence
and limitations. They are excluded from the main release artifacts. See
[development scope](docs/DEVELOPMENT.md), [static controls](validation/static_review/REPORT.md)
and [reconstruction investigation](validation/static_reconstruction_review/REPORT.md).

## Native Rust CPU hydraulics

Use `device="rust:cpu"` with `solver_method="hancock"` on structured
or refined local models. The worker advances complete intervals on a
persistent CPU pool. Four threads are the default. Use `threads=1` for
serial comparisons. No graphics driver is required.

Build the CPU wheel in the same Python environment as FloodWarp from a
sibling GPU Execution checkout with stable Rust and a system linker.

```sh
GPU_EXECUTION_NATIVE_WHEEL=cpu python -m pip install ../Gpu-execution
python -m pip install .
```

See [the CPU guide](docs/rust_cpu.md) for restart, sparse pressure,
subcycling, fixed-clock derivatives, measured scaling and model limitations.
The guide distinguishes matched solver comparisons from differences
caused by choosing another timestep or integration method.

## Direct Vulkan on structured Hancock models

See the [hydraulic qualification report](docs/VULKAN_HANCOCK.md) for
structured and refined execution, method selection, GTX 1050 and
four-thread CPU comparisons, timestep sensitivity and calibration.

Install the GPU Execution direct release wheel alongside FloodWarp. Build
it from the GPU Execution checkout with
`GPU_EXECUTION_NATIVE_WHEEL=direct python -m pip install .`.
NVIDIA Warp and the direct worker coexist in the same environment.

```python
from floodwarp.model import advance, create_model, diagnostics

model = create_model(terrain=terrain, device="vulkan:0", rainfall=1.e-5)
with model.solver as solver:
    solver.prepare()
    print(solver.execution_diagnostics())
    advance(model=model, end_time=60.)
    print(diagnostics(model=model))
```

The same device works with `create_overland_solver` and raster projects
using `RunConfig`. The worker starts on demand and stays resident between
output times. Native input validation and portable checkpoint arrays use
host memory. Read the accepted state through the public getters. Use
`capture_device_state` and `restore_device_state` within one plan, or
`save_checkpoint` and `load_checkpoint` for durable restarts across
backends. Changing knot times or boundary types replaces the plan. On
current workers, stage elevations, rainfall rates and spatial controls
can change in place. Use [accepted-clock trials](HYDRAULIC_ADJOINT.md#fixed-clock-vulkan-control-trials)
to compare control fields or initial conditions at the same output times.

Automatic explicit Vulkan execution selects indirect 8 by 32 tiles for large,
narrow wet columns spanning at least half the rows with up to a quarter
of tiles initially wet and no rain forcing. Otherwise it uses the dense
row-bounded schedule. Set `execution_mode="tiles"` or `"dense"` to
override. Call `prepare()` before inspecting the resolved mode. Switching
schedules preserves the hydraulic state and replaces the worker. A
device checkpoint belongs to the plan that created it. Checkpoints share
unchanged host copies of rates and boundary stages. Read outputs or save
a portable checkpoint before closing the solver.

This path supports explicit structured Hancock on uniform or graded grids,
contact HLL, velocity-extrapolated stages, exponential infiltration and
the standard limiter and timestep options.

On uniform square rasters, pass `implicit_gravity=True` to
`create_model` or `create_overland_solver` for experimental full-SWE
pressure projection. Use adaptive Hancock with the legacy CFL policy. As with explicit
execution, narrow wet columns can use indirect tiles. The same clock,
pressure links and cumulative exchange apply in either schedule.
The device can subcycle a small wet front ten times while projecting
smooth interior water. Set `local_switching=False` for whole-grid selection.
Unsuitable trials use explicit Hancock on the same Vulkan device.
Inspect `pressure_steps`, `local_steps`, `pressure_residual_fraction`
and `pressure_retries` in the interval report. The default remains explicit.

For hydraulic links pass the usual `structures` records. Circular and box
culverts, bridges and sharp or broad crests use FloodWarp's post-surface
transfer with shared donor and receiver limits. Call
`get_structure_diagnostics()` for discharge and cumulative volumes.
Restore a portable checkpoint with the same ordered structure definitions.
Fixed-flow, head-dependent and screw pumps retain their on/off state.
Use `set_pump_enabled` to change a control between advances. External
pump volumes are accounted for separately from open boundary flow.
Dense trajectories support passive opening derivatives. Pump controls
remain forward-only.
[Resident tangent and reverse actions](HYDRAULIC_ADJOINT.md#native-vulkan-trajectory-derivatives)
support dense explicit, global and locally projected trajectories. The structured
worker does not supply coupled transport stage receipts. Errors never
select a CPU solver. To check the worker and CUDA restart on hardware, set
`FLOODWARP_VULKAN=1 FLOODWARP_CUDA_RESTART=1` when running
`python -m pytest tests/test_vulkan_hancock.py`.

On a signed local mesh, use [Vulkan trajectory derivatives](HYDRAULIC_ADJOINT.md#signed-grid-vulkan-derivatives)
for single-rate Hancock with explicit or semi-implicit gravity. Subcycling
and automatic switching on this mesh support forward simulation only.
For a fixed single-rate method on Vulkan or Rust CPU, pass `sparse=True`
to `run_device_loop` to compact hydraulic work around wet cells and
active forcing. The pressure graph retains its full prescribed mask.
See the [river comparison](benchmarks/leaf_gtx1050.md#sustained-baseflow-with-compact-pressure)
for a case where explicit steps cost less per simulated minute.

[Grid refinement](docs/grid_refinement.md) covers graded rectilinear grids,
balanced blocks and quadtrees, active masks and conservative transfers.
Use `create_overland_solver(grid=grid, solver_method="hancock")` for local
MUSCL–Hancock or choose `"fv2"` for second-order Runge–Kutta stepping.
Local solute, heat and suspended sediment transport uses bounded MUSCL
by default. Pass `advection="upwind"` to retain the implicit donor scheme.
Run `python -m pytest -q tests/local` for the refinement checks.
The [cloud CPU benchmarks](https://github.com/Lincoln-Environmental/RichardsWarp/blob/dev/docs/cpu_refinement.md)
compare hydraulic and tracer error at a 1% target and exercise two-way
exchange between different surface and soil grids.
Install the `grid` extra for feature-based refinement. Run the
[Orton Bradley crop](examples/local_terrain.py) with rainfall and tracer,
or see the guide for local sediment transport and soil exchange.
The [six-week flood](docs/six_week_flood.md) includes a prepared 100 km²
quadtree, 5–20 m cells, a river hydrograph, five storms and hourly restarts.
See the [baseflow timings and GPU estimates](validation/warp_efficiency_review/LEAF_COMPACT.md)
for the compact explicit and automatic schedules.

The spatial UI is now also on main / v0.1.3. See the
[spatial UI guide](docs/UI_SPATIAL.md). Original v0.1.2 distributions are unchanged.

FloodWarp simulates rainfall-driven surface flooding on CPU and NVIDIA CUDA.
New models on dev use FP64 adaptive MUSCL–Hancock for the full shallow-water equations. The v0.1.3 release uses first-order FV1. Developed
by **Patrick Durney**. Copyright **Lincoln Agritech Ltd**. Software is
[AGPL-3.0-only](LICENSE); attributed elevation data retain CC BY 4.0.

FloodWarp was inspired in part by LISFLOOD-FP and has been validated against
LISFLOOD-FP ACC and FV1 results. Its Python/NVIDIA Warp solver implementation
was developed separately from the LISFLOOD-FP source code using established
published hydraulic methods. The independent implementation claim refers to
software implementation, not to invention of the underlying equations.
See [scientific influence and reference provenance](THIRD_PARTY_NOTICES.md).

**Release status (2 November 2026):** GitHub's latest published release is
[v0.1.3](https://github.com/Lincoln-Environmental/floodwarp/releases/tag/v0.1.3),
at `6a67851`, with the local UI and spatial inputs described below. The wheel
and source archive match that tag; main includes later evidence/documentation
updates. The repository remains private. Historical v0.1.0/v0.1.1 releases are
preserved. See [release status](docs/RELEASE_STATUS.md) and
[v0.1.3 release notes](docs/RELEASE_NOTES_v0.1.3.md).

| Method | Interface | Status and scope |
|---|---|---|
| Adaptive MUSCL–Hancock | Local UI and Python factories (also `solver_method="hancock"`) | Development default, FP64 contact-HLL with midpoint prediction |
| Semi-implicit gravity | Python factories with `implicit_gravity=True` | Experimental full shallow-water update for dense uniform square rasters and [local grids](docs/grid_refinement.md#local-pressure-and-time-steps) on dev |
| FV1 | Local UI, Python factories, native class | Fast first-order option, exact sparse scheduling, supports culverts through Python |
| FV2 and MUSCL–Euler | Local UI and Python factories | SSP-RK2 and spatial-reconstruction controls |
| LI | Explicit `solver_method="li"`, native class | Reduced-complexity local-inertial alternative; ordinary LI physical profile retained |
| Traditional SGS | Explicit LI Python configuration | Experimental common-stage subgrid geometry |
| Enhanced SGS | Explicit LI Python configuration | Experimental component-aware subgrid geometry |

FV1 and MUSCL–Hancock support [pump stations](docs/PUMPS.md) in Python and the local rainfall UI. The Python interface also supports [Hancock culverts, weirs and bridge openings](docs/HANCOCK_STRUCTURES.md) and [FV1 circular culverts](docs/FV1_STRUCTURES.md).

Static-mesh FV1, dynamic AMR, wavelets, mixed-precision FV1, surrogate and
coupled-model research are excluded. Numerical agreement with an independent
solver does not establish observed-event validation or grid convergence.
Read the [responsible-use guidance](DISCLAIMER.md) when interpreting results.
The installed-wheel CI job also installs a pinned public GPU Execution
direct release wheel from source. It runs small hydraulic comparisons on
Mesa Lavapipe with CUDA disabled, independently of performance qualification.
The job summary records both tested commits. Run the shared
`platform/check-lavapipe.sh` with the two installed wheels to reproduce it.
The explicit Lavapipe selector is for verification only. It never acts as
a fallback when a physical adapter is missing.

## Installation and tested environment

Use **Python 3.14** in a fresh virtual environment. From the v0.1.3 tag or
the `main` checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[ui]'
python -m pip check
```

Download the wheel from the [v0.1.3 release](https://github.com/Lincoln-Environmental/floodwarp/releases/tag/v0.1.3),
then use `python -m pip install './floodwarp-0.1.3-py3-none-any.whl[ui]'`.
Private-repository downloads require authorised access. Historical v0.1.1 downloads do not include this UI.
`python -m pip install .` installs just the numerical core. UI and raster/plot
packages are optional; ordinary solver imports do not require them. Numerical
pins remain NumPy 2.3.5, SciPy 1.16.3, Numba 0.67.0 and Warp 1.17.0.

Release testing covers Linux x86-64, Python 3.14.7, CPU and NVIDIA RTX 4070 Ti
SUPER. Other platforms require compatible Python 3.14 dependencies and local
validation. CUDA wheel use needs a compatible NVIDIA driver, not a separate
system CUDA toolkit. No prepared-model installation or external solver
executable is required. See [development guidance](docs/DEVELOPMENT.md).

The opt-in research solver `solver_method='fv2'` uses MUSCL reconstruction and SSP-RK2 with contact-HLL. Its analytical tests, GPU costs and Orton Bradley storm comparisons are documented in the [FV2 investigation](validation/fv2_review/REPORT.md).

On dev, `create_overland_solver` and `create_model` accept `implicit_gravity=True`
for slow flow in deep water. This keeps both momentum components and their
advection. On uniform square rasters, small wet fronts can take shorter explicit
Hancock steps while the surrounding water uses one pressure solve. The
solver checks the band on every trial and can switch the whole raster
back to explicit Hancock. Set `local_switching=False` for the earlier
whole-grid switch. Omitting both options keeps default explicit Hancock.
See the [Warp CPU timings and accuracy checks](validation/warp_efficiency_review/IMPLICIT_DEFAULT.md).

On a quadtree or block grid, use `create_local_solver(grid, implicit_gravity=True)`.
Local Hancock can pack the pressure solve into a channel corridor and
substep refined cells while the wider plain takes longer explicit steps.
The [100 km² crest benchmark](validation/warp_efficiency_review/LEAF_PRESSURE.md)
compares these options against the optimised explicit solver.
Set `auto_switch=True` with implicit gravity to use compact explicit
steps as the plain dries. The [switching benchmark](validation/warp_efficiency_review/LEAF_SWITCHING.md)
follows two wetting and drying cycles on the same mesh.

For localized rain and narrow channels
try explicit Hancock with `execution_mode="tiles"` separately. See the
[full solver comparison](validation/warp_efficiency_review/FULL_SWE.md)
for the timing, accuracy and GPU validation limits.

## Native transport on dev

Implicit CPU transport uses a packed V-cycle by default. See the
[solver controls and numerical checks](docs/CPU_TRANSPORT.md).
For a stationary FP64 diffusion layer, Warp also offers an opt-in
[parallel multigrid preconditioner](docs/NATIVE_TRANSPORT.md#parallel-diffusion-cycle)
on CUDA and CPU.

Live Warp transport now keeps accepted water receipts, coefficient assembly,
solute and particle state, sediment exchange and rollback buffers on the
hydraulic device. Shared transactions select this path automatically for Warp
consumers; `device_resident=False` retains the host reference path. See the
[resident execution guide](docs/NATIVE_TRANSPORT.md#resident-warp-execution).

The development package owns conservative transient solute transport, ordinary
particle paths, mass-carrying random walks and finite-bed suspended sediment.
Import `floodwarp.transport`, `floodwarp.particles`, `floodwarp.random_walk` or
`floodwarp.sediment`; no universal solver checkout or installation is required.

Live coupling supports the development **Hancock default**, **FV1** and
**FV2 SSP-RK2** native solvers. Actual limited face/source volumes drive
transport. Hancock retains one full-weight midpoint flux evaluation and its
native source half-steps; FV2 retains both RK contributions and reversal
checks. Hancock dense/tiled, FV1 dense/sparse and FV2 paths are tested on Warp
CPU. Local inertia, SGS, MUSCL–Euler, static blocks and structure links remain
outside this live transport API.

Use `flow.create_transport_transaction(solute=..., particles=...,
random_walk=..., sediment=...)` to advance selected consumers from **one
accepted hydraulic step**. Its `advance()` accepts separate options for each
consumer and restores water, all participating consumers, source/bed ledgers,
random state and receipt history if any part fails. The existing individual
advance helpers each take one water step of their own.

See the [native transport guide](docs/NATIVE_TRANSPORT.md) for direct solver
methods, physical units, coupled surface/subsurface packets and supported
numerical scope. The standalone [native example](examples/run_native_transport.py)
advances all four consumers in one default Hancock transaction using only the
installed FloodWarp package.

## Launch the local interface

```bash
python -m floodwarp.ui
```

Open **http://127.0.0.1:8765**. Choose local files using Browse or enter their
paths; select an existing output parent and press **Validate & preview**, then
**Run**. Execution happens in a worker process. The page shows simulated and
wall time, status, logs, outputs and a maximum-depth preview. Refreshing does
not start another run.

![Orton Bradley terrain and explicit coastal stage contacts on OpenStreetMap](docs/ui-orton-map.png)

The development UI supports rainfall-driven full-SWE methods with uniform or spatial Manning roughness,
uniform/spatial constant-capacity or spatial exponential infiltration,
CPU/automatic/specific CUDA devices and Closed/FREE/explicit constant-stage
boundaries. OpenStreetMap streams the viewed basemap behind local terrain,
domain and maximum/final-depth overlays. No coastal stages are inferred.
Hancock starts in dense mode and uses CUDA graphs on supported devices.
[Current UI guide](docs/UI_SPATIAL.md) explains spatial inputs, boundary face
CSVs, map behaviour and replay; [the earlier guide](docs/UI.md) records v0.1.2.

Select **Load Orton Bradley setup** to reproduce the original FV1 preset. It uses the archived 5 m inputs, including spatial roughness, original exponential soils,
rainfall scaling and 212 explicit coastal contacts. It previews the setup and
waits for Run; the 72-hour event never starts automatically. Otherwise choose
the archive directory with Browse. The small synthetic control remains available.

## Prepare inputs

- **DEM:** single-band, north-up projected-metre GeoTIFF; metre elevations and
  an explicit vertical datum. Elevations and resolution are preserved.
- **Domain:** all valid DEM cells, an aligned binary GeoTIFF, or valid polygons
  in one GeoPackage layer / declared-CRS GeoJSON. Polygons are transformed to
  DEM CRS and rasterised on its grid with `all_touched=False`. Intersect with
  valid DEM cells; empty domains fail. No terrain resampling or conditioning.
- **Rainfall hyetograph:** CSV headed `time_h,rainfall_mm_h`, at least two finite
  increasing nodes starting at zero, non-negative intensities and a final zero
  node by default. An explicit finite-support option ends the event at its last
  node even if nonzero, retaining the native zero-rain recession. Linear
  interpolation within the event is unchanged. Duration
  must cover the entire event. River discharge is not rainfall.
- **Distribution:** uniform multiplier 1 or an aligned dimensionless spatial
  scaling GeoTIFF. Local rainfall = hyetograph × multiplier. Finite non-negative
  active-cell values are required; zero is valid. No normalisation.

- **Roughness/infiltration:** uniform values or aligned spatial GeoTIFFs.
  Manning n is positive; capacity/f0/k are non-negative, fd is positive and
  f0 ≥ k. Rate-map units are explicitly mm/h or m/s; fd is metres.
- **Boundaries:** Closed/FREE presets, or a CSV `axis,row,col,type,stage_m`
  selecting exact domain faces. Absolute stages require the DEM vertical datum;
  unlisted interfaces stay closed. Download a closed-face template after validation.

Raster fields must match DEM CRS, transform, shape and cell size and cover the
active domain. The [input guide](docs/INPUTS.md) covers row orientation, datum,
forcing, infiltration, boundaries and checkpoint identity.

## Run a small example and find results

The Orton Bradley preset selects the matched benchmark profile explicitly:
original SI rainfall nodes and finite event support, spatial exponential soil,
absolute coastal stage 0 m NZVD2016 and discharge-extrapolated stage momentum.
These differ from ordinary defaults. It is a substantial 72-hour design event,
not observed-event calibration. Hourly checkpoints avoid minute-by-minute full
restart IO; diagnostics remain at 60 s.

In the UI, click **Load small synthetic example**, choose an output parent and
Run. The installed distribution includes a tiny DEM, binary domain, polygon,
scaling map and rainfall CSV. Its 120 s run includes a 72 s event and recession.
`python -m floodwarp.ui_example` copies those inputs to `floodwarp-example` for
editing. The UI creates a distinct `floodwarp-<timestamp>-<suffix>` directory.

Results include `maximum_depth.tif`, `final_depth.tif`, `water_balance.csv`,
`boundary_flow.csv`, `checkpoint.npz`, detailed logs and `run_config.json` with
input checksums and resolved numerical/device/source provenance. GeoTIFFs
preserve the DEM grid, CRS, mask and metre units. Boundary-flow time series are
**aggregate boundary flows**, not a selected river outlet. Maximum-event maps
are distinct from simultaneous final depth. Checkpoints are saved after each
completed diagnostic interval; full depth snapshots are not accumulated.

From a source checkout, `python -m examples.run_synthetic` runs the development default alongside explicit FV1 and LI controls. `python -m examples.run_purau` is the historical **200 m Orton
Bradley installation crop**; the name does not identify the actual Purau
catchment. [run_direct.py](examples/run_direct.py) is the editable own-DEM example using the development default. These examples write to `outputs/` and reach their exact final time.

## Equivalent Python API

The same reusable runner works without the browser:

```python
from pathlib import Path
from floodwarp.ui_runner import RunConfig, create_run_directory, execute_run


if __name__ == "__main__":
    output_parent = Path("outputs")  # Create or choose an existing directory.
    config = RunConfig(
        dem="floodwarp-example/dem.tif",
        domain_mode="raster", domain="floodwarp-example/domain.tif",
        rainfall_csv="floodwarp-example/rainfall.csv",
        output_parent=str(output_parent), vertical_datum="local",
        duration_s=120., interval_s=30., device="cpu", boundary="free",
    )
    output_parent.mkdir(parents=True, exist_ok=True)
    output = create_run_directory(parent=output_parent)
    execute_run(config=config, output=output)
```

`prepare_run` and `create_run_model` expose the resolved inputs and ordinary
`floodwarp.model` object. `create_model(terrain=terrain)` and
`create_overland_solver(...)` select adaptive Hancock on dev. New FV1
models use limited-linear bed reconstruction and the source-aware trace
CFL envelope. For the v0.1.2–v0.1.3 numerical profile, select
`solver_method="fv1", bed_reconstruction="constant"`.
See [restart compatibility and numerical options](docs/INPUTS.md).
Pass `solver_method="li"` for LI, or use native `LocalInertialSolver`.
FV1 defaults to exact sparse execution; `execution_mode="dense"` retains the
reference. Existing checkpoints retain their formulation identity; incompatible
loads fail. SGS callers must explicitly select LI.

### Pump stations

Pass `structures` to `create_model` or `create_overland_solver`. Use `type="pump"`
for constant flow or a head–flow curve and `type="screw_pump"` for a screw
with speed, displacement and partial filling. Each station can lift water
into another cell or discharge out of the domain. The [pump guide](docs/PUMPS.md)
covers controls, units, JSON, diagnostics and the one-hour [two-station
example](examples/pump_stations.py).

### FV1 surface-water intakes

Pass `intake_cells=[(row, column), ...]` to `FullSWESolver` or the FV1
factory. Use distinct active cells, with row zero at the southern edge.
For sustained abstraction, configure a meter before the first step. The
following example sends up to 2.5 L/s to a zone, with 75% reaching one field.
Supply rates in m³/s. The optional supplement is an external water source
which the caller must fund and account for.

```python
meter = solver.configure_intake_distribution(
    intake_groups=[0], delivery_cells=[[1, 2]], delivery_groups=[0])
meter.stage(rate_m3_s=[.0025], min_depth_m=[.10],
            demand_m3_s=[.0025], supplement_m3_s=[0.], shares=[.75])
solver.run_device_loop(duration=3600.)
receipt = meter.receipt()
```

Group IDs run consecutively from zero. Give one rate and reserve per intake,
gross demand and supplement limits per group, and one delivery share per
distinct active field. Shares in each group sum to at most one. On every FV1
step, rain, infiltration and evaporation act first. Intakes share the remaining
demand according to wet capacity. A supplement covers any shortfall up to its
rate limit. Delivery follows routing, adds water at rest and counts in the
surface source ledger (`rain`). The first step on dry terrain also respects a
wave-speed limit based on the maximum delivery rate. Water delivered or routed
to an intake is available on the following step.

Read `withdrawn_m3`, `removed_depth_m`, `minimum_depth_m` and `peak_m3_s`
per intake and `supplement_m3` per group. Calling `stage` begins a new receipt
window while preserving cumulative abstraction. File and device checkpoints
include the current window. Restore the same group and cell topology.

For a single instantaneous withdrawal on a solver without a meter, give one
gross volume in m³ and one retained depth in metres per intake.

```python
receipt = solver.withdraw_surface_water(requested_m3=[1.5], min_depth_m=[0.10])
available_for_delivery = receipt["withdrawn_m3"][0]
```

Only the stored water above the reserve is available. A Warp thread removes
the representable volume at each intake, scaling momentum to retain velocity
and clearing momentum at the dry threshold. The receipt gives
`initial_depth_m`, `remaining_depth_m` and `withdrawn_m3`. The call leaves
the clock unchanged. The caller controls rates and may limit each request
to the rate times the interval duration. Later routing and evaporation can
take the depth below the reserve.

Capture state before withdrawal and restore it before each trial replay.
Host, device and file checkpoints retain the cumulative volume per intake
in `abstraction_m3`. The volume appears separately as `abstraction` in
`cumulative_accounting()`. This FV1 operation supports water-only runs.
Transport receipts cannot yet represent the mass removed by an intake.

## Validation and performance evidence

The [spatial UI verification](validation/ui_spatial_review/MAIN.md) records the
promoted main source and its checks separately from the retained dev results.
The [current evidence index](validation/README.md) separates analytical controls,
independent FV1 comparisons, sparse/dense parity, restart tests and scientific
limitations. [v0.1.2 verification](validation/release_v0.1.2/REPORT.md) distinguishes
new interface/default/packaging checks from retained numerical evidence.

Install the source test dependencies with `python -m pip install '.[test,ui]'`.
Run `python -m pytest -q` for the suite or `python -m pytest -q tests/transport`
for native transport. Keep the suite within 200 collected cases, counting each
parameter combination. Prefer an independent reference or a reproducible
failure over another combination of settings.

Run `python -m pytest -q -s tests/local -k pulse --full-refinement` to see
MUSCL and upwind errors against the same translated pulse on two grid sizes.
Shared device cases use CUDA when available. Set `CUDA_VISIBLE_DEVICES=""`
for CPU. Set `OVERLANDER_TEST_FULL_SWE_CUDA=1` for the optional FV1 CUDA
checks. Run the high-datum case separately with
`FLOODWARP_PRECISION=mixed python -m pytest -q tests/test_local_inertial.py -k high_datum`.

The release baseline already contained the verified modified sparse FV1 path:
**1512.372 s** hydraulic time versus **1641.957 s** released sparse and
**1906.106 s** dense in the matched 72-hour Orton Bradley event, with all 72
hourly state checks and 1,570,053 accepted steps agreeing. These are single
completed-event timings, distinct from repeated short saved-state controls.
[Complete comparison](validation/sparse_modified_event_review/REPORT.md).
Historical tags, assets, checksums and numerical datasets are preserved.

## Orton Bradley Park — complete 5 m model domain

**Orton Bradley Park, Banks Peninsula, Canterbury, New Zealand**: the entire
established **1123×843 raster at 5 m**, with **559,985 active cells**. Raster
footprint is 23.667225 km²; active hydraulic area is 13.999625 km². These are
model-domain measurements, not a claim of complete geographical catchment
coverage. Coordinates are NZTM2000 / EPSG:2193; elevations are metres NZVD2016.

![Orton Bradley Park — 5 m model terrain](examples/orton_bradley/figures/orton_bradley_dem.png)

*Research demonstration only — not an official flood-hazard assessment.
Independent site-specific validation is required before decision-making.*

Download the [complete data and reproduction archive](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_v0.1.0.tar.gz),
[full DEM GeoTIFF](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_dem_5m.tif),
[FV1 maximum-depth GeoTIFF](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_floodwarp_fv1_max_depth_5m.tif)
and [checksums](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/SHA256SUMS).
The [demonstration guide](examples/orton_bradley/README.md) links reference,
LI, signed-difference, extent and hydrograph products. Assets need authenticated
access until the owner changes repository visibility to public.

## Maximum inundation and independent comparison

The retained completed **72-hour** runs use matched terrain, rainfall, soil and
coastal contacts. Each maximum map is the greatest depth at each cell over the
event, not the final depth. The signed map is FloodWarp FV1 maximum minus
LISFLOOD-FP FV1 maximum, not the maximum instantaneous difference. All GIS
products use the exact DEM grid and physical mask, with zero FP64 active-cell
conversion error.

![Full-domain maximum-depth and extent comparison](examples/orton_bradley/figures/orton_bradley_fv1_comparison_001m.png)

*Research demonstration only — not an official flood-hazard assessment.
Independent site-specific validation is required before decision-making.*

FV1 maximum-envelope RMSE is **0.001435 m**, maximum absolute difference is
**0.119908 m**, and maximum-event extent IoU is **0.998711 at 0.01 m** and
**0.995776 at 0.10 m**. Final-depth RMSE is 0.0002405 m; final wet-union RMSE
is 0.003930 m using a 0.001 m wet-union threshold. These distinct metrics are
recomputed from checksummed arrays. The [0.10 m map](examples/orton_bradley/figures/orton_bradley_fv1_comparison_010m.png)
and [quantitative report](examples/orton_bradley/COMPARISON.md) include signed
extrema, false-positive/negative areas, source/export differences and balances.

## Current FV1 runtime and timestep metrics

The native modified-sparse FV1 implementation used by v0.1.3 matches the
retained measured runtime modules byte-for-byte. The following is **retained
completed-event evidence**, not a new timing run of the UI or latest package:

| Matched 72-hour FV1 implementation | Hydraulic [s] | Recorded component [s] | Accepted steps |
|---|---:|---:|---:|
| Modified sparse — implementation used by current main | **1512.372** | **1599.164** | **1,570,053** |
| Released v0.1.1 sparse — historical | 1641.957 | 1742.796 | 1,570,053 |
| Dense reference — historical | 1906.106 | 2007.819 | 1,570,053 |
| Independent LISFLOOD-FP FV1 — historical | 1403.559 | 1486.865 | 816,514 |

For the retained modified-sparse run, accepted dt min/mean/max is
**0.0000648312 / 0.1650899683 / 1.0 s**. Actual final time is **259,200 s**.
The source identity and exact values are recomputed from the frozen lossless
record in [current metric provenance](docs/RUN_METRICS.md). All 72 hourly
comparisons and final native arrays match the retained dense/sparse controls.

These are single completed events on RTX 4070 Ti SUPER. Component timers have
different diagnostic/checkpoint scopes and are not directly interchangeable
with UI worker wall time. There is no new full-event timing or speedup claim.
New UI runs now expose their **own** accepted steps, timestep min/mean/max,
hydraulic time and separately measured worker wall time, saving `metrics.json`
and streamed interval statistics in `runtime.csv`.

## Historical full-event hydrographs

![Full 72-hour hydrographs and peak detail](examples/orton_bradley/figures/orton_bradley_hydrographs_72h.png)

*Research demonstration only — not an official flood-hazard assessment.
Independent site-specific validation is required before decision-making.*

| Original retained matched run | LISFLOOD-FP FV1 | FloodWarp FV1 dense | FloodWarp LI |
|---|---:|---:|---:|
| Hydraulic runtime [s] | 1403.56 | 1906.11 | 1019.46 |
| End-to-end component runtime [s] | 1486.87 | 2007.82 | 1126.95 |
| Accepted timesteps | 816,514 | 1,570,053 | 694,389 |
| Peak 60 s mean discharge [m³/s] | 161.483 | 161.173 | 182.167 |
| Peak interval ending [h] | 24.4833 | 24.5000 | 24.4167 |

Actual 60-second interval means come from cumulative diagnostics: 4,320 common
intervals, measured on RTX 4070 Ti SUPER. FV1 hydrograph NRMSE is 0.0002804
normalised by reference peak; peak magnitude error is −0.192%, timing error +60 s.
End-to-end component timing includes diagnostics/checkpoints but excludes some
publication overhead. These are single completed runs, not a repeated hardware
performance survey.

The separate completed exact-sparse replay used **1641.957 s hydraulic time**
versus **1906.106 s** dense, a **13.9% runtime reduction** on the same device.
It retained **1,570,053 accepted steps** and zero numerical field differences
at all 72 recorded hourly comparisons, including sources, face volumes and
maxima. This was **one candidate event run against the retained same-device
dense benchmark**, not repeated interleaved full events. Short saved-state
controls had warm-up and three repetitions. Widespread-runoff windows can be
slower; dense indexing fallback and explicit dense execution remain available.
See [complete evidence and phase timings](validation/sparse_review/FULL_EVENT.md).
The versioned v0.1.0 numerical datasets and original timing table are unchanged.

LI is faster here but has **0.25638 m maximum-envelope RMSE**, maximum-event
IoU **0.497596 at 0.01 m**, and a peak 12.81% higher and 240 s earlier.
The median envelope difference is only 2.8 mm, and 97.34% of active cells
differ by less than 0.10 m. Larger discrepancies are spatially concentrated;
the retained LI channel maxima warrant investigation.

The Orton Bradley demonstration compares uncalibrated local-inertial and full
shallow-water formulations over steep terrain. Both conserve mass within their
recorded numerical tolerances, yet substantial differences occur in predicted
maximum inundation depths and extents. These results highlight limitations of
relying on reduced-complexity hydraulics in rapidly varying terrain, where
calibration against outlet discharge alone may conceal spatial inundation
errors. This comparison is not an outlet-calibration experiment and does not
isolate terrain or formulation as the sole cause of the differences.

The [LI comparison](examples/orton_bradley/figures/orton_bradley_li_comparison.png)
uses identical depth limits and full-range **linear** signed differences to
show their prevalence without stretching small errors.

## Model formulations, resolution and limitations

FloodWarp supports two-dimensional hydraulic modelling using a first-order
finite-volume solution of the full shallow-water equations (FV1), alongside an
optional local-inertial (LI) formulation. LI neglects advective momentum,
reducing computational complexity while retaining local acceleration,
free-surface pressure gradients and friction. Its suitability depends on the
hydraulic regime, terrain, spatial resolution and intended application; see
[de Almeida and Bates (2013)](https://doi.org/10.1002/wrcr.20366).

### What the comparisons show

The uncalibrated 72-hour Orton Bradley Park simulation over steep terrain
demonstrates that hydraulic formulation can materially influence maximum
depths, inundation extents and discharge. At the common 5 m resolution,
FloodWarp FV1 closely reproduces the independent LISFLOOD-FP FV1 implementation.
LI produces substantially different maximum inundation, despite comparatively
modest whole-event hydrograph differences and close overall water balances:

- FV1 maximum-depth-envelope RMSE is **0.001435 m** relative to the FV1 reference.
- LI envelope RMSE is **0.25638 m**, with isolated discrepancies above **6 m**.
- LI peak outlet discharge is **12.81% higher**; hydrograph NRMSE is **1.88%**
  of reference peak. These are separate criteria: a modest whole-event NRMSE
  does not remove the peak error.
- LI maximum-event inundation IoU is **0.4976 at 0.01 m** and **0.6972 at
  0.10 m**, versus FV1 values of **0.9987** and **0.9958**.

Mass conservation and acceptable outlet agreement alone do not establish
accurate spatial flood-hazard predictions. Outlet-only calibration may conceal
spatial inundation errors; this benchmark was not a calibration experiment.

**Spatial resolution also matters.** Coarsening can alter represented terrain,
channel widths, barriers, hydraulic connectivity and local storage, even with
the full shallow-water equations. These effects must be assessed alongside
equation choice; [Neal et al. (2012)](https://doi.org/10.1029/2012WR012514)
demonstrate the importance of unresolved channel connectivity in coarse-grid
inundation modelling. The released Orton Bradley comparison uses one common
5 m grid: it does **not** quantify full-domain coarsening error or demonstrate
grid convergence. The retained [bounded refinement controls](validation/repair_review/FINAL.md)
have their own terrain-reconstruction and domain limitations and are not a
replacement for an independent finer-terrain, full-domain resolution study.

### Interpretation and appropriate use

These models are uncalibrated. Independent FV1 agreement supports numerical
consistency; it does not establish observed-flood accuracy, site calibration
or grid convergence. LI can remain useful in suitable regimes, including
friction-dominated flows or rapid screening, provided its approximation is
validated for the application. Calibration may improve agreement with
observations, but parameters compensating for simplified momentum physics
may not transfer between events or hydraulic regimes.

FV1 retains more complete momentum physics for steep or hydraulically complex
flows. Adequate spatial resolution, suitable terrain and boundary
representation, and calibration and validation against observations remain
essential. **Greater equation complexity alone does not guarantee more
accurate predictions: formulation, numerical resolution and physical terrain
representation must be considered together.**

See the [Orton Bradley benchmark](examples/orton_bradley/COMPARISON.md) for
spatial error metrics and reproducible evidence, and the
[disclaimer](DISCLAIMER.md) for responsible-use guidance.

## Reproduce and interpret

The archive contains original conditioned inputs, complete FP64 fields,
checksummed records, aligned GeoTIFFs, boundaries, provenance, figures and
standalone scripts. Extract it and run `python reproduce.py` with NumPy,
Rasterio and Matplotlib to regenerate products **without rerunning hydraulics**.
An optional full-domain FloodWarp replay script is separate. Installation tests
never run the 72-hour event.

The matched FV1 benchmark explicitly used **discharge-extrapolated** prescribed
stage momentum, contact HLL, FP64, CFL 0.4 and maximum dt 1 s. Public defaults
use velocity extrapolation. Established design rainfall lasts 48 hours, with
recession to 72 hours. Manning and exponential-soil mappings are assumptions
requiring site calibration. Reference agreement is numerical context, not a
calibrated flood forecast or qualification of every closure/scenario. SGS is
experimental. Static/dynamic AMR, wavelets and mixed-precision FV1 are excluded
from v0.1.2 and remain separate development research.

See [release status](docs/RELEASE_STATUS.md), [numerical assessment](validation/repair_review/FINAL.md),
[changelog](CHANGELOG.md), [attribution](THIRD_PARTY_NOTICES.md) and
[copyright](COPYRIGHT). FloodWarp retains its documented Overlander extraction
provenance without requiring that repository. Elevation source/conditioning
credits are preserved; no endorsement is implied.

For local quadtree and block grids, use
`create_local_solver(grid, device="vulkan:0", bed_elevation=bed)` with
the GPU Execution direct wheel. The same selection works with
`create_overland_solver(grid=grid, device="vulkan:0", ...)`. Call
`solver.prepare()` to inspect the physical adapter and allocation.
`solver.run_device_loop(duration=900., sparse=True)` tracks active cells
and the moving front on the device. `solver.get_interval_face_volumes()`
returns accepted signed volumes including the boundary faces. The public
arrays are synchronised at output boundaries. Use the context manager or
call `solver.close()` to release the resident plan.

On local grids, `implicit_gravity=True` also accepts the existing boolean
`pressure_mask` and either the packed V-cycle or diagonal preconditioner.
Set `subcycle_mask` to the cells requiring short steps. Any pressure mask
must be inside that region. With a subcycle mask, `maximum_substep`
limits the fast clock on Warp, Rust CPU and direct Vulkan. Keep
`maximum_dt` fixed to test channel refinement without reducing the
outer cap. Short inner steps can stay below the projection threshold
even with gravity enabled. Use `auto_switch=True` with implicit gravity
to switch between compact explicit and pressure steps at common times.
The interval report records mode changes, pressure iterations, true
residual ratios and short-step counts. The existing explicit default
remains appropriate for advancing fronts. Evaluate pressure and
subcycling against a timestep refinement for the intended application.
