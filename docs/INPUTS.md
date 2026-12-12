# Direct hydraulic inputs

All numerical fields use SI: metres, seconds, rainfall/infiltration in m/s,
and Manning n in s/m^(1/3). Solver arrays have row 0 at the south and column 0
at the west. Array loading requires explicit row order, dx, dy and vertical
datum. `terrain_from_array` preserves elevation values, including inactive
nodata; only the solver's inactive working values are filled with zero.
An explicit mask cannot activate nodata. Elevation and domain masks must be 2D.
Fields accept a scalar or the exact terrain shape, with no implicit row/column
broadcasting. Active Manning values must be positive.

`read_terrain(path=..., vertical_datum=...)` accepts a north-up, unrotated,
single-band GeoTIFF with a projected metre CRS. It reads spacing, nodata,
transform, CRS and tags and flips raster rows once. Geographic degrees, rotated
rasters, conflicting resolution, non-metre elevations and mismatched datum
metadata are rejected. Unrecorded elevation units/datum must be supplied by
the caller; FloodWarp does not infer a datum transformation.
`read_aligned_field` validates roughness and other rasters against the terrain.
`read_active_mask` accepts an aligned 0/1 raster with nodata treated as inactive;
`with_active_mask` restricts a domain using an array. `write_raster` restores
north-first orientation and retains georeferencing and datum metadata.
Rasterio is imported only when these IO functions are called.

## Solvers and initial state

New `create_model(terrain=...)` and `create_overland_solver(...)` calls on dev
select adaptive `fv1_hancock` with contact-HLL and
`manning_precision="fp32_power"`. The short alias `hancock` records the
canonical method. FV1, MUSCL–Euler, FV2 and LI remain explicitly selectable.
Use `create_model_from_config(terrain=terrain, options=options)` to restore
saved Python options. A saved configuration without a solver selects
historical FV1. An explicit historical `fv1_hancock` without a limiter uses MC.
Omitted bed, CFL and Manning arithmetic options in saved configurations resolve
to constant-bed FV1, the historical FV1 depth bound and FP64 Hancock.
Store the resolved method, limiter and arithmetic options when saving a
fresh configuration. For older LI
configurations explicitly specify `li`. `initial_depth` or `initial_stage`
accepts a scalar or spatial field;
they are mutually exclusive. Stages require `stage_datum` matching terrain.
Native `LocalInertialSolver` and `FullSWESolver` remain public for advanced
array control. LI's ordinary omitted profile resolves to `physical_candidate`.
The historical `default`, `lisflood_fp_acc` and `lisflood_fp_acc_parity` profiles
remain explicit choices. FV1 retains FP64, endpoint wave bounds, reflecting
walls, finite-velocity stages and contact-upwind HLL. Historical
`legacy_hll`/`discharge_extrapolation` remain explicit compatibility options.
Factory timestep defaults remain 0.001–60 s; the native FV1 class retains its
own 0–1 s defaults. Minimum timestep guards never authorise exceeding CFL.

In FV1, `flux_scheme='roe'` and
`flux_scheme='hllc'` select experimental FV1 fluxes. They use the native
hydrostatic reconstruction and the face-based CFL envelope. Both use HLL
when either reconstructed state is at or below `dry_depth` or the proposed
intermediate state is inadmissible. `run_device_loop(..., track_flux=True)`
returns per-call face and fallback counts for these two schemes. Tracking
adds device atomics and should be disabled for timing. See the
[Riemann investigation](../validation/fv1_riemann_review/REPORT.md).

New factory models selecting `solver_method="fv1"` use
`bed_reconstruction="limited_linear"` with endpoint HLL fluxes. It uses
limited bed and water-surface traces, a one-sided slope at a FREE outlet,
and an implicit Manning solve for the new momentum. Dense and sparse uniform
FV1 support the correction. Use `bed_reconstruction="constant"` for a
historical FV1 checkpoint. The advanced `FullSWESolver` constructor and
the alternative star-bound, Roe and HLLC fluxes retain constant-bed FV1 by
default. See the
[Manning plane verification](../validation/targeted_solver_review/FV1.md).

New limited-linear FV1 uses `cfl_depth_bound="trace_envelope"`. It bounds
source-adjusted, hydrostatically reconstructed traces and accounts for the
dry-side HLL fan only at faces that can be dry. It adds 16 bytes of device
scratch per raster cell. Select `cfl_depth_bound="doubled"` for the original
depth bound and for checkpoints that omit the option. A historical checkpoint
that records `"trace_envelope"` without a revision requires
`cfl_trace_revision=1` for exact replay. New trace checkpoints record
`cfl_trace_revision=2`. `create_model_from_config` applies the historical
interpretation when the revision is absent.

v0.1.1 FV1 defaults to exact-zero sparse execution on the same uniform grid,
with dense FP64 state, 8×8 tiles and a 0.65 dense-indexing fallback fraction.
Native and factory constructors accept `execution_mode='dense'` to use the
retained reference without scheduling overhead. `tile_size` (8, 16 or 32)
and `dense_fraction` tune scheduling only. Existing uniform solvers can switch
with `solver.configure_execution(mode='dense'|'sparse', tile_size=8)`.
Full-domain source/soil updates and CFL remain unchanged, including dry cells
where rain infiltrates. Positive shallow water is retained exactly. Checkpoints
are portable in both directions and reconstruct scheduling caches after restore.

Full-SWE checkpoints record `thin_film_flux_revision=2` for the symmetric
thin-film flux. Untagged checkpoints and checkpoints with a different revision
are rejected on restart because their flux cannot be established from the
saved state. Resume them with the producing FloodWarp version, or start a new
run using the original inputs. Historical saved result files can still be
opened for display.

### Experimental full shallow-water FV2

Select `create_model(terrain=terrain, solver_method='fv2', limiter='mc', device='cuda:0')`.
Select `'minmod'` for more dissipative reconstruction, or `'adaptive'` to use minmod around compressing near-critical stencils and MC elsewhere. The solver uses FP64, contact-HLL, MUSCL
reconstruction, two SSP-RK2 flux evaluations, split rainfall, soil loss and
Manning drag. Prescribed stages are sampled at the two RK times on the device.
Choose `execution_mode='dense'` (FV2 default) or `'sparse'` for a static list of active cells and adjacent faces,
with exact dry-face omission and dense storage. The experimental `'dynamic'` scheduler rebuilds active face tiles at each RK stage and also uses dense storage. FV2 rejects culverts, SGS and alternative fluxes.
For an instrumented run, call `probe = model.solver.track_reconstruction(depth_edges=(.001, .01, .1, 1.))`
before advancing. Read `probe.summary()` for counts and transported volume by depth and
fallback reason. The two oriented arrays in `probe.maps` hold transported volume
on affected faces. Pass `depth_edges=None` to stop collecting and release the
extra RK scratch. Configure identical physical inputs, limiter and time series
before loading an FV2 checkpoint. Directional bed traces respect the ordering of adjacent DEM centres. Earlier experimental FV2 checkpoints using `muscl_eta_bed_velocity_v1` are rejected because they may contain artificial ponding and momentum. Restart those cases from their physical initial conditions. See the [FV2 verification report](../validation/fv2_review/REPORT.md).

### Single-flux MUSCL methods

Select `solver_method="fv1_muscl_euler"` for the spatial reconstruction control or
`solver_method="fv1_hancock"` for the unsplit half-step predictor. Both accept
`limiter="minmod"`, `"mc"` or `"adaptive"`. Rain, infiltration and Manning drag use
the FV2 split source operators. The final shared face flux is the accepted
transport for the entire step. Hancock samples prescribed stages at the
midpoint. CUDA graphs and FV2 scheduling modes are available. The methods
record their own integration identity
in checkpoints. Hancock exposes the last trial's local predictor failures
through `predictor_fallback_cells()`. Hancock supports circular and box culverts, weirs and bridge openings through the Python factories. See [Hancock structures](HANCOCK_STRUCTURES.md). MUSCL–Euler rejects structures. Both methods reject SGS.

Select `flux_scheme="low_froude_hll"` with FV1 or Hancock to test
Froude-scaled normal momentum dissipation. The ordinary development configuration uses adaptive Hancock with contact-HLL. See the [analytical accuracy and cost study](../validation/fv1_diffusion_review/REPORT.md).

## Forcing and infiltration

`rainfall` accepts a constant or spatial rate field. `rainfall_series=(times,
rates)` accepts finite increasing piecewise-linear nodes starting at zero;
provide explicit zero nodes for recession and cover the simulation duration.
Do not also specify nonzero `rainfall`. To distribute a hyetograph spatially,
use `model.solver.set_rainfall_spatial_multiplier(multiplier=array)`.
Physical LI uses the preserved midpoint convention; ACC-compatible LI uses
step-start sampling. FV1 uses its existing forcing integration. No new source
law is introduced by this interface.

`infiltration` supplies the existing constant-capacity field. LI also accepts
its native `infiltration_method='exponential'` with
`infiltration_f0_m_per_s`, `infiltration_fd_m`, `infiltration_k_m_per_s`, or
`'green_ampt'` with `infiltration_ks_m_per_s`, `infiltration_psi_f_m`,
`infiltration_delta_theta`, passed through `create_model`.
FV1 retains constant and exponential infiltration: configure the latter with
`model.solver.set_exponential_infiltration(f0=..., fd=..., conductivity=...)`.
There is no new FV1 Green-Ampt implementation. Configure identical inputs and
soil parameters before loading a restart. Finite soil-storage limits and
ordinary source fields remain; groundwater adapters and exchange actuators do not.

## Boundaries

`boundary_faces(terrain=...)` returns closed exterior/mask interfaces and
internal code 0. Set selected interface entries to 2 (FREE) or 3 (stage),
leaving closed sections at 1. qx shape is `(ny,nx+1)`; qy is `(ny+1,nx)`.
For example, `qx[3:7,-1]=3` opens only four east faces. Openings on internal
active/active faces and unspecified domain interfaces are rejected. The input
adapter translates masked openings and wholly inactive faces to each solver's
existing representation; it does not alter hydraulic closures.

`stage_qx`/`stage_qy` accept absolute constant or face-shaped stages.
`stage_series_qx`/`stage_series_qy` accept `(times, stages)` for a uniform
piecewise-linear stage on that axis's prescribed faces. Use native setters
for independently varying face fields. LI's native loop supports stage series
and CUDA graphs. FV1 time-varying stages use host stepping, sampled at accepted
step starts; requesting graphs with these series raises explicitly. Constant
FV1 stages support CUDA graphs. Existing FREE closures and SGS restrictions
are preserved; no silent fallback occurs.

## Experimental SGS

Use LI with `hydraulic_geometry_mode='traditional'` (common-stage) or
`'enhanced'` (component-aware), supplying `subgrid_bed_elevation` and
`subgrid_resolution_m`. Native arrays must align exactly with integer coarse
cell subdivisions; the native grid is south-first. `subgrid` is the historical
alias for enhanced. Both constructors emit `ExperimentalSGSWarning`, a visible
standard `UserWarning`, with no prompt. Python's ordinary warning filters
apply. Diagnostics and saved numerical metadata record the resolved mode.
Both retain their legacy `default` physics, not the ordinary physical-LI
friction/boundary formulations.

These modes are not production-qualified. Common-stage storage can connect
hydraulically disconnected subcell areas. Component reduction improves that
representation but depends on finite stage tables, port topology, interpolation,
and transport assumptions; input/table failures must not be interpreted as a
request to fall back to coarse flow. SGS depths and inundation are not certified
fine-scale predictions. Enhanced SGS rejects slope-based FREE override.
Inclined/terrain-pressure SGS and connectivity research prototypes are absent.

## Outputs and restart

`advance` uses absolute end times. `diagnostics` reports the source and boundary
ledger, simultaneous storage, residual, and resolved numerical identity.
CPU getter arrays may share solver storage: use `.copy()` when retaining a
snapshot. Examples do this and save depth series, interval-mean hydrographs,
water balance, optional figures and complete checkpoints.

`save_checkpoint`/`load_checkpoint` bind the direct model's inputs, numerical
controls and soil parameters to a checksum-checked disk state. New direct-model
archives embed their identity and checksums in the NPZ and publish it with a
single atomic replacement after validation and fsync. Interrupted writes retain
the previous complete restart. Legacy NPZ/JSON pairs remain readable.
FV1 retains its baseline disk format; LI/SGS use the extracted complete-state
serializer and an immutable SGS geometry sidecar. Keep the geometry directory
beside the checkpoint (and the JSON sidecar for legacy archives). Restore into
an identically configured fresh model.
External source-slot and environment names were renamed for standalone use;
old LI/SGS disk archives are not silently accepted as new FloodWarp packages.
Historical numerical profiles remain available, and FV1 legacy checkpoint
identity handling is unchanged. Use `FLOODWARP_PRECISION` before import;
FP64 is the default and required for FV1. FP32/mixed LI research settings do
not acquire new qualification from this extraction.

## Local rainfall interface

See [UI inputs and execution](UI.md) for polygon CRS/rasterisation, binary mask
intersection, the hours/mm-per-hour rainfall CSV, dimensionless scaling maps,
FREE exterior interfaces versus enclosed holes, and complete output provenance.
The UI deliberately requires a final zero rainfall node and extends it with
zero recession; the ordinary API retains its explicit forcing-coverage contract.
`floodwarp.sampling.sample_targets` includes the exact requested end time once.

## Spatial UI inputs and finite-support FV1 events

The [spatial UI guide](UI_SPATIAL.md) documents aligned Manning/constant and
exponential infiltration maps, explicit Closed/FREE/constant-stage faces, exact
Orton Bradley input conversion and display-only OpenStreetMap overlays.
The explicit FV1 option `rainfall_end_behavior='finite_support'` permits
continuation beyond the final supplied rainfall node using the native zero-rain
recession law. The existing default still requires full forcing coverage.
Non-default forcing end semantics enter checkpoint identity; no hydraulic
operator, source law, precision, CFL or checkpoint serializer is changed.

### Experimental Hancock scheduling and timestep controls

For mostly dry GPU runs, select `solver_method="hancock", execution_mode="tiles"`.
The 32 × 4 tile schedule includes active sources, positive depth and
prescribed-stage faces. A seed on a tile edge also schedules the tile
across that face. A corner seed can wet the two face neighbours during
one update. Diagonal transfer requires a subsequent update. The solver
rebuilds the list on device for every trial and revisits a released tile
once to clear its previous fluxes and reconstruction. After the first
accepted step of a call, compact Hancock can skip scanning cells in
previously unneeded tiles. A new call, active rainfall hyetograph or
hydraulic structure triggers a full scan.
The main Hancock kernels follow the current tile count inside the CUDA
graph. A fixed set of threads strides through the list, so changes in wet
area require neither a host readback nor a new graph. Storage stays dense.
Dense, static-mask sparse and dynamic face scheduling remain selectable.
The public Hancock default continues to use dense execution.

Select `solver_method="hancock", execution_mode="hybrid"` to experiment
with channels crossing an intermittently wet floodplain. This option uses
compact adaptive Hancock, FP64 contact-HLL fluxes and one-sided reconstruction.
It accepts both CFL policies and both Manning precision choices. The example
[channel experiment](../validation/hancock_channel.md) includes a sustained
inflow, repeated rainfall, infiltration and recession.

Hybrid first schedules source tiles as above. After the first source
half-step, the device groups cells into horizontal runs of up to eight.
If any cell or either of its west and south neighbours exceeds
`dry_depth`, the run uses full reconstruction and prediction. Those
neighbours matter because each cell owns its west and south interior
faces. Remaining runs use the zero-velocity form of the same contact
flux. Positive films still carry water, pressure and a wave speed.
Boundary faces, donor limiting and the accepted water ledger are shared.

`dense_fraction` (default 0.65, range (0, 1]) switches to direct raster
indexing when scheduled tile capacity reaches that fraction of the padded
run capacity. Full reconstruction switches independently when the same
fraction of runs needs it. The lists are rebuilt on each trial, including
retries, inside the existing device loop. There is no channel mask to
maintain. After a run, `solver.execution_diagnostics()` reports the last
trial's `dense_sources`, `dense_fallback`, `full_cells` and
`film_or_dry_cells`. Counts include scheduled cells inside mask holes.
The extra run list uses four bytes per eight-cell run plus two counters.

Native Hancock uses `compact_step=True` on both Warp devices. This is
independent of the execution mode. One device kernel sets the trial time,
limits the step at rainfall and stage knots, and samples the midpoint
stages. A cell that would exhaust its available depth queues its outgoing
faces for limiting. A face with zero discharge still carries pressure and
keeps its original left or bottom owner. The list reuses the depth
reciprocal array after the face calculation and resets on every retry.

For the standard FP64 contact-HLL flux, the compact step evaluates each
active cell's west and south interior faces in one pass. On square grids
the legacy CFL rule can use their largest speed. Directional bounds keep
the axis maxima separate. Exposed edges use the boundary solver. Edge indices
cost four bytes per face and include holes in the mask. The solver keeps
the general face kernel for grids below 4096 cells, masks requiring more
than one byte per raster cell for the indices, dynamic face scheduling
and other flux configurations. Hybrid always uses the boundary lists,
including on small or fragmented masks. `solver.execution_diagnostics()` reports
the number of indices as `boundary_indices` and includes their storage in
`scheduling_bytes`. Query these diagnostics outside the timed loop.

Set `compact_step=False` when creating a Hancock model to compare against
the original two face passes. Research subclasses retain those passes by
default. Either choice can resume the same checkpoint. The CFL rule,
precision options, accepted fluxes and water accounting are unchanged.

Run `python -m validation.hancock_device_cost` from the repository root for
a paired CUDA measurement. The script times a synchronised hydraulic
interval after warmup and graph capture. It checks the checkpoint arrays,
control values, predictor fallback and water balance after timing.
For the same comparison on a single Warp CPU thread, call
`compare(case="orton", mode="dense", device="cpu")` from that module.

The factory default `manning_precision="fp32_power"` evaluates the depth
power in the Hancock Manning denominator in FP32 over its normal range.
Conservative state, terrain differences, momentum norm, CFL and water
accounting use FP64. Select `manning_precision="fp64"` for the historical
arithmetic and its checkpoints. The advanced `HancockSolver` constructor
continues to default to FP64. See the
[targeted solver review](../validation/targeted_solver_review/REPORT.md).

`flux_precision="fp32_wet"` selects mixed contact-HLL arithmetic on Hancock
interior faces where both reconstructed states exceed the dry depth. It uses
FP32 for endpoint waves and advective terms, with FP64 hydrostatic pressure,
face storage and state updates. Boundary, wet/dry and out-of-range faces use
FP64. The default `flux_precision="fp64"` also interprets checkpoints that
omit this option. See the [precision comparisons](../validation/next_performance_review/REPORT.md).

With `flux_precision="fp32_wet"`, the explicit
`predictor_precision="fp32_advection"` option also uses FP32 for
interior velocity slopes and predictor momentum advection. The
continuity derivative, depth and topographic increments, hydrostatic
pressure, conservative updates and water accounting use FP64. The
default predictor remains FP64. Select `manning_precision="fp64"`,
`flux_precision="fp64"` and `predictor_precision="fp64"` for the
fully FP64 control. The chosen arithmetic is recorded in diagnostics
and checkpoint metadata. See the
[complete-event qualification](../validation/final_qualification/REPORT.md).

Hancock also accepts `cfl_policy="directional"` for experimental runs.
It uses the same CFL coefficient with the sum of the maximum x and y signal
rates over both the predictor cells and reconstructed faces. Both policies
check the actual midpoint trial before acceptance. The directional policy
is recorded in checkpoint identity. Use the default `cfl_policy="legacy"`
for historical checkpoints. See the [synthetic qualification](../validation/hancock_long_storm_review/REPORT.md).

For Hancock, `timestep_predictor="geometric"` is an opt-in way to reduce
retries when the midpoint velocity depends strongly on trial duration.
Pass it to `create_overland_solver` or `create_model` with either
`execution_mode="dense"` or `execution_mode="hybrid"`. It works with both
CFL policies. It changes only how the next duration is proposed.

For trial duration *d* and measured CFL limit *b*, the default
`timestep_predictor="legacy"` proposes 0.95 *b*. The geometric option proposes
0.90 √(*d* × *b*) after a rejection and 0.95 √(*d* × *b*) after an
accepted step when *b* exceeds 1.2 *d*. Otherwise it keeps the default
proposal. Each retry recomputes the midpoint and must pass its own CFL
check. Rain and stage knots, output times and the maximum timestep still
cap the trial. The proposal is computed in the existing device kernel,
including inside CUDA graphs.

Different accepted timesteps can change the wetting front and peak depth.
Compare against a smaller timestep cap for an accuracy check. Use the
same predictor when restarting. Historical checkpoints use `"legacy"`.


## Terrain-based solver selection

The production `python -m floodwarp.solver_advisor` and `recommend_dem`
report terrain support and can abstain. Supply known channel width, expected
flow depth and speed, and rain and activity indicators through the optional
`--hydraulic-json` input (`channel_width_m`, `expected_depth_m`,
`expected_velocity_m_s`, `rainfall_spatial_cv`, and
`expected_active_fraction`). The report includes adjacent elevation drops,
local relief, slope, drainage geometry and the depth-to-drop ratio. Froude
number, Manning n and rainfall coverage give hydraulic context. A valley
width estimated from the DEM is a proxy for channel confinement.

For a discharge application, supply a matched complete-event reference and
compare hydrograph shape, peak discharge, peak timing and cumulative discharge.
For detailed inundation, check maximum depth, maximum extents at 10, 50 and
100 mm, and channel depth. The `maximum_inundation_5cm` and
`maximum_inundation_10cm` objectives use IoU at 50 and 100 mm, respectively.
Other supplied errors remain visible as diagnostics. The advisor checks
terrain connectivity and can return insufficient evidence. It selects the
lowest measured runtime among candidates meeting the limits for that application.

Include the optional `matched_pilot` object in the hydraulic JSON. It takes
`event`, `reference`, `hardware`, `resolution_m`, `limits` and `runs`.
Each run is keyed by `fv1` or `fv1_hancock` and supplies `runtime_s`,
`peak_memory_mib` and `errors`. Use errors in dimensionless fractions for
`hydrograph_nrmse`, `peak_relative_error`, `volume_relative_error` and
`extent_10mm_iou_error`, `extent_50mm_iou_error`, `extent_100mm_iou_error`
(1 minus intersection-over-union). Use seconds for `peak_timing_s` and metres
for `max_depth_rmse_m` and `channel_depth_rmse_m`. Supply the same metric names
in `limits`. The reference and pilot must share physical inputs, gauges and
evaluation support. `--tolerance` overrides hydrograph NRMSE for discharge,
maximum-depth RMSE for detailed inundation, or the requested IoU error for
a threshold-specific inundation objective.

The archived fit remains reproducible with an explicit `--model` path.
