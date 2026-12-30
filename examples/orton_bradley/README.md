# Orton Bradley Park — complete 5 m model demonstration

**Research demonstration only — not an official flood-hazard assessment.
Independent site-specific validation is required before decision-making.**
See the [software disclaimer](../../DISCLAIMER.md) and
[notice accompanying all geospatial products and figures](OUTPUT_NOTICE.md).

Orton Bradley Park, Banks Peninsula, Canterbury, New Zealand. This is the
**entire established model raster**, 1123 north–south rows × 843 east–west
columns at 5 m: 23.667225 km² raster footprint, 559,985 active hydraulic cells
and 13.999625 km² active area. The geographical catchment may extend beyond
the model; whole-catchment coverage is not asserted.

Coordinates are **NZTM2000 / EPSG:2193**; elevations are **metres NZVD2016**.
Bounds are west 1574940, south 5161660, east 1579155, north 5167275 m. The
GeoTIFF upper-left origin is (1574940, 5167275), with 5 m pixels. The owner
confirmed the datum/site identity for this release; original internal names
`purau_event_72h` and `purau_point_1575902_5166615_catchment_model` remain in
immutable historical records. No numerical history or elevation was renamed
by changing its values. The separate [200 m installation crop](../purau/README.md)
is a quick test, not this full model.

## Download and regenerate

Download the [complete v0.1.0 data archive](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_v0.1.0.tar.gz)
and [asset checksums](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/SHA256SUMS).
Repository visibility is controlled by the owner; authenticated access is needed
until the owner makes the repository public.

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf orton_bradley_v0.1.0.tar.gz
cd orton_bradley_v0.1.0
sha256sum -c SHA256SUMS
python -m pip install numpy==2.3.5 rasterio matplotlib
python reproduce.py
```

No solver run, external executable, original working directory or Overlander
installation is needed. The script verifies original source and result hashes,
the complete domain, original DEM/mask alignment and the completed record
payloads, then recreates `outputs/` and `figures/`. All editable controls are
under its execution guard. It writes a numerical comparison JSON/Markdown,
raster manifest, orientation/coordinate checks and the 72-hour CSV.

The archive contains original ordinary benchmark input files, the original
conditioned DEM and physical mask, complete checksummed FP64 final/maximum
arrays and diagnostic records for all three solvers, provenance, licences,
scripts, aligned GeoTIFFs, CSV and figures. It is independently usable outside
the repository. The numerical result arrays are south-first; the original
terrain and GeoTIFFs are north-first. The explicit export orientation conversion
is verified against original georeferencing; no interpolation or resampling occurs.

## GIS products

The local example directory is `examples/orton_bradley/outputs/`. Its 14 aligned
GeoTIFFs, hydrographs, boundaries, provenance and checksums are supplied in the
unchanged v0.1.0 release archive. Generated data are Git-ignored; copy the
archive's `outputs/` contents here for a fresh checkout. Keep its complete
`inputs/` and `results/` alongside them when regenerating figures and tables.
v0.1.1 links these immutable products without rewriting their values or metadata;
OUTPUT_NOTICE.md accompanies their interpretation.

Individual files are also available on the [release page](https://github.com/Lincoln-Environmental/floodwarp/releases/tag/v0.1.0):

- [Full conditioned DEM](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_dem_5m.tif).
- [FloodWarp FV1 maximum depth](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_floodwarp_fv1_max_depth_5m.tif).
- [LISFLOOD-FP FV1 maximum depth](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_lisflood_fv1_max_depth_5m.tif).
- [Signed FV1 minus LISFLOOD maximum-depth difference](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_fv1_minus_lisflood_max_depth_5m.tif).
- [FloodWarp LI maximum depth](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_floodwarp_li_max_depth_5m.tif).
- [Signed LI minus LISFLOOD maximum-depth difference](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_li_minus_lisflood_max_depth_5m.tif).
- [FV1 maximum extent ≥0.01 m](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_fv1_max_extent_001m.tif) and [≥0.10 m](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_fv1_max_extent_010m.tif).
- Active mask, coastal outlet mask, corresponding reference extents, extent
  classifications, projected boundary GeoJSON, boundary-face arrays and
  [60-second hydrograph CSV](https://github.com/Lincoln-Environmental/floodwarp/releases/download/v0.1.0/orton_bradley_hydrographs_72h.csv).

Every raster has the exact DEM grid and physical mask. Depth/elevation/difference
values use Float64 with lossless DEFLATE compression, nodata −9999 and explicit
dataset masks. Dry active depth is numeric zero. Class rasters use Byte, nodata
255; extent 0=dry and 1=inundated. Combined extent classes are 0=both dry,
1=both inundated, 2=FloodWarp only, 3=LISFLOOD only. Thresholds apply to each
cell's **maximum depth over the event**, not its final depth. Coast GeoJSON
coordinates are projected EPSG:2193, explicitly labelled in the file.

Δh_max = max_t h_FloodWarpFV1 − max_t h_LISFLOODFV1. It compares two
maximum-depth envelopes; it is not max_t of their instantaneous difference.
Plots use a shared logarithmic depth scale and a zero-centred linear signed
error scale spanning the actual extrema. No error is clipped. Pointwise event
maxima are not simultaneous water storage.

## Interpretation and controls

The Orton Bradley demonstration compares uncalibrated local-inertial and full
shallow-water formulations over steep terrain. Both conserve mass within their
recorded numerical tolerances, yet substantial differences occur in predicted
maximum inundation depths and extents. These results highlight limitations of
relying on reduced-complexity hydraulics in rapidly varying terrain, where
calibration against outlet discharge alone may conceal spatial inundation
errors. This comparison is not an outlet-calibration experiment and does not
isolate terrain or formulation as the sole cause of the differences.

See [COMPARISON.md](COMPARISON.md) for active-domain RMSE, wet-union errors,
maximum-event IoU, false-positive/negative areas, export/infiltration differences,
independent peak magnitude/timing errors and water balances. Full machine-readable
metrics and benchmark signatures are in the archive.

The [formulation and resolution guide](../../README.md#model-formulations-resolution-and-limitations)
explains the governing-equation choices and the limits of outlet-only
validation. This released event uses one common 5 m grid and does not establish
full-domain grid convergence or accuracy against observed flooding.

The 72-hour event uses the established 48-hour HIRDS v4 100-year historical
design rainfall and 24-hour recession, spatial rainfall multipliers, Manning
roughness and exponential f0/fd/k infiltration with finite water availability.
There are 212 prescribed stage-0 north-facing coastal contacts; other domain
boundaries are closed. These are model assumptions, not a calibrated forecast.

The matched FloodWarp FV1 run explicitly uses **discharge-extrapolated stage
momentum**, contact HLL, FP64, CFL 0.4, gravity 9.80665 m/s², dry momentum depth
0.0001 m and maximum dt 1 s. The ordinary public FV1 default uses velocity
extrapolation; this benchmark does not qualify every boundary closure. LI is a
reduced-complexity alternative with material maximum-inundation errors here.
External LISFLOOD-FP is an independent validation reference, not a runtime
dependency or bundled implementation.

`run_model.py` can optionally rerun FV1 or LI from the published ordinary arrays
after installing FloodWarp. Its default is the substantial full 72-hour FV1
simulation on CUDA, with minute diagnostics and hourly checkpoints. It is
deliberately separate from `reproduce.py` and normal installation tests.

v0.1.1 uses exact-sparse scheduling for FV1; the original v0.1.0 demonstration
remains the dense numerical reference. The replay reaches the exact requested
end time even if its duration is shorter than or not divisible by the output
interval, and always saves the final checkpoint and diagnostic ledger.

The standalone replay **starts fresh and does not resume automatically**.
It refuses a nonempty output directory. To recover an interrupted simulation,
explicitly restore its checkpoint with `floodwarp.model.load_checkpoint` into
an identically configured model, including sources and soil parameters, before
calling `advance` with the desired absolute end time. The native FV1 checkpoint
is portable between sparse and dense execution; changing scheduling does not
change restart identity. The standalone script has no resume option.

Elevation data credit and licence: [DATA_LICENSE.md](DATA_LICENSE.md).
Software copyright Lincoln Agritech Ltd; developed by Patrick Durney. AGPL-3.0-only.

## Hancock integration check on the 5 m grid

Use the current checkout with the verified v0.1.0 archive as data. The
short check starts with dry terrain and soil at the peak rainfall rate.
It covers the full 843 × 1123 grid with 559,985 active cells. It omits
the preceding storm and cannot predict the 72-hour event maxima. The
original FV1 and LI replays retain their own settings.

Run the following in separate processes, once per device. The recorded
GTX 1050 run used Python 3.14.11, Warp 1.17.0, FloodWarp 04f3e74 with
the input helper in this revision and GPU Execution 3be813c with the
release hydrology worker. Both resolved to dense adaptive Hancock,
contact HLL, velocity-extrapolated stages, FP64 states and fluxes, and
FP32 Manning depth powers. Keep the spatial rainfall multiplier, coastal
stages, exponential infiltration and sample times unchanged.

```python
from pathlib import Path
from examples.orton_bradley.run_model import build_model
from floodwarp.model import advance, diagnostics

device = "vulkan:0"  # Repeat with "cuda:0" after closing the first process.
model = build_model(directory=Path("orton_bradley_v0.1.0"), method="hancock",
                    device=device, maximum_dt=1., rainfall_start_s=86250.)
solver = model.solver
if device == "vulkan:0":
    print(solver.prepare())
for target in (60., 120., 180.):
    print(advance(model=model, end_time=target))
    print(diagnostics(model=model))
depth = solver.get_water_depth()
peak = solver.get_max_water_depth()
qy = solver.get_qy()
volumes = solver.get_cumulative_face_volumes()
if device == "vulkan:0":
    solver.close()
```

| Measured scope in seconds | Direct Vulkan | Warp CUDA graphs |
|---|---:|---:|
| Input, model construction and initial CUDA uploads | 1.285 | 1.216 |
| Direct preparation including upload and pipelines | 0.322 | — |
| Cached CUDA module setup and graph capture | — | 0.094 + 0.021 |
| Numerical loop, first 60 s | 12.138 | 12.893 |
| Numerical loop, remaining 120 s | 22.758 | 21.260 |
| Numerical loop, total | 34.896 | 34.153 |
| Worker balance reduction outside loop | 0.007 | — |
| Three host diagnostics including depth transfers | 0.032 | 0.018 |
| Final field transfers | 0.039 | 0.020 |
| Start of construction through final readback | 36.582 | 35.523 |

The application totals exclude imports, saving arrays to disk and a
separate 0.14 s comparison of saved fields. Initial upload was not
isolated from setup. Vulkan reported 398,656,592 allocated bytes and
77 progress reads. CUDA made three host progress checks. Samples showed
at least 3,247 MiB free on Vulkan and 3,165 MiB free on CUDA. Observed
temperatures reached 85 and 88 °C respectively. These are observations
from a single sequential pair with different sampling intervals.

Both accepted 756 steps and rejected 449 CFL trials. The maximum absolute
storage residual across the three outputs was below 4e-10 m³. Cumulative
coastal outflow reached 33.168115 and 33.168113 m³ respectively. The
maximum depth over the grid reached 0.611695 m on both devices. Peak masks
matched cell for cell at 1, 10 and 100 mm (462,921, 21,763 and 245 cells).
Final depth RMS difference across the raster was 2.93e-6 m. Two cells
differed by more than 1 mm, up to 1.84 mm at south-first row 134, column
470. Maximum absolute differences were 0.00641 m²/s in final y discharge
and 0.0197 and 0.0458 m³ in cumulative x and y face volumes. Check local
fluxes separately before using this case for discharge sensitivities.

### Short control trials on the full 5 m grid

These GTX 1050 measurements use the same dry start and peak rainfall
window as above. They cover 30 simulated seconds on 559,985 active cells.
They do not represent a full event or an antecedent soil state. Use the
GPU Execution 22893ba direct release wheel and this FloodWarp revision.
From the FloodWarp checkout, with the published inputs extracted, run

```python
from pathlib import Path
from examples.orton_bradley.resident_trials import resident_trials

print(resident_trials(Path("orton_bradley_v0.1.0")))
```

The [receipt](resident_gtx1050.json) includes preparation, device
transfers, observations and timings. Recording starts with one retained
initial checkpoint. Replay saves a temporary live state for rollback.
Each trial uploads one complete roughness field, reuses the worker and
evaluates 128 depth gauges and all 212 coastal face volumes at 10, 20
and 30 seconds. Setup took 0.326 s after 0.881 s of input and model
construction. The prepared allocation was 398,722,128 bytes before slots.
At two-second sampling, the GPU reached 83 °C with at
least 2,865 MiB free. The three evaluations and preparation took 15.62 s.

| Scope | Adaptive recording | Identical controls | Manning n multiplied by 1.01 |
|---|---:|---:|---:|
| Accepted steps | 143 | 143 | 143 |
| Numerical loop, s | 6.670 | 3.760 | 3.761 |
| Worker balance check, s | 0.0071 | 0.0072 | 0.0071 |
| Whole evaluation, s | 6.701 | 3.812 | 3.827 |
| Bulk readback, bytes | 12,032 | 9,744 | 9,744 |

The adaptive run rejected 127 proposals. Replay prescribes its accepted
steps and still checks the midpoint CFL. The identical trial reproduced
all 1,020 observations exactly. The perturbed trial changed sampled depth
by up to 7.88e-6 m and face volume by 4.61e-6 m³. Maximum absolute balance
error during replay was 2.03e-11 m³. These checks establish repeatability
and a local response. They do not establish parameter identifiability.

### Matched geometric predictor comparison

For the same window use the previous `build_model` snippet with the extra
keyword `timestep_predictor="geometric"`. Use targets (10., 20., 30.),
call `diagnostics` after each, then read depth, peak and cumulative face
volumes. Run one device per process, in sequence. Keep the same CFL
limit and output times. The timing boundary starts before `build_model`
and ends after the final coastal sum. It excludes imports, saving arrays
and cross-device comparison. Both runs use the normal public advance
interface without recording clocks.

| Measured scope | Direct Vulkan | Warp CUDA graphs |
|---|---:|---:|
| Construction including input, s | 0.898 | 1.022 |
| Worker setup including pipelines, s | 1.210 | — |
| Pipeline time within setup, s | 0.932 | — |
| Numerical loop, s | 3.886 | 4.164 |
| Total through readback, s | 6.142 | 5.353 |
| Minimum sampled free GPU memory, MiB | 3,193 | 3,110 |

CUDA module loading and graph capture are in total time. The initial
Vulkan pipeline cost is substantial for this short window. Neither run
is a warm application timing. Both reached 83 °C, accepted 108 steps,
rejected 40 trials and kept the absolute water residual below 3e-11 m³.
Depth and peak differed by at most 3.73e-10 m. Both peak masks agreed at
1 and 5 mm. Cumulative y-face volumes differed by at most 1.05e-8 m³.
Coastal outflow was 0.305021 m³ on each backend. The legacy predictor
gave 0.288563 m³ in the recording above. This 5.7% early outflow change
warrants a longer hydrograph comparison before changing defaults.

### Continuous damping at the storm peak

Use the 180 s snippet above with `timestep_predictor="damped"` in
`build_model`. For the 30 s control experiment use
`resident_trials(directory, timestep_predictor="damped")`. The
[GTX 1050 receipt](damped_gtx1050.json) uses GPU Execution
`b9166dfe536a953781ee90dfdd52f8bc11e9ac80` in release mode and the
FloodWarp sources in this revision. Both implementations use the same
midpoint acceptance test. The proposal is 0.90 times the geometric
mean of the attempted duration and the resulting CFL limit. The first
trial, forcing knots, outputs, maximum step and rollback rules are unchanged.

**Why reject so often?** In a diagnostic 30 s run, every one of the
127 rejected legacy proposals immediately followed an acceptance. In
97 cases the duration increased by more than 20%. One 1 s trial gave
a bound of 0.073 s. Its 0.0693 s retry gave a bound of 1.18 s, which
sent the next proposal straight back to 1 s. The geometric option
still takes 95% of the bound near equilibrium. Its 40 rejected trials
overshot by a median of about 8%.

With `DW_VK_PROFILE=1 DW_VK_PROFILE_TRIALS=1`, the 270 legacy trials
spent 6.846 s on device, including 2.981 s on rejections. Source,
midpoint prediction, flux, decision, donor and commit dispatches took
1.019, 2.987, 1.985, 0.007, 0.118 and 0.723 s respectively.
CFL reductions share prediction and flux work. Rejected trials write
scratch fields and skip accepted updates, with no full rollback copy.
Dense execution has no active-tile construction. Fenced wall time
exceeded GPU time by 58 ms, including 11 ms in submission. Disable both
profiling flags for the timings below.

| 30 s recording and trials | Adaptive | Same controls | Manning × 1.01 |
|---|---:|---:|---:|
| Accepted / rejected | 110 / 1 | 110 / 0 | 110 / 0 |
| Hydraulic loop, s | 3.093 | 3.049 | 3.004 |
| Whole evaluation, s | 3.126 | 3.141 | 3.057 |
| Gauge extraction, ms | 2.67 | 2.14 | 2.55 |

The unchanged replay reproduced all 1,020 values exactly. Replacing
roughness gave a maximum sampled change of 1.08e-5 m. The separate
30 s public advance loops took 3.069 s on Vulkan and 3.426 s with
CUDA graphs. Final depths differed by at most 3.54e-10 m.
Fixed clocks still reject unstable trajectories. For forward trials
only, `track.replay(controls=fields, adaptive_on_rejection=True)` can
restore the initial checkpoint and recompute all outputs adaptively.
Check `track.last_replay["adaptive_retry"]`. Keep the original strict
clock for derivatives. These trials measure forward evaluation only.

| 180 s matched public execution | Direct Vulkan | Warp CUDA graphs |
|---|---:|---:|
| Input and construction, s | 1.081 | 1.200 |
| Vulkan setup, s | 0.329 | — |
| CUDA module setup and graph capture, s | — | 33.578 + 0.059 |
| Hydraulic loop, s | 24.498 | 23.705 |
| Accepted / rejected | 745 / 1 | 745 / 1 |
| ms per accepted step including retries | 32.88 | 31.82 |
| Host progress reads | 47 | 3 |
| Final readback, s | 0.099 | 0.008 |
| Total including setup and readback, s | 26.072 | 58.840 |
| Lowest sampled free memory, MiB | 3,221 | 3,139 |
| Highest sampled temperature, °C | 89 | 90 |

The sequential pair used the same three diagnostic calls and final
fields. CUDA includes a cold module load despite cached Warp modules.
Compare the loop rows for throughput. CUDA uploads are part of
construction. Vulkan uploaded 178,037,348 bytes during setup. The
receipt separates worker transfers and diagnostic times. Memory
samples at one-second intervals cannot measure exact allocation peaks.
The independent comparison of saved arrays took 0.156 s outside the totals.

Maximum absolute water residual was 2.48e-10 m³ or smaller. Cumulative
coastal outflow was 32.770958 and 32.771090 m³. Final depth RMS
difference was 4.22e-6 m, maximum 1.34 mm. Maximum local differences in
y discharge and cumulative volume were 0.0357 m²/s and 0.0964 m³.
Three peak cells changed class at 1 mm, one at 10 mm and none at 100 mm.

**Keep the predictor explicit.** Changing the clock from legacy to
damped on Vulkan changed domain peak depth from 0.611695 to 0.580970 m,
coastal volume by −1.2% and the number of cells at or above 100 mm
from 245 to 233. Backend agreement alone cannot establish temporal
accuracy. Check timestep refinement and local discharge sensitivity
before changing an existing calibration.

### Dry-start timestep sensitivity

The [resolution receipt](temporal_gtx1050.json) uses the full 559,985
active cells, rainfall offset 86,250 s, original losses, 212 coastal faces,
the standard CFL and outputs at 10, 20 and 30 s. All cases start dry.
See `time_resolution.sample` and `time_resolution.score` for the model
and comparisons. Run one device at a time, for example from the repository root.

```python
from pathlib import Path
from examples.orton_bradley.time_resolution import sample, score

directory = Path("orton_bradley_v0.1.0")
fine, timing = sample(directory, device="vulkan:0", maximum_dt=.01125)
fields, trial = sample(directory, device="vulkan:0", predictor="damped")
print(score(fields, fine))
```

| GTX 1050 unless stated | Steps / rejections | Loop s | Coastal m³ | Peak mm | Cells ≥ 1 mm at 30 s |
|---|---:|---:|---:|---:|---:|
| Vulkan legacy, profiled | 143 / 127 | 6.992 | .28856 | 6.348 | 11,951 |
| Vulkan geometric, profiled | 108 / 40 | 4.013 | .30502 | 7.411 | 14,988 |
| Vulkan damped | 110 / 1 | 3.069 | .30055 | 7.270 | 14,468 |
| Warp CUDA damped, graphs | 110 / 1 | 3.426 | .30055 | 7.270 | 14,468 |
| Rust CPU damped, four cores | 110 / 1 | 15.768 | .30055 | 7.270 | 14,468 |
| Vulkan global gravity enabled | 143 / 127 | 7.394 | .28856 | 6.348 | 11,951 |
| Vulkan local gravity enabled | 143 / 127 | 7.668 | .28856 | 6.348 | 11,951 |
| Vulkan explicit cap .18 s | 168 / 0 | 4.640 | .26939 | 5.684 | 9,944 |
| Vulkan explicit cap .09 s | 336 / 0 | 9.008 | .22237 | 3.168 | 3,103 |
| Vulkan explicit cap .045 s | 669 / 0 | 17.700 | .20120 | 2.075 | 692 |
| Vulkan explicit cap .0225 s | 1,335 / 0 | 35.940 | .19307 | 1.649 | 209 |
| Vulkan explicit cap .01125 s | 2,667 / 0 | 84.701 | .19030 | 1.460 | 136 |

The first two rows reuse diagnostic runs with per-trial fences. Use the
unprofiled measurements above for speed comparisons. Numerical loop time
excludes initialisation, compilation, verification, readback and cooling.
The 22.5 ms run inserted cooling breaks after 148 and 296 capped steps
in each 10 s interval. All three intervals used exactly 445 accepted steps.
The [11.25 ms refinement](temporal_refinement_gtx1050.json) used 889
steps per interval. It required 291 short thermal windows and three
checkpoint restores. Its 96.90 s of measured work includes construction,
restarts, preparation, verification and extraction, excluding cooling
and checkpoint writes. Extra host fences make the loop timing unsuitable
for an uninterrupted throughput comparison. Water residuals stayed below
8e-11 m³. The comparison script omits cooling breaks. The four-thread worker used
CPU affinity 0–3. Its maximum depth difference from damped Vulkan was
3.55e-10 m. At the same cap and predictor, agreement across backends
supports a temporal explanation for the differences between schedules.

No Orton trial selected pressure in this window. The screen retained
explicit dynamics. Total water storage differed by less than 0.12 m³
across these trials, out of about 7,237 m³. This is compatible with the
changes in coastal exchange. Spatial differences remain important near
the 0.1 mm dry threshold. From .045 to .0225 s the depth RMS difference
was .0194 mm but 483 cells changed 1 mm class and cumulative coastal
volume changed by 4%. Halving the step again to 11.25 ms reduced
the successive RMS difference to .00812 mm and the coastal change to
1.43%. The number of cells above 1 mm still dropped by 73 of 209.
The finest run is a comparison point. This sequence
has **not** established convergence of peak depths or mapped extent.
Use the damped predictor for throughput studies and test timestep
refinement for the intended output before interpreting flood thresholds.
These first 30 seconds do not measure peak flooding or recession.

### Steep-terrain time resolution diagnostic

Call `slope_patch(directory)` from `time_resolution.py` with GPU Execution's
Rust CPU worker installed. [The four-thread results](slope_patch.json)
use GPU Execution d93e83c. Among fully active 41 by 41 windows, the centre
at row 324, column 710 (zero-based) maximised 11 by 11 RMS final depth
change between 180 ms and 22.5 ms caps. The diagnostic scores just that
interior, with a 15-cell buffer. This deliberately selects an extreme
location. It does not estimate typical catchment error.

The patch and full Vulkan depths in that interior agreed within 2.2e-10 m
at the first four caps. Maximum final depths were 5.684, 3.165, 1.822,
1.305, 1.129, 1.090 and 1.079 mm as the cap halved from 180 to 2.8125 ms.
Successive RMS changes fell from 361 to 202, 88, 33, 9.7 and 4.3 µm.
The first halving still changed depth by 395 µm RMS with a 1e-8 m dry
threshold. On a flat bed the change was below 1e-9 m, and reducing
Manning roughness tenfold gave 187 µm. These artificial controls implicate
the interaction of terrain-driven acceleration, drag and time integration.
Lowering the dry threshold alone did not resolve the sensitivity. The
isolated patch cannot test coastal discharge or propagation beyond its
buffer. Each optional `reference_depths[cap]` is the full-model final
depth array in the same raster orientation.

### Native spatial adjoint on the 5 m grid

See [the timing and recovery record](spatial_gtx1050.json). A conditional
test on the published DEM uses a common dry-start 30 s spin-up at storm
offset 86,250 s, then four explicit steps to 30.68 s with a 0.18 s cap.
The experiment uses 4,096 training gauges and 1,024 held gauges sampled
from separate 80 m blocks. Each reports depth and the two momenta.
The synthetic targets use smooth, known log multipliers for Manning
roughness and the excess initial capacity f0 minus conductivity.
All evaluations use the same accepted clock. A changed clock fails
the test. No observations come from a measured flood.

Install Model Optimizers with the adjoint module from
`Lincoln-Environmental/model_optimizers` at
`b57548a39d9b3f5db5f13d528183b9f578c4e7c4` to run the fit. This optional dependency
is unnecessary for forward or derivative execution. The qualification
used that module directly with SciPy 1.16.3. From this checkout run

```python
from pathlib import Path
from examples.orton_bradley.spatial_adjoint import check_gradient, recover

directory = Path("orton_bradley_v0.1.0")
profile = check_gradient(directory)
fit = recover(directory)
```

A sparse bilinear map projects the two cellwise gradients onto 674
control nodes per field at 160 m spacing. This gives 1,348 unknowns,
with a weak diagonal prior in log space. The residual scales condition
the fit. They are not estimates of field measurement noise.

On a GTX 1050, 12 L-BFGS-B updates used 14 evaluations. The weighted
sum of squares fell from 4,109.86 to 31.93. Held depth RMS dropped from
3.695e-7 to 4.102e-8 m. Log multiplier RMS fell from 0.102 to 0.020
for Manning and 0.176 to 0.023 for excess infiltration capacity.
Median binding, recording, reverse and projection times were respectively
102, 153, 608 and 57 ms. The fit took 79.45 s including cooling pauses,
93.90 s including construction, spin-up and generation of targets.
The iteration limit stopped the run. The final gradient infinity norm
was 26.31. This tests a noiseless, short-window inverse problem with
a known initial state. It provides no evidence of practical field-scale
identifiability or long-storm calibration time.

The action records labelled 5 and 1.8 use `check_gradient` with
`spinup=0., duration=5., budget=4` and
`spinup=30., duration=1.8, budget=4` respectively before the contact
transpose optimisation. The latter activated 273,685 Manning entries.
The two-step profile uses the default arguments with DW_VK_PROFILE=1.

The tested FloodWarp solver was 95af12045858c98f45525754cdbcc81b24cc0773.
The before and after GPU Execution revisions were
63e7d4f93ddf0888f43705f5288b700d089eee01 and
819bbfa33d5e5537e5303a25f76626d760d376bd. Recovery used the latter.

### Temporal resolution in a short spatial fit

The [GTX 1050 clock study](clock_fit_gtx1050.json) starts from the
[11.25 ms storm checkpoint](temporal_refinement_gtx1050.json) at
30 s. To regenerate it on a cooled device use the full 5 m case and
the 10 s output boundaries. Keep the restored state fixed for every
evaluation. The initial storm and the observation window are separate.

```python
from pathlib import Path
from floodwarp.model import advance
from examples.orton_bradley.run_model import build_model
from examples.orton_bradley.spatial_adjoint import recover

directory = Path("orton_bradley_v0.1.0")
checkpoint = Path("storm30.npz")
model = build_model(directory=directory, method="hancock", device="vulkan:0",
                    maximum_dt=.01125, rainfall_start_s=86250., timestep_predictor="legacy")
with model.solver as solver:
    for end in (10., 20., 30.):
        advance(model=model, end_time=end)
    assert solver.steps == 2667
    solver.save_checkpoint(path=checkpoint)

fit = recover(directory, iterations=12, fixed_clock=True, checkpoint_budget=2,
              maximum_dt=.01125, timestep_predictor="legacy", spinup=30.,
              spinup_checkpoint=checkpoint, interval=.044, target_slices=1)
```

The original laptop run used shorter cooling intervals between calls
during spinup. The saved storm has 2,667 steps. The fit used
`DW_VK_SURFACE_TAPE_MIB=160`. For a clock sensitivity check use
`target_slices=8` to generate observations on eight 5.5 ms intervals.
The estimator retains four steps of 11.25, 11.25, 11.25 and 10.25 ms.
This varies the synthetic observations alone. Neither clock differentiates
the timestep selection. A rejected estimation clock ends the trial.

With matched clocks the weighted data sum of squares fell from 2,814.83
to 9.21. The withheld RMS errors for the two momentum components fell
from 3.22e-6 and 2.61e-6 to 1.41e-7 and 9.93e-8 m²/s. Depth RMS moved
from 2.50e-8 to 2.06e-8 m. Manning log-error fell from 0.102 to 0.0126
while the infiltration log-error only fell from 0.176 to 0.163. A
44 ms window provides little evidence for infiltration recovery.
The optimizer hit the update limit. The final gradient infinity norm
was 2.70. Maximum absolute water imbalance was 4.31e-11 m³.

Mean binding, forward, reverse and gradient projection times across
15 calls were 139, 219, 435 and 46 ms. The 12.87 s active fit excludes
696.20 s of cooling in the optimizer. Wall time from model construction
through worker shutdown was 722.74 s including waits and checkpoint
loading. This excludes generation of the common storm state.

The eight-step targets changed the result even though the estimator
still used the identical four steps with zero CFL retries. At the true
parameters the timestep change alone produced RMS momentum differences
of 9.77e-7 and 9.49e-7 m²/s. These exceed the final fit errors. The
coarser estimator can therefore compensate for a timing discrepancy
by moving the parameters away from the generating field.

| After 12 updates | Matched targets | Eight-step targets |
|---|---:|---:|
| Weighted training sum of squares | 9.21 | 47.83 |
| Withheld weighted sum using training scales | 2.96 | 19.78 |
| Withheld depth RMS, m | 2.06e-8 | 2.47e-8 |
| Withheld x / y momentum RMS, m²/s | 1.41e-7 / 9.93e-8 | 4.98e-7 / 4.17e-7 |
| Manning log multiplier RMS error | 0.0126 | 0.0380 |
| Excess infiltration log multiplier RMS error | 0.1628 | 0.1623 |
| Mean forward / reverse, ms | 219 / 435 | 190 / 458 |
| Evaluations | 15 | 14 |
| Active fit / wall through close, s | 12.87 / 722.74 | 11.99 / 476.31 |

For the withheld score, sum the squared component RMS values scaled
by 2e6, 2e5 and 2e5 respectively and multiply by 1,024. Their weights
in the inversion remain zero. Both fits reached the iteration limit.
These costs include different thermal holds. Across both runs the
sampled peak GPU temperature was 84 °C and minimum free memory was
1,707 MiB. Refine the hydraulic clock against the observations of
interest before interpreting roughness recovery.
