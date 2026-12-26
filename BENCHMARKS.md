# Historical validation and performance evidence

The [spatial UI verification](validation/ui_spatial_review/MAIN.md) records the
promoted main source and its checks separately from the retained dev results.
The [current evidence index](validation/README.md) separates analytical controls,
independent FV1 comparisons, sparse/dense parity, restart tests and scientific
limitations. [v0.1.2 verification](validation/release_v0.1.2/REPORT.md) distinguishes
new interface/default/packaging checks from retained numerical evidence.
Run source regressions with `python -m pip install '.[test,ui]'` then
`python -m pytest -q`. Opt-in FV1 CUDA tests use the retained
`OVERLANDER_TEST_FULL_SWE_CUDA=1` flag.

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
LI, signed-difference, extent and hydrograph products.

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

## Historical v0.1.3 FV1 runtime and timestep metrics

The native modified-sparse FV1 implementation used by v0.1.3 matches the
retained measured runtime modules byte-for-byte. The following is **retained
completed-event evidence**, not a new timing run of the UI or latest package:

| Matched 72-hour FV1 implementation | Hydraulic [s] | Recorded component [s] | Accepted steps |
|---|---:|---:|---:|
| Modified sparse — v0.1.3 implementation | **1512.372** | **1599.164** | **1,570,053** |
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
