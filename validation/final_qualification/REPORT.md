# FloodWarp production qualification

Measurements use the prepared Purau and Orton Bradley inputs on an RTX 4070
Ti SUPER with driver 595.99.02, Python 3.14.7 and Warp 1.17.0. Warmed
load-through-result timing includes model construction, graph capture, accepted
steps, hydrograph sampling and final field and ledger retrieval. The matched
Purau runs use 15-minute samples and the Orton Bradley runs use five-minute
samples.
Each timing is a single complete event. The mapped physical inputs and the
CFL coefficient are fixed within each matched comparison.

## Numerical controls

New limited-linear FV1 uses the source-aware trace envelope with dry-side
HLL fan speeds. For wet left and dry right, the outward fan reaches
`u + 2√(gh)`. At a left dry front it reaches `u − 2√(gh)`.
The reduction bounds post-source depths through the current rain interval,
then encloses the positivity-limited traces. The hydrostatic cut can remove
up to the adjacent centre-bed step because both limited bed traces move
towards each other. The extra gravity-wave term applies where the facing
trace can be dry, including prescribed-stage ghosts. If an uphill neighbour
stays dry throughout the source interval, both bed traces are constant and
the sill height can be subtracted exactly from the incoming depth bound.
An unsubmerged sill therefore imposes no extra dry-fan constraint. Uniform
wet interiors retain the endpoint envelope. The global step uses the same CFL
coefficient, conservative update, limiter and water ledger.
[Analytical dry-state solution](https://www.clawpack.org/riemann_book/html/Shallow_water.html)

When both face depths are at or below the dry threshold, FV1 and Hancock
use symmetric HLL speeds of ± the larger film gravity-wave speed. The
one-sided fan still applies when exactly one face state is wet. A stationary
0.05 mm film in the centre of three closed, flat 1 m cells transfers 1.107%
of its initial volume to each neighbour in one second. Depth stays
nonnegative and the water ledger closes in both directions on CPU and CUDA.
A lake at rest over a bed step also retains its initial state.
[Thin-film and lake controls](../../tests/test_fv1_trace_cfl.py)

The focused checks exercise the analytical uniform lake, a dry neighbour,
a steep sill that cuts a wet neighbour dry, rain-driven wetting, a sonic
stage and dense/sparse agreement under rising rain, stage inflow and
exponential infiltration. The replay checks cover the original doubled
depth and the endpoint-only trace revision. The hydraulic identity records
the latter as it appeared in historical files. The descriptive checkpoint
metadata records resolved arithmetic and scheduling. [FV1 checks](../../tests/test_fv1_trace_cfl.py)

Hancock's combined candidate uses FP32 wet contact-HLL, reconstructed
velocity slopes and predictor momentum advection. FP64 covers conservative
state, bed and surface geometry, continuity, hydrostatic pressure, time,
the midpoint acceptance checks and water accounting. The lake test spans
a partly dry bed at a 1,000,000 m datum. The 0.2 mm Manning sheet and its
interior transport retain the existing tolerances. [Hancock checks](../../tests/test_hancock_manning_precision.py)

## Complete events and Purau runtime attribution

On the 20 m Orton Bradley event, adding the uphill-sill condition
reduced accepted steps from 645,166 to 427,825 over 72 hours. The
initial dry-fan trial took 106.4 s with sparse scheduling and the
updated trial took 79.6 s with dense scheduling. The accepted-step
comparison isolates the CFL change because scheduling preserves
the hydraulic operator. The timings include the scheduling difference.
[Initial trial](orton20_fv1_sparse.json) · [Updated trial](orton20_fv1_dense.json) · [Field and hydrograph comparison](orton20_cfl_comparison.json)

At 10 m, the FP64-face Hancock control took 435.4 s for 724,047 steps and
the combined candidate took 423.5 s for 723,971 steps. Outlet NRMSE was
0.0047%, the peak occurred in the same five-minute bin, and the event
maximum-depth RMSE was 0.40 mm. There were 25, 4 and 3 threshold crossings
at 10, 50 and 100 mm. The largest change in a single cell was 47 mm.
Both used about 102 MiB of Warp pool memory. The wet-face-only control
took 445.8 s for 724,027 steps. Adding the predictor reduced time by
5.0% against that control and by 2.8% against the factory FP64-face path.
[Wet-face control](orton10_wet_faces_dense.json) · [Wet-face versus combined fields](orton10_wet_faces_comparison.json) · [FP64-face control](orton10_hancock_dense.json) · [Combined candidate](orton10_combined_dense.json) · [Direct comparison](orton10_combined_comparison.json)

The 10 m Orton grid aggregates the prepared 5 m terrain and covers 237,164
raster cells and 140,417 active cells.
All four 72-hour runs peaked in the interval ending at 24 h 25 min.
The 10 m FV1 timing predates the uphill-sill condition, whose effects
were measured at 20 m and in the final Purau replay.

| 10 m Orton method | Seconds / accepted steps | Peak (m³/s) | Outlet volume (m³) | Final storage (m³) | Extent at 10 / 50 / 100 mm (km²) |
|---|---:|---:|---:|---:|---:|
| Corrected FV1, initial dry-fan trial | 422.4 / 947,243 | 173.947 | 1,654,719 | 18,861 | 3.455 / 0.926 / 0.643 |
| Hancock FP64 faces | 435.4 / 724,047 | 174.347 | 1,656,905 | 18,869 | 2.935 / 0.897 / 0.630 |
| Hancock FP32 wet faces | 445.8 / 724,027 | 174.375 | 1,656,889 | 18,869 | 2.935 / 0.897 / 0.630 |
| Hancock combined | 423.5 / 723,971 | 174.352 | 1,656,883 | 18,869 | 2.934 / 0.897 / 0.630 |

The 10 m FV1 result used about 62.6 MiB of Warp pool memory. The
three dense Hancock versions used about 101.6 MiB each. Water balance
residuals were below 1.3 × 10⁻⁸ m³. The active-cell median and 95th
percentile event maximum depths were 5.4 and 84.3 mm for FV1, and
4.3 and 80.2 mm for combined Hancock. The native 5 m Orton archive
supplies older FV1 and LI controls. The new complete-event comparison
covers 10 m Orton and native 5 m Purau.
[10 m FV1 receipt](orton10_fv1_sparse.json) · [Native 5 m Orton archive](../../examples/orton_bradley/COMPARISON.md)

The 70 min 26 s initial Purau diagnostic used the prepared 5 m terrain with
zero infiltration and 87 stage faces mapped from an archived line. It
completed 48 hours, with 1,321,598 steps and 4.973 million m³ exported.
The earlier reference used the same 1,003,460-cell raster, including 660,178
active cells, with its actual 89 stage faces and mapped exponential
infiltration. That reference took 26.58 min wall time over 72 hours,
including checkpoint IO and one recovery, or 23.44 min measured hydraulic
time. It infiltrated 2.415 million m³ and exported 2.584 million m³.
The different source and boundary configuration makes the 70-minute
diagnostic unsuitable as a matched runtime or accuracy comparison.
[Initial Purau diagnostic](purau5_fv1_sparse.json)

On the archived Purau crest with the exact physical inputs and cumulative
soil state, one 300 s model window gave the following results.

| Method | Accepted steps | Hydraulic seconds | Milliseconds per accepted step |
|---|---:|---:|---:|
| Historical constant-bed FV1 | 2,417 | 5.20 | 2.15 |
| Corrected FV1 with the dry-fan envelope | 2,976 | 9.54 | 3.20 |
| Hancock with FP32 wet faces | 3,432 | 12.09 | 3.52 |
| Hancock with the combined predictor | 3,432 | 11.28 | 3.29 |

The matched window shows both a larger number of steps and more work per
step for corrected FV1. Combined Hancock reduced the wet-face control
time by 6.8% in this window. These saved-state data locate the peak-flow
cost and do not establish complete-event savings in Purau.
[Matched crest timings](purau5_matched_cost_probe.json)

A fresh corrected FV1 replay of the exact archived Purau inputs completed
all 72 hours in 43 min 06 s with 1,356,760 accepted steps and about 264.5 MiB
of Warp pool memory. The runtime was 62% above the earlier archival
wall measurement. Relative to the archive, outlet NRMSE was 1.14%, the
peak rose from 69.42 to 69.68 m³/s and moved one 15-minute bin earlier,
and total discharge increased by 0.028%. Final water storage was
12,208 m³ versus 12,150 m³, with a residual of 3.26 × 10⁻⁸ m³.

| 72-hour Purau result | Wall time / accepted steps | Peak (m³/s) | Outlet volume (m³) | Final storage (m³) | Extent at 10 / 50 / 100 mm (km²) |
|---|---:|---:|---:|---:|---:|
| Archived constant-bed FV1 | 26:35 / 1,267,494 | 69.42 | 2,584,041 | 12,150 | 1.512 / 0.534 / 0.369 |
| Corrected FV1 | 43:06 / 1,356,760 | 69.68 | 2,584,759 | 12,208 | 1.032 / 0.433 / 0.321 |
| Hancock with FP32 wet faces | 1:04:44 / 1,499,484 | 69.61 | 2,585,324 | 12,187 | 0.988 / 0.424 / 0.313 |
| Hancock combined | 1:02:02 / 1,499,477 | 69.62 | 2,585,323 | 12,187 | 0.988 / 0.424 / 0.313 |

In the matched Purau comparison, maximum-depth IoU was 0.580, 0.763
and 0.816. Maximum-depth RMSE was 15.2 mm across the active domain and
152 mm along the prepared channel mask. Compared with the final-depth
RMSE of 0.924 mm, the larger maximum-depth differences show sensitivity
during the event. The archival reference establishes a formulation
comparison at 5 m. A finer independent Purau solution under the same
forcing and boundaries would be needed to rank local map accuracy.
[Archived setup and result](purau_archived_reference.json) · [Corrected FV1](purau5_matched_fv1_sparse.json) · [Field comparison](purau5_matched_fv1_comparison.json)

The dense wet-face Hancock run took 1 h 04 min 44 s for 1,499,484
steps and about 430 MiB of Warp pool memory. It agreed with corrected FV1
to 0.31% outlet NRMSE and peaked in the same bin. The maximum-extent IoUs
were 0.902, 0.948 and 0.944 at 10, 50 and 100 mm. Event maximum-depth
RMSE was 5.4 mm across the domain and 54 mm inside the prepared channel
mask. The largest point difference was 0.40 m. At the common outlet-peak
snapshot the 95th-percentile speed in channel cells wet to at least
100 mm in both runs was 4.50 m/s in FV1 and 4.64 m/s in Hancock.
[Wet-face event](purau5_matched_wet_faces_dense.json) · [Matched formulation comparison](purau5_fv1_vs_hancock.json)

The combined predictor saved 161.3 s (4.2%) against wet-face Hancock,
with seven fewer accepted steps and the same 430 MiB peak Warp pool use.
The two Hancock hydrographs differed by 0.0036% NRMSE and peaked at
25 h 15 min. Event maximum-depth RMSE was 0.34 mm over active cells and
4.2 mm in the channel mask, with 19, 8 and 9 threshold crossings at
10, 50 and 100 mm. Three active cells differed by more than 50 mm. The
largest difference, at south-first row 776, column 331 in the channel
mask, was 189 mm (0.312 m with wet-face and 0.500 m with combined).
The adjusted arithmetic can matter to pointwise hazard estimates even
when the footprint and hydrograph agree. Its residual was 4.99 × 10⁻⁷ m³,
approximately 10⁻¹³ of rainfall volume. All three current Purau runs
completed with finite, nonnegative depths.

Compared with corrected FV1, combined Hancock had 0.314% hydrograph
NRMSE and 0.902, 0.948 and 0.944 extent IoU. The active-cell median and
95th percentile event maximum depths were 1.58 and 13.69 mm for FV1,
and 1.25 and 12.97 mm for combined Hancock. The largest formulation
difference was 0.400 m in the channel mask. Against archived constant-bed
FV1, corrected FV1 was closer in the outlet hydrograph and maximum-depth
field. The archive is a same-grid formulation control with unknown local
error relative to a finer solution.
[Combined event](purau5_matched_combined_dense.json) · [Wet faces versus combined](purau5_matched_wet_faces_dense_vs_combined.json) · [Corrected FV1 versus combined](purau5_matched_fv1_sparse_vs_combined.json) · [Combined versus archive](purau5_matched_combined_dense_vs_reference.json)

## Interpreting the Orton Bradley inundation differences

At 20 m, the 72-hour maxima from endpoint-only FV1 trace revision 1 and
adaptive Hancock with FP32 Manning power and wet faces give 0.749, 0.923 and 0.932
intersection-over-union at 10, 50 and 100 mm. Among 2,672 disagreements at
10 mm, 2,454 cells are FV1-only and 218 are Hancock-only. In 2,669 of these
cells both peak depths stay below 50 mm. About 70% are within one cell
(including diagonals) of the other footprint and 39 are within 200 m of a
stage face. The asymmetric fringes on steep tributaries are consistent
with greater FV1 wet-front spreading on the same input terrain. The
analytical shear pulse independently shows greater FV1 momentum diffusion.
This comparison leaves individual contributions from momentum
reconstruction, source splitting and time integration unresolved.
[Difference map](orton20_extent.png) · [Spatial measurements](orton20_spatial.json) · [Analytical shear pulse](../targeted_solver_review/DIFFUSION.md)

Large local channel and near-coast differences can coexist with high
50 and 100 mm footprint agreement. At the largest 20 m disagreement,
89 m from a stage face, FV1 reaches 0.644 m, Hancock 0.129 m and
adaptive RK2 0.248 m. All exceed 100 mm there. Across the common active
grid, maximum-depth RMSE against the archived RK2 field is 12.0 mm for
FV1 and 4.7 mm for Hancock. The RK2 archive ends at 48 h. The available FV1 and Hancock maps extend
to 72 h. RK2 uses the same 20 m
terrain and related MUSCL reconstruction, so the comparison supports
formulation sensitivity on that grid. At 10 m the archived forcing and
the measured Hancock candidate have virtually all threshold maxima by
48 h. [Selected adaptive RK2 event](../fv2_review/regimes/final/20m_fv2_adaptive_dense.json)

For the 20 m outlet comparison, native interval volumes were summed into
five-minute bins over the common first 48 hours. Mean net discharge in each
bin determines the peak and its interval-end time. NRMSE uses the binned RK2
peak for normalization. The FV1 runs and the RK2 reference were archived
before the thin-film correction above.

| Archived 20 m numerical revision | Archive cadence / horizon | Peak (m³/s) | Peak bin end | 48 h exported volume (m³) | NRMSE vs RK2 | Peak error / lag | Export error |
|---|---|---:|---|---:|---:|---:|---:|
| Selected adaptive MUSCL with ordered bed/velocity and SSP-RK2, dense | 1 min / 48 h | 167.191 | 24 h 30 min | 1,618,869.60 | Reference | Reference | Reference |
| Limited-linear FV1, dry-fan trace revision 2 with uphill-sill condition, dense | 5 min / 72 h | 167.332 | 24 h 30 min | 1,614,755.75 | 0.647% | +0.0843% / 0 min | −0.2541% |
| Limited-linear FV1, initial dry-fan trace revision 2, sparse | 5 min / 72 h | 167.332 | 24 h 30 min | 1,614,749.71 | 0.647% | +0.0844% / 0 min | −0.2545% |
| Limited-linear FV1, endpoint-only trace revision 1 | 1 min / 72 h | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| Adaptive Hancock, FP32 Manning power and FP32 wet contact-HLL faces | 1 min / 72 h | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |

The two one-minute candidates retain summary receipts. Their interval
series are unavailable, so five-minute NRMSE, peak discharge, peak timing
and 48-hour export cannot be recalculated. [Common-window discharge comparison](orton20_hydrograph_reference.json) · [Earlier run summaries](../next_performance_review/qualification.json)

The existing 1 m Orton coastal-tile reference separates represented terrain
from hydraulic spacing. For the historical FV1 within that tile, refining
hydraulic spacing from 5 m to 1 m at fixed terrain changed the maximum-depth
field by 2.9 mm RMSE. Switching to native terrain at the same 1 m hydraulic
spacing changed it by 73.4 mm, including representation of the mask, forcing
and stage contacts. Tile cut edges were closed and the finding concerns
resolution sensitivity in that window. [Fixed-terrain versus native-terrain comparison](../fv2_review/storm_geometry.md)

## Terrain-based selection

On these grids the median adjacent elevation drop was 2.25 m for 10 m
Orton Bradley and 1.36 m for 5 m Purau. Their valley-width proxies were
about two cells wide and median Manning n was 0.045 in both. The Orton
active-domain mean slope was 0.40 and Purau's was 0.48. In Orton Hancock,
about 21% of active cells crossed 10 mm and the median maximum depth on
that footprint was about 22 mm. The shallow depth relative to local
elevation drops helps explain why outlet agreement can coexist with
resolution-sensitive tributary wetting. Rainfall was spatially uniform
in Purau and mapped in Orton Bradley. Slope, roughness, width relative
to grid, activity and expected Froude number give context for a
comparison. This two-site evidence cannot estimate independent predictive
weights for these covariates.

Use a reference-checked hydrograph comparison to assess corrected FV1 for
discharge applications. For detailed inundation, also check threshold
footprints, maximum depths and local channel flow against an independent
reference, including a finer DEM where the grid under-resolves controls.
The production advisor ranks complete-event results that satisfy the
application's error limits and abstains when the necessary evidence is
missing. The historical fit is still available with an explicit model path.
[Advisor inputs and acceptance metrics](../../docs/INPUTS.md#terrain-based-solver-selection)


## Production defaults and remaining cost

Keep limited-linear bed reconstruction with the dry-fan trace envelope for
new FV1. Historical constant beds, doubled depth and endpoint-only traces
remain selectable for checkpoint replay. Keep adaptive Hancock with
FP32 Manning depth power, FP64 faces and FP64 predictor as the general
factory settings. Retain the combined predictor as an opt-in. Its
complete-event saving against wet-face Hancock was 4.2% in Purau and
5.0% in Orton Bradley. Use it where the local depth differences fit the
application's error limits. Retain explicit wet-face and fully FP64 options.

Keep CUDA graphs enabled where supported. Use dense Hancock for broad wet or
uniformly forced terrain and tiles for spatially concentrated active areas.
FV1 keeps exact sparse scheduling and a dense override. Purau's wet crest
used more than 70% of the raster tiles and triggered the dense fallback.
Choosing dense directly saved only 1.9% in the zero-infiltration crest
window. GPU allocation alone did not limit the runs.

The archived profiled dense Hancock step spent roughly 886 μs in the
predictor, 689 μs in the source passes, 650 μs in face evaluation and
427 μs in the update after wet-face FP32. The combined prototype reduces
predictor work while those other passes remain. Purau also exhibits
substantial per-step FV1 reconstruction and CFL cost at its steep,
widely wet crest. The end-to-end evidence justifies the dry-sill correction
and explicit arithmetic choices. Further kernel work would need a
measurable reduction on the actual deployment workload.
[Archived kernel breakdown](../next_performance_review/REPORT.md) · [Scheduling and occupancy evidence](../hancock_long_storm_review/REPORT.md)

The pinned Python 3.14 CPU and CUDA suite passed with **2,045 passed** and
60 skipped. The separate packaged 200 m installation crop completed with
FV1 and LI at approximately 10⁻¹⁵ and 10⁻¹² m³ residuals.
Its historical Purau filename refers to Orton Bradley Park.

The prepared elevation sources retain their original CC BY 4.0 data credits.
[Terrain attribution](../../THIRD_PARTY_NOTICES.md)
