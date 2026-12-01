# FV1 timestep and Hancock precision qualification

The starting `dev` revision was `609970b5bbbce7fe18947e53203a69425e7a277b`.
The four synthetic cases keep the archived six-hour storms on 1,048,576-cell,
10 m grids. Orton Bradley uses the archived 48-hour HIRDS event with 24 hours
of recession on the 20 m grid (59,291 raster cells, 35,409 active).
The previous Manning sheet and shear-pulse evidence remains applicable to
the spatial FV1 formulation. The 30 mm sheet correction recovers the steep
slope and FREE outlet discharge. Corrected FV1 still spreads the shear pulse
to roughly 2.4 times its analytical width. [Manning and diffusion verification](../targeted_solver_review/REPORT.md)

## Method and timing

Each new event used one warmed timing on an RTX 4070 Ti SUPER, driver
595.99.02, Python 3.14.7 and Warp 1.17.0. Wall time includes loading prepared
inputs, construction, CUDA graph setup, solving, sampling and returning the
state, event maximum and water balance. Preprocessing and independent checks
were timed separately. The historical synthetic FV1 archive provides
hydraulic-loop time. Its plain and coastal output intervals differ from the
new runs late in recession. Archived Hancock plain totals include a separate
16 h restart and load. Coastal runs used the original 15-minute stage holds.
Hydrograph errors use time-weighted discharge intervals on common support
and normalise by the reference peak.
All cohorts use the archived physical parameters and CFL coefficient.
[Native benchmark inventory](../../research/floodwarp_methods_paper/fidelity/native_results/whole_storm_diagnostics.csv) · [Prior Hancock controls](../targeted_solver_review/REPORT.md)

## FV1 source-aware CFL envelope

The existing pre-source depth estimate used twice the cell-depth upper bound
in each direction. The new bound encloses post-source cell depth for every
candidate step inside the current forcing interval. It uses the upper rain
rate, available water, and the same frozen constant and exponential
infiltration capacity as the source update. Limited surface slopes are
monotone in the two incident differences, so the lower and upper stencil
depths bound each slope. Positivity gives a second cap on the excursion.
The hydrostatic cut can only lower depth. Rain dilutes the velocity and
proportional infiltration preserves it. The prescribed-stage endpoints and
the original characteristic ghost and source safeguards remain in the
reduction, including sonic drainage at a source-free stage boundary.
The method bounds the FV1 endpoint spectral rates under the existing CFL
rule. The dry-front Riemann fan, positivity limiter, reconstruction and
conservative flux are unchanged.

The uniform analytical lake at a 1,000,000 m datum gives a timestep ratio of
exactly `sqrt(2)` to rounding and retains zero momentum. A rising-rain test
with exponential infiltration, prescribed-stage wetting and a masked FREE
boundary checks nonnegative depth, water balance and exact dense–sparse
agreement. The 16-byte-per-cell scratch is regenerated after restart.

## Event runtime and accepted timesteps

Cells in the table give seconds / accepted steps. Historical synthetic FV1
seconds marked † cover the hydraulic loop. The matched Orton historical
control was timed through result return.

| Event (duration) | Historical FV1 | Corrected FV1, doubled | Corrected FV1, envelope | Hancock FP64 | Hancock FP32 Manning power | Hancock + FP32 wet faces |
|---|---:|---:|---:|---:|---:|---:|
| Spatial plain (52 h) | 35.74† / 48,849 | 47.53 / 51,708 | 41.67 / 37,285 | 33.75 / 41,683 | 30.15 / 41,683 | 28.02 / 41,683 |
| Coastal (32 h) | 183.92† / 85,542 | 361.23 / 120,147 | 290.91 / 86,463 | 351.12 / 93,487 | 318.27 / 93,487 | 290.87 / 93,487 |
| Incised (16 h) | 38.37† / 48,782 | 29.77 / 24,094 | 28.90 / 19,748 | 39.63 / 34,118 | 35.75 / 34,121 | 34.13 / 34,103 |
| Floodplain (28 h) | 138.20† / 74,331 | 282.43 / 97,177 | 229.23 / 70,334 | 267.04 / 79,979 | 239.03 / 79,980 | 216.43 / 79,980 |
| Orton Bradley (72 h) | 54.31 / 418,337 | 88.02 / 579,256 | 71.56 / 429,025 | 118.76 / 483,383 | 110.66 / 483,374 | 112.13 / 483,381 |

The envelope lowers step count by 18.0–28.0% and load-through-return time by
2.9–19.5%. The extra stencil traffic reduces the gain per step. Across all
gauges the largest normalised hydrograph error versus doubled FV1 was
0.0235%. All peak bins matched. The largest event-maximum depth RMSE was
0.142 mm and the largest point difference was 10.03 mm, both in Orton.
In Orton one cell crossed 10 mm, zero crossed 50 mm and one crossed 100 mm.
The largest mask change was 401 incised cells at 50 mm, with intersection
over union of 0.973. The largest final storage change was 0.64 m³ and the
largest absolute FV1 envelope mass residual was 7.41 × 10⁻⁸ m³.

## Formulation differences

Peak entries use the main outlet, except that the plain has no outlet flow
and uses the interior section. Each maximum extent is the count of native
cells above 10 / 50 / 100 mm at any time during the event. The complete
gauge times, volumes, storage and water ledgers are in the measured data.
The Hancock column uses FP32 Manning power and the wet-face option.

| Event | Peak discharge in m³/s, historical / corrected envelope / Hancock | Peak bin end in h, same order | Final storage in m³, same order | Maximum extent in cells, historical → corrected envelope → Hancock |
|---|---:|---:|---:|---|
| Spatial plain | 11.935 / 10.627 / 10.643 | 8.000 / 8.167 / 8.167 | 0 / 0 / 0 | 256039/90761/0 → 246834/100284/0 → 248525/100438/0 |
| Coastal | 131.717 / 112.592 / 112.551 | 5.333 / 5.333 / 5.583 | 64521 / 94864 / 99353 | 1033158/913543/39573 → 1043456/947419/39782 → 1043456/947234/39798 |
| Incised | 48.371 / 48.009 / 47.184 | 5.400 / 4.817 / 4.783 | 104 / 0 / 0 | 249435/61042/21934 → 364948/14758/0 → 358641/11845/0 |
| Floodplain | 141.054 / 123.480 / 123.695 | 6.000 / 5.917 / 5.917 | 32309 / 16669 / 18391 | 1014360/826759/18599 → 1040239/897189/5725 → 1040204/896536/5867 |
| Orton Bradley | 139.731 / 169.543 / 172.235 | 24.583 / 24.450 / 24.433 | 39276 / 39196 / 39008 | 17802/3536/2189 → 10412/2848/1932 → 8176/2756/1906 |

The correction materially changes the previous accuracy–cost relationship.
The corrected coastal and floodplain peaks are about 19 and 18 m³/s lower
than historical FV1 and close to the Hancock estimates. The corrected Orton
peak rises by about 30 m³/s. The independent 20 m RK2 archive gives 170.97 m³/s at
24 h 26 min. The corrected FV1 outlet hydrograph has roughly 0.4% NRMSE
relative to Hancock, while the peak-depth 10 mm footprints have only 0.75
intersection over union. Corrected FV1 and Hancock also differ on incised
outlet timing, hydrograph shape and local 50 mm maximum extent. The plain
and wet benchmark hydrographs agree closely after correction. These
matched grids measure formulation sensitivity. The independent spatial
evidence is still needed when selecting for local inundation accuracy.
[Orton RK2 archive](../fv2_review/regimes/20m_event.json)

## Hancock arithmetic and memory traffic

The wet contact-HLL option evaluates endpoint wave speeds and advective
flux terms in FP32. It computes the reconstructed depth difference and the
hydrostatic pressure in FP64, and adds a rounding margin to the reported
wave-speed bound. Wet/dry, boundary and out-of-range faces retain FP64.
The same shared FP64 face flux drives the state update and water ledger.
Depths, elevations, time, source increments and conservation remain FP64.
Hydraulic scratch arrays retain their existing widths. The 0.2 mm shallow-sheet and partly dry lake
controls use a 1,000,000 m elevation datum. The lake retained its initial
state to 10⁻¹⁴ and the sheet passed the existing mixed-Manning tolerances.

Each screening row uses one 600 s graph replay from a saved million-cell
state. The dry case has 16.7% positive-depth cells and dispatches 1,752 of
8,481 tiles. The coastal profile has 81.0% positive depth and uses dense
execution. Kernel attribution uses a separate 24-step trace. Each screening
run accepted 222 dry or 511 wet steps.

| Arithmetic or traffic variant | Dry wall (ms) | Dense wet wall (ms) | Primary per-step effect |
|---|---:|---:|---|
| Existing FP32 Manning power | 189.1 | 1,797.1 | Source 689 μs, predictor 888 μs, face 973 μs in wet trace |
| Existing settings through the new kernel | 188.2 | 1,782.9 | Conservative state matches bit for bit on both profiles |
| Guarded wet contact HLL | 182.3 | 1,629.2 | Face 211 → 151 μs dry, 973 → 650 μs wet |
| FP32 reconstructed velocity slopes | 188.6 | 1,750.9 | Wet predictor 888 → 801 μs |
| FP32 predictor advection | 194.4 | 1,735.0 | Wet predictor 888 → 768 μs |
| FP32 Manning momentum norm | 196.6 | 1,789.3 | Wet source 689 → 676 μs |
| Skip exact-dry source work | 196.7 | 1,787.7 | Wet source 689 → 674 μs, dry replay slower |
| Remove duplicate predictor scratch write | 200.1 | 1,842.3 | Wet predictor 888 → 982 μs |
| Pack velocity slope scratch in FP32 | 198.9 | 1,799.8 | 16 MiB less scratch, slower tiled execution |
| Wet HLL + FP32 velocity slopes + predictor advection | 175.2 | 1,524.9 | Wet predictor 888 → 683 μs |

The individual velocity and predictor changes had small or mixed wall-time
returns. The combined prototype has saved-state evidence from two cases.
The exact-dry source skip reproduced the hydraulic state and cost more on
the tiled workload. Raw FP32 storage of total normal
flux would round hydrostatic pressure differently from the balance terms.
A four-face pressure check at 20–80 mm depth gives a spurious one-step
unit discharge of up to 1.65 × 10⁻¹⁰ m²/s. Packing only velocity slopes
preserved FP64 geometry and removed 16 MiB, with a dry runtime penalty.

The guarded HLL path leaves the live allocation at 449.2 MiB dense and
449.3 MiB tiled at 1,048,576 cells, about 133 KiB of which is tile scheduling.
Corrected FV1 uses 260.4 MiB with the doubled bound and 276.4 MiB with the
envelope. On the Orton grid, Hancock uses 25.44 MiB and FV1 uses 14.75
or 15.66 MiB, depending on the depth bound.
These are Warp allocations. CUDA context and system memory are separate.

After the wet-face change, the dense predictor and two source passes
take about 886 and 689 μs per profiled step. Face evaluation still takes
650 μs and the conservative update another 427 μs. In the tiled dry trace
the predictor, source and face costs are about 215, 183 and 151 μs.
The seed scan and compaction add about 100 μs. Tiling retains dense state
storage and applies rainfall, stage forcing and the wetting halo before
selecting work. CUDA graphs keep the step loop on the device. These costs
support keeping the dense and tile modes and deferring spatial local time stepping.

## Hancock numerical consequences

The prior FP32 Manning depth-power change saves 6.8–10.7% against the
archived FP64 controls across the five horizons. Wet-face arithmetic cuts
an additional 4.5–9.5% on the four million-cell events. It was 1.3% slower
on Orton. Both precisions keep the same peak bins in all events. Compared
with full FP64, the wet-face option gives at most 0.019% hydrograph NRMSE,
0.136% relative peak change across all gauges, 0.0011 mm final-depth RMSE,
0.175 mm event-maximum RMSE and 0.62 m³ final storage change. The largest
absolute mass residual of the wet-face runs was 1.68 × 10⁻⁸ m³. All ten
same-formulation comparisons meet the existing depth, conservation,
hydrograph, storage and inundation limits. [Frozen tolerances](../ACCEPTANCE.md)

| Event | Event-maximum depth RMSE (mm) | Largest cell difference (mm) | Maximum extent crossings at 10 / 50 / 100 mm |
|---|---:|---:|---:|
| Spatial plain | 0.0033 | 0.592 | 0 / 0 / 0 |
| Coastal | 0.0000012 | 0.0000033 | 0 / 0 / 0 |
| Incised | 0.0078 | 0.578 | 2 / 15 / 0 |
| Floodplain | 0.0000016 | 0.000030 | 0 / 0 / 0 |
| Orton Bradley | 0.175 | 13.608 | 3 / 0 / 0 |

The prior 11.8 mm Orton discrepancy occurs at south-first row 145, column
92. FP64 reached 162.74 mm and FP32 Manning power reached 150.94 mm. The
cell sits on a steep internal channel edge, with a 6.81 m bed rise to its
eastern neighbour and event maxima of 434 and 3 mm immediately west and
east in FP64. The targeted replay reproduced both maxima in the minute
ending at 24 h 08 min. By the end of that minute, the two depths had fallen
to 43 and 38 mm. This locates the 11.8 mm difference on a short-lived local
pulse during the rising limb. The Manning-only path changed 5 / 2 / 1 cells at the three
event-maximum thresholds. Adding wet-face FP32 gives 163.98 mm at the
original cell. The new largest point difference occurs at row 174, column
85, in a deeper channel cell where the maximum changes from 2.130 to
2.144 m. The raw absolute maximum reflects local channel hydraulics at
these two cells. The threshold counts give the corresponding map impact.

## Production settings

- Keep adaptive Hancock, FP64 state and geometry, FP32 Manning depth power,
  and CUDA graphs as the general default. Select dense execution for
  extensively wet or uniformly forced grids. Select tiles when wetting and
  forcing are spatially concentrated. Measure the crossover on the production
  device and representative forcing.
- Use `flux_precision="fp32_wet"` for qualified million-cell Hancock
  workloads where the measured saving warrants it. For small Orton-like
  domains, the FP64 face path was faster than the mixed face path. Select
  `manning_precision="fp64", flux_precision="fp64"` for the FP64 control.
- For new corrected FV1 runs, use `cfl_depth_bound="trace_envelope"` if the
  additional 16 bytes per cell fit the GPU budget. Keep the doubled setting for
  exact replay of prior corrected FV1 checkpoints. The historical FV1 bed
  and source treatment remains available with `bed_reconstruction="constant"`.
- The highest remaining measured gain is in the dense predictor and source
  work. Full-event qualification of the combined predictor prototype would be
  justified for workloads dominated by large, wet rasters. The new source-skip
  and scratch-packing trials give little reason to change the tiled scheduler.

When selected, the new numerical options are captured in the checkpoint
identity. Older checkpoints retain their original numerical choices.
The UI and exported run metadata report FP64 state storage separately from
operator precision.

The synthetic grids reused prepared inputs. Preparing the archived 20 m
Orton input took 0.46 s. Independent field and hydrograph validation took
about 1.8 s, and the separate Orton point replay and default-face profile
check took about 65 s. Those times are outside the performance table.

The pinned `python -m pytest -q` CPU and CUDA suite passed with 2,037
tests and 60 skips. The focused regressions cover timestep selection, stage
wetting, restart replay, shallow mixed arithmetic, and exported precision.

[Measured event data, profiles and numerical gates](qualification.json)
