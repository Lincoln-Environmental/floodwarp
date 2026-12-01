# Targeted FloodWarp solver qualification

The baseline is `7aac079bae02c87ee31dc3ec5b41c9e601163d69` on `dev`.
The FV1 correction reproduces the exact 30 mm Manning sheet discharge at
the interior and FREE sections. New factory FV1 models with endpoint HLL
fluxes select `bed_reconstruction="limited_linear"`. Corrected FV1
reduces wet-front and gravity-pulse error on the 5 m controls, while both
FV1 modes spread the shear pulse to about 2.4 times its exact width.
[Manning verification](FV1.md) · [Diffusion controls](DIFFUSION.md)

## Matched Hancock runs

The four synthetic cases each have 1,048,576 cells on the archived 10 m
grids. They use the original six-hour storms. The Orton Bradley control
uses 59,291 raster cells at 20 m, of which 35,409 are active, and the
existing 48-hour HIRDS design storm followed by 24 hours of zero rain.
Adaptive limiting, CUDA graphs, the CFL policy, forcing fields, stage
closures, and the output cadence match within each comparison. Dense
execution is used for the coastal wet case. The other cases use tiles.
[Native benchmark inventory](../../research/floodwarp_methods_paper/fidelity/native_results/whole_storm_diagnostics.csv) ·
[Incised reference](../../research/floodwarp_methods_paper/fidelity/outlet_results/README.md) ·
[Orton reference](../fv2_review/regimes/20m_event.json)

The device was an RTX 4070 Ti SUPER with 16 GiB, driver 595.99.02,
Python 3.14.7 and Warp 1.17.0. One warmed timing per configuration covers
loading the prepared inputs, constructing the model, capturing and
solving the graph, reading the gauges, and returning state, peak depth
and water balance. The synthetic terrain and forcing files were already
prepared. Rebuilding the prepared Orton grid took 0.46 s, outside the
listed times. The field comparisons and profiler replays were timed
separately from the solves.

| Case | Timed duration | Before FP64 (s) | Optimised FP64 (s) | FP32 Manning power (s) | Accepted steps before / mixed |
|---|---:|---:|---:|---:|---:|
| Mostly dry spatial plain | 16 h | 21.46 | 21.09 | 19.08 | 23,164 / 23,164 |
| Coastal wet, archived stage holds | 32 h | 351.12 | — | 318.27 | 93,487 / 93,487 |
| Incised catchment | 16 h | 40.24 | 39.63 | 35.75 | 34,118 / 34,121 |
| Low-gradient floodplain | 28 h | 269.65 | 267.04 | 239.03 | 79,979 / 79,980 |
| Orton Bradley | 72 h | 122.55 | 118.76 | 110.66 | 483,383 / 483,374 |

The matched FP64 runs reproduced the baseline conservative state,
maximum-depth field, sampled hydrographs, water ledgers and accepted
step counts. A separate coastal control with fixed stage took 204.86 s
before and 205.31 s after the exact FP64 changes, with identical outputs.
The 32-hour replay in the table uses the original 15-minute stage holds.
The incised main outlet peaked at
47.184055 m³/s in the minute ending at 4 h 47 min, matching the archived
direct-outlet study. Orton's net outlet peaked at 172.187495 m³/s in the
minute ending at 24 h 26 min. The independent 20 m RK2 archive gives
170.971005 m³/s in the same minute. It uses the same HIRDS rainfall and
physical grid. This is an inter-formulation comparison.

## Recession and numerical checks

The plain timings above share a common 16-hour prefix. The continuation
through the archived 52-hour terminal horizon uses each precision's
returned depth, momentum and event maximum, with constant-capacity soil
inputs and zero rainfall. The initial CFL proposal and incremental
accounting are rebuilt, and the continuation timings include a separate
load and return. The coastal run continues without interruption through
its 32-hour terminal horizon.

| Plain recession from 16 to 52 h | Before FP64 | FP32 Manning power |
|---|---:|---:|
| Additional load-through-return time | 12.65 s | 11.08 s |
| Additional accepted steps | 18,519 | 18,519 |
| Time for both windows combined | 34.12 s | 30.15 s |
| Accepted steps for both windows | 41,683 | 41,683 |
| Terminal section and outlet discharge | 0 m³/s | 0 m³/s |

Both plain continuations reached zero surface storage, matching the
archived terminal state. The incised cases reached zero surface
storage at 16 hours. The 28-hour floodplain retained ponded water
and outlet discharge during the last two hours stayed below 1% of peak.
Coastal terminal outlet discharge was 0.562 m³/s, about 0.5% of peak.
Orton had zero outlet discharge during the final two hours.

The default mixed solver reduced runtime by 9.4% to 11.6% across the
completed horizons. It preserved every peak time at the output cadence.
The largest peak difference was 0.111% at an internal Orton gauge and
the Orton outlet peak changed by 0.032%. Hydrograph NRMSE was at most
0.019%. The largest final depth RMSE over the raster was 0.0011 mm.
Orton's event maximum-depth field had the largest RMSE at 0.139 mm,
with a maximum absolute change of 11.8 mm at a single cell. The Orton
final wet masks agreed at 1, 50 and 100 mm. Across the five cases the
1 mm final wet-mask Jaccard index was at least 0.99974.

All runs met the frozen mass-residual tolerance. The largest absolute
residual was 1.86 × 10⁻⁷ m³ across the two precisions. The dry and
floodplain prefixes reproduced the archived hydrographs exactly.
The first eight hours of FP64 coastal discharge also matched every
archived sample with the 15-minute stage holds. The independent
field comparison took 2.08 s.

## What changed the cost

The timings below use the same saved million-cell states for a 600 s
graph replay. Individual kernel costs come from a separate 24-step
uncaptured trace. The dry rain case has 16.7% positive-depth cells and
1,752 of 8,481 tiles scheduled in this window. The coastal case has
81.0% positive-depth cells during the fixed-stage recession control.
The archived coastal storm averaged 99.8% positive-depth cells during
its first eight hours.

- The CUDA tile seed scan uses one block per tile, one block vote and
  one flag write. It skips forcing reads after finding exact nonzero
  state and preserves initial films, rising rainfall from zero,
  stage-forced cells and the existing wetting-front halo. The seed scan
  fell from 117 to 94 µs in the dry runoff window and from 85 to 27 µs
  on the fully drained incised state. The tiled-only graph replay
  went from 224 to 219 ms in dry runoff and from 2.05 to 1.47 ms in
  the fully drained state.
- FP64 CFL extrema are aggregated per active CUDA warp where the
  device has hardware integer warp reductions. Integer ordering of
  the positive binary64 values preserves the exact extrema. The dry
  graph replay moved from 219 to 216 ms. Dense wet replay was flat
  within about 0.2%. The kernels retain the common global CFL policy.
- Face kernels write zero scratch only on skipped faces. Accepted
  face accounting skips volume and boundary work when both contributing
  discharges are zero. Together these changes reduced dry graph replay
  from 216 to 210 ms, and the coastal accepted-face passes from 228 to
  215 µs per traced step. The shared conservative face fluxes are
  unchanged.
- The mixed arithmetic evaluates `h^(7/3)` in FP32 within a normal
  arithmetic range. Depth, momenta, terrain and differences,
  the momentum norm, CFL bounds and water ledgers stay FP64. The
  coastal source passes fell from 1,083 to 688 µs per trial and the
  graph replay from 2,000 to 1,794 ms. The dry source passes fell
  from 275 to 182 µs and graph replay from 210 to 197 ms.
- A separate prototype computed the full Manning coefficient in
  FP32. It was faster in the isolated coastal window at 1,729 ms,
  with more operations subject to the FP32 exponent range. The
  narrower production option leaves those operations in FP64.
  A graph prototype reduced launch bounds at low tile counts. It
  saved about 1% in the active dry runoff window beyond the retained
  changes and required nested conditional graph capture. It was
  excluded from the working solver.

At a 1,000,000 m terrain datum the FP32 elevation spacing is 62.5 mm.
The mixed path retains FP64 elevation differences and passed the
0.2 mm Manning sheet comparison. FP32 conservative depth would also
lose a 10⁻¹⁰ m per-step rain increment at 30 mm depth. The retained
precision split keeps both quantities in FP64.

The previous study already fused reconstruction and prediction,
reused inverse depth and stage storage, and evaluated compact face
lists and post-source scheduling. Current interior faces use their
HLL wave speeds for both transport and CFL. The adaptive stencil and
shared face flux preserve those algorithms. Device graphs keep the
CFL loop on-device with a single return synchronization per reported
interval. [Prior profiling and rejected variants](../hancock_long_storm_review/REPORT.md)

## Memory and deployment

At 1,048,576 cells the live CUDA allocation was approximately 449.2 MiB
dense and 449.3 MiB tiled, including about 133 KiB of scheduling arrays.
Orton used a 25.4 MiB high-water allocation. The arithmetic change keeps
array widths fixed. These figures are Warp device allocation, with
driver and display context memory accounted separately. The dense state,
bed and forcing, slopes, face scratch and cumulative ledgers dominate
memory. Tiling reduces work on those arrays while storage remains dense.

The next runtime limits are source work, HLL fluxes and the Hancock
predictor. In the coastal profile those three groups together account
for about 72% of the baseline kernel time. The clock and its reduction
are shared across the grid, but the observed kernel costs and the
previous directional-clock trials give no basis to prioritise spatial
local time stepping. Orton's historical one-second maximum alone
requires at least 259,200 steps through 72 hours. The qualified runs
preserve that control and all CFL guards.

New factory models use adaptive Hancock with FP32 Manning depth power,
FP64 state and CUDA graphs. Select `manning_precision="fp64"` when a run
needs historical arithmetic or its results depend on very local
maximum-depth thresholds. Choose tiles for cases with spatially
restricted rain, boundary forcing and wetting, and dense execution
when most of the raster is scheduled. Measure the crossover on the
intended hardware. Further optimisation should target source and
face work on representative production cases.

The full pinned CPU and CUDA suite passed with 2,032 tests and
60 skips. It includes the FV1 analytical sheet, dry-shore lake,
restart and CUDA controls, the shallow mixed-Manning check, and saved
factory configuration replay.

[Measured data, field comparisons and profiles](qualification.json)
