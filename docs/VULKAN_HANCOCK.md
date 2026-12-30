# Direct Vulkan Hancock qualification

FloodWarp owns model construction, hydraulic laws and validation.
`device="vulkan:0"` selects the resident FP64 finite-volume worker in
[GPU Execution](https://github.com/pdurney93/Gpu-execution/tree/main/native/rust/vulkan-solver).
Install the direct wheel alongside Warp. Verify the adapter returned by
`prepare()` and the `direct_vulkan` label before timing. The public
[examples](../README.md#direct-vulkan-on-structured-hancock-models)
include setup, restart and the output contract.

## Decisions

* For smooth gravity-limited flows test pressure first. On the channel
  a resident Vulkan plan advanced 20 s in 66 ms with pressure and
  165 ms without. Keep explicit Hancock for rapidly changing shallow
  fronts, small jobs and models without clock-refinement evidence.
* Compare with graph-enabled CUDA for the intended outputs. Vulkan
  won the packed channel, lost the smooth projected basin and took
  39.19 s versus 21.76 s for the compressed refined hour.
* Keep cost-based switching opt-in. It selected the expected method
  on two controls. Trying alternatives can cost more than it saves,
  and their accepted timesteps change the future hydraulic state.
* Use fixed-clock native adjoints for short calibration windows.
  Gauge and gradient agreement is strong away from branch ties.
  The current evidence supports synthetic inversions and a reduced
  six-week channel. Full seasonal inversion on a refined floodplain
  remains unqualified.

## What to run

| Hydraulic operation | Warp CPU | Warp CUDA | Rust CPU | Direct Vulkan |
|---|---|---|---|---|
| Structured explicit Hancock | Yes | Yes, graphs | Yes | Dense and tiled |
| Uniform pressure, global or local wet-front band | Yes | Yes | Yes | Yes |
| Signed quadtree and block Hancock | Yes | Yes | Yes | Yes |
| Signed single-rate pressure | Dense | Dense | Dense or compact | Dense or compact |
| Packed pressure corridor and two-rate exchange | Yes | Yes | Yes | Yes |
| Occupancy switching | Yes | Yes | Yes | Yes |
| Measured switching | — | — | Opt-in | Opt-in |
| Signed single-rate tangent and transpose | Reference for primal | Reference for primal | Explicit and pressure | Explicit and pressure |
| Signed multirate sensitivities | — | — | — | Forward only |

For a new flood, start with explicit Hancock and retain the calibrated
clock. Keep CUDA graphs where supported and leave them off for spatial
local timestepping. On uniform square cells test `implicit_gravity=True`
when gravity waves dominate. A small advancing front can take short
explicit steps while smooth water projects. A rejected pressure or CFL
trial cannot contribute to the accepted volume ledger. An unsuitable
projection returns to explicit hydraulics on the same device.

On a signed grid first test a pressure corridor within the fine-cell
subcycle mask. Compare packed multigrid with diagonal PCG. Check the
wet front and outlet against a shorter clock before enabling a different
step predictor. Use a fixed method for reproducibility.
The optional measured survey samples ordinary accepted intervals,
compares seconds per simulated second, and requires a 12% improvement
to replace its incumbent. A change in occupancy or sustained increase
in cost triggers review. Timing does not define a differentiable control.

## Algorithms and evidence

The earlier [translation experiments](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/2cfb777/validation.md)
exercised local switching on software Vulkan. They also exposed limits
in the generic compiler and object translation. Those tests provide
numerical examples. All physical measurements here use direct execution.

Structured projection uses the existing Hancock predictor with explicit
momentum advection, face-based pressure links, positive donor limits,
friction and split sources. See `shaders/surface_gravity.glsl` and
`surface_band.glsl`. Signed meshes use actual face lengths and cell areas,
a persistent pressure graph and PCG on the area matrix plus the weighted
incidence Laplacian. The preconditioner topology is reused. Water depth,
timestep and wet extent change the weights and diagonal. Pressure
continuations retain the Krylov state across command blocks and check
the true residual before correction. The diagonal variant fuses the
Jacobi product with the reductions. Coarse grids can cost more than
they save on narrow corridors.

| Matched physical GTX 1050 workload | Vulkan | CUDA | Interpretation |
|---|---:|---:|---|
| 512 × 256 corridor, 20 s explicit | 165 ms | 395 ms | 182 steps |
| Same corridor, local pressure | 66 ms | 110 ms | 19 steps |
| North–south channel, 40 s explicit | 148 ms | 305 ms | Vulkan tiles, CUDA hybrid |
| Same channel, local pressure | 149 ms | 591 ms | 41 of 103 Vulkan steps projected |
| Curved rain basin, 240 s with losses | 260 ms | 275 ms | Local pressure enabled |
| Deep basin, explicit | 784 ms | 864 ms | Gravity-limited |
| Deep basin, pressure | 165 ms | 142 ms | CUDA faster with pressure |
| Orton Bradley, 30 s damped explicit | 3.069 s | 3.426 s | 110 steps, one retry |
| Refined river, compressed hour | 39.19 s | 21.76 s | Full fields every 20 s |
| Reduced 16 × 12 continuous six weeks | 6.465 s | 6.936 s | 60,480 steps |

Read each row with its [uniform pressure receipts](https://github.com/pdurney93/Gpu-execution/tree/main/platform/results/surface-gtx1050),
[Orton clock study](../examples/orton_bradley/README.md#dry-start-timestep-sensitivity),
[refined river timings](../benchmarks/leaf_gtx1050.md) and
[weekly control](../benchmarks/weekly_gtx1050.md). Timed trials use
release code, serial GPU access and warm modules. Application setup,
wall times and thermal waits are separate where recorded. The one-hour
row includes the cost of synchronising the requested full output.
The small six-week case checks temporal continuity. It cannot establish
throughput on the 304,552-leaf river over six weeks.

On the uniform 512 × 256 corridor the active pressure list retained
15,872 of 131,072 rows for the polynomial sweeps. In a separate timestamp
run the 590 sweeps fell from 61.54 to 14.82 ms. Matrix assembly including
diagonal refresh went from 4.51 to 4.94 ms. The full residual still
covered every cell. The unprofiled solve fell from 104.34 to 66.47 ms.
The packed and original Vulkan results agreed exactly, the largest
difference in the conserved fields from CUDA was 1.31e-11 and the
Vulkan mass error was 1.46e-11 m³. Whole-process peak memory and
individual CUDA transfer times were unavailable for these measurements.
On the same laptop, four Rust threads took 489 ms for the compact
explicit corridor and 189 ms for projection with 356 PCG iterations.
The largest conserved state difference against Vulkan was 1.8e-9.
Simulated seconds per hydraulic second increased from
121 to 301 on Vulkan, 51 to 182 on CUDA and 41 to 106 on Rust.
These comparisons span development builds. The
[method record](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-gtx1050/README.md#which-schedule-won-on-matched-controls)
identifies the revisions, parameters and command lines.

### Construction and first use matter

The same 20 s corridor [receipt](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-gtx1050/pressure-corridor.json)
gives the following costs in milliseconds. Compilation, validation
and hydraulic entries are components of the public times. Do not add
them to the totals again. The module and pipeline cache states vary
with test order, so these are the observed application runs.

| Cost | Vulkan explicit | CUDA explicit | Vulkan pressure | CUDA pressure |
|---|---:|---:|---:|---:|
| Model construction | 28.27 | 12.25 | 189.81 | 1,046.83 |
| Direct worker setup | 1,076.59 | — | 2,572.35 | — |
| Pipeline creation within setup | 1,000.03 | — | 2,491.10 | — |
| CUDA module and capture within advance | — | 1.26 | — | 150.55 |
| Numerical loop | 165.00 | 394.61 | 66.47 | 110.19 |
| Water check within advance | 0.53 | — | 0.67 | — |
| Public advance | 166.34 | 396.06 | 67.79 | 260.98 |
| Final retrieval | 14.43 | 3.55 | 11.60 | 5.01 |
| Total | 1,285.63 | 411.86 | 2,841.56 | 1,312.82 |
| Progress synchronisations, count | 12 | 1 | 2 | 1 |

Each run had one rejected trial. Accepted explicit steps spanned
0.0803 to 0.1101 s with mean 0.1099 s. Pressure steps spanned
0.1871 to 1.1008 s with mean 1.0526 s. The pressure worker uploaded
20.47 MB in 7.09 ms at setup and downloaded 5.25 MB in 2.29 ms at
output. Keeping a worker open matters much more than the loop speed
on short, isolated requests. For a one-off run the faster pressure
loop did not recover its setup cost.

## Accuracy and selection

* A weak 128 × 5 dam break took 17.1 ms explicit and 52.9 ms with
  local gravity on Vulkan. The smooth 256 × 128 basin took 590 explicit
  steps or 59 projected steps. Against an explicit 25 ms clock, RMS
  final depths differed by 0.00373 mm and 0.0284 mm respectively.
  Deep smooth water can amortise projection. Fronts and small jobs
  often cannot.
* At 128 × 32, the cost survey reached pressure on the smooth wave and
  dense explicit on the pool release. On the refined 60 s river test,
  ordinary auto with the face predictor and measured auto were close.
  The survey is useful for diagnosis. This evidence does not justify
  switching every workload by measured cost. For instance the
  [10 s pool release](../benchmarks/leaf_gtx1050.md#smooth-wave-and-pool-release)
  took 55.5 ms on Vulkan with measured selection, 63.6 ms with explicit
  and 95.7 ms with pressure. CUDA explicit took 35.8 ms. Four-thread
  Rust took 146.8 ms with the survey and 91.9 ms with explicit. Both
  native selectors tried two pressure and two explicit steps first.
* The hour-long paired river runs agreed within 1.53e-13 m in depth
  and 2.4e-7 m³ in mass residual. Reducing the timestep changes the
  answer much more. In the saved recession window, the common
  50 ms explicit reference gave a 64.87 mm maximum difference for
  the pressure case. Cellwise wet-front predictions warrant a smaller
  cap even when inundation extent at 50 mm agrees.
* Orton Bradley started dry with the rain clock at 86,250 s. Neither
  pressure configuration selected projection during the first 30 s.
  Compared with 143 steps and 127 retries for the legacy predictor,
  geometric used 108 and 40, damped 110 and one. All retained the CFL
  checks. The pressure path cannot explain the sensitivity of this
  interval to the clock.

The [four-thread continuation of the Orton resolution study](https://github.com/Lincoln-Environmental/floodwarp/actions/runs/52779792652/job/163365466194)
used FloodWarp `a4a95eb87fb939c7eb9fec11c16e1144c70936a4` and
GPU Execution `2080a19036939d3f6ff5e8d1c5a10a544f1e0ffe` on a hosted
runner. Its 11.25 ms result passed the coast and peak checks against
the physical GTX 1050. Run `python -m examples.orton_bradley.rust_resolution DIRECTORY`
on the prepared data. Use the CPU study for numerical refinement only.

| Cap in ms | Peak mm | Coastal volume m³ | Cells ≥ 1 mm | RMS depth difference to finest, mm |
|---|---:|---:|---:|---:|
| Damped adaptive | 7.2701 | 0.300552 | 14,468 | 0.17754 |
| 22.5 | 1.6494 | 0.193072 | 209 | 0.01144 |
| 11.25 | 1.4599 | 0.190305 | 136 | 0.00377 |
| 5.625 | 1.4314 | 0.189513 | 111 | 0.00103 |
| 2.8125 | 1.4269 | 0.189296 | 113 | 0 |

Peak and discharge changes decrease with refinement. The final two
threshold counts move in the opposite direction. For this initial
interval the 5.625 ms solution is a useful comparison to within
0.005 mm of the finest peak and 0.12% of the finest coastal volume.
Reassess the clock at peak flow. The finest calculation is a numerical
reference, with no claim of agreement with field observations.

### Does the clock sensitivity persist beyond the first 30 seconds?

Yes. At 180 s [the matched GTX 1050 runs](../examples/orton_bradley/README.md)
both took 745 accepted steps and one retry. The Vulkan and CUDA loops
took 24.498 and 23.705 s. Coastal outflows differed by 0.000132 m³.
The [four-thread refinement](../examples/orton_bradley/rust_refinement.json)
reproduced this damped clock using FloodWarp
`30b554868a46473d446b7578018338580d775ee3` and GPU Execution
`14e1de4c825965169e7ca74092391e13ad732989`.
Reproduce with `python -m examples.orton_bradley.rust_refinement DIRECTORY`.
All cases use outputs at 60, 120 and 180 s and 212 coastal faces.

| Cap in ms | Steps | Peak m | Coastal m³ | Peak cells ≥ 100 mm | Final RMS to 5.625 ms, mm |
|---|---:|---:|---:|---:|---:|
| Damped adaptive | 745 | 0.58097 | 32.7711 | 233 | 3.6061 |
| 90 | 2001 | 0.29432 | 26.6819 | 103 | 1.1108 |
| 45 | 4002 | 0.27006 | 23.9052 | 68 | 0.3951 |
| 22.5 | 8001 | 0.25539 | 22.7622 | 54 | 0.1593 |
| 11.25 | 16002 | 0.25081 | 22.4621 | 48 | 0.0791 |
| 5.625 | 32001 | 0.24990 | 22.3779 | 48 | 0.0000 |

Between the last two runs, the peak changed by 0.91 mm and outflow by
0.38%. The 100 mm masks agreed. The largest local difference in peak depth
remained 16.5 mm. The location of the domain peak moved from row 271,
column 794 under damping to row 384, column 425 at all caps of 45 ms
or less. The 10 mm masks still disagreed over
4,950 m². Even a small depth RMS can mask material inundation changes.
The [steep-terrain control](../examples/orton_bradley/README.md#steep-terrain-time-resolution-diagnostic)
removed the large change by flattening the bed. Lowering the dry
threshold alone left a substantial difference. Terrain acceleration,
drag and the integration clock deserve attention before using these
results to calibrate friction or risk thresholds.

## Refined pressure and control costs

Use the [river study](../benchmarks/leaf_gtx1050.md) for the exact
forcing and timing scopes. The diagnostic starts at baseflow, imposes
peak rain at 25 s and returns to base forcing at 40 s. Each interval
reports all fields and runs for the same simulated duration.

| 60 s diagnostic, seconds per advance sequence | Warp CUDA | Vulkan | Rust CPU, four threads |
|---|---:|---:|---:|
| Dense explicit | 2.651 | 2.967 | — |
| Compact explicit | 2.514 | 2.865 | 12.954 |
| Single-rate pressure | 4.086 | 4.291 | — |
| Packed two-rate | 1.431 | 1.661 | — |
| Occupancy switch | 1.346 | 1.628 | 5.663 |

These are development baselines. The [common-clock hour](../benchmarks/leaf_hour_gtx1050.json)
exercises matching revisions across switching and output boundaries.
It took 5,616 outer steps, 1,016 inner steps and 6,785 PCG iterations.
The Vulkan worker used 28.76 s and 744 progress synchronisations.
Downloading 3.07 GB took 1.12 s. The remaining gap includes hydraulic
work, output and host bookkeeping. Reducing transfers alone cannot
close it. For sparse observations use `run_gauges` to avoid returning a
full state after every sample. The [gauge check](../benchmarks/leaf_gauges_gtx1050.json)
reduced 102.33 MB to 17.06 MB and 407 ms to 205 ms for the tested sequence.

For **persistent baseflow** on the same mesh the latest 60 s
[comparison](../benchmarks/leaf_baseflow_gtx1050.json) included a full
conservative output every 20 s. Compact explicit took 88.8 ms CUDA,
197.3 ms Vulkan and 380.1 ms four-thread Rust. Single-rate diagonal
pressure took 316.3, 232.1 and 437.5 ms respectively. Pressure reduced
98 steps to 33 but introduced five retries and 454 PCG iterations.
Vulkan loop times were 114.4 and 120.1 ms. The largest cross-device
state error was under 1.6e-15 and the mass residual under 3e-9 m³.
The higher-resolution 0.1 s control changed the conclusion about
accuracy very little. RMS depth errors were 0.158 and 0.163 mm.

The [compact pressure profile](https://github.com/pdurney93/Gpu-execution/blob/9d3e27663f2399ac030f0ed6c3821f18c5e51ae9/platform/results/surface-gtx1050/leaf-compact-pressure.json)
uses the same pressure mask in both runs. Compact hydraulic dispatch
cut the five-second baseflow loop from 27.3 to 13.9 ms. The pressure
product, face fluxes and predictor are still material. On the first
20 s the product took 8.59 ms of 52.05 ms of GPU kernels. A four-link
cache had little effect relative to the variation in the unchanged
control. Retain the general adjacency graph and test diagonal PCG first.
On the short 26,516-row derivative benchmark, diagonal and multilevel
each needed 24 primal iterations. The diagonal replay took 32.6 ms
against 48.7 ms for multilevel. See the [action timings](../benchmarks/leaf_pressure_actions_gtx1050.json).
These profiles do not isolate every matrix preparation and fence cost.

An [aligned reconstruction comparison](https://github.com/pdurney93/Gpu-execution/blob/dc96d4726d370ea1fdc295089caed7c07e766880/platform/results/surface-gtx1050/leaf-aligned.json)
on the same river used two consecutive 4 s advance calls at each
of crest and recession. All four conserved state hashes were unchanged.
The pressure solver needed 118 and 122 iterations respectively.
The Vulkan interval wall times changed from 276 to 247 ms at crest
and 193 to 197 ms in recession. Warp CUDA took 235 and 207 ms.
The Vulkan worker loop alone rose from 169 to 179 ms at crest and fell
from 125 to 119 ms in recession. These timings do not establish an
overall speedup.

### Separating the pressure treatment from subcycling at crest

A [four-thread 120 s crest control](https://github.com/Lincoln-Environmental/floodwarp/actions/runs/52792900051/job/163410485147)
used `python -m benchmarks.rust_crest_clock` at FloodWarp
`75d773ecfa37eb738c731e676440c78bba27f7d9` and GPU Execution
`6554ec647a9d6c131bd4bf655810684210b3143f`. Errors below use the
2,400-step explicit control on the same mesh. The durations are hosted
Rust CPU advance times. This experiment differs from the short GPU
windows above in both initial condition and duration.

| Scheme | Advance s | Maximum / RMS depth difference, mm | Disagreement at 50 mm, m² |
|---|---:|---:|---:|
| Explicit, 250 ms cap | 23.11 | 9.52 / 0.061 | 0 |
| Single-rate pressure, 250 ms cap | 24.43 | 5.86 / 0.057 | 0 |
| Single-rate pressure, 375 ms cap | 18.49 | 33.95 / 0.172 | 50 |
| Single-rate pressure, adaptive | 22.74 | 71.59 / 0.396 | 50 |
| Explicit subcycling | 6.78 | 10.91 / 0.068 | 0 |
| Subcycling with channel pressure | 7.80 | 71.88 / 0.392 | 50 |
| Subcycling with wider packed pressure | 10.32 | 71.88 / 0.392 | 50 |

The two 250 ms cases took 480 identical steps without retries.
Projection activated on 473 steps and changed the maximum local depth
by 5.29 mm relative to explicit, isolating a formulation difference.
Increasing the step introduced a much larger difference. Both pressure
corridors had 266 inner retries against four in explicit subcycling.
Widening the corridor did not correct the error. Retain explicit
subcycling as a candidate on the rise and compare at a common cap
before inferring that local pressure is necessary.

Use `maximum_substep` with a subcycle mask to test the fast region
independently of the outer clock. The [two driver interfaces](six_week_flood.md)
retain both the fast limit and the forcing clock on restart. On the
refined 1 m channel at about 0.6 m depth the 25 ms cap took ten
substeps and zero pressure solves, while 140 ms took two substeps
and one solve. Both completed 250 ms in one outer step. This is an
expected change of method at the gravity threshold. The installed
tests compare the conservative fields to Warp and close the face
volume ledger at each cell.

### How far beyond the compressed hour?

Two existing four-thread server runs use the same 304,552 leaves with
the original forcing. These establish long-run hydraulic and checkpoint
behaviour. They do not measure laptop throughput.

* The [first 105 hours](../benchmarks/rust_first_storm.json) took
  1,604.90 s in the worker and 1,631.37 s overall on a Xeon 8573C.
  The first 100.5 hours were dry on the floodplain. The minor storm
  needed 8,100 projections. The maximum absolute water residual was
  5.87e-6 m³.
* The [48-hour major event](../benchmarks/rust_major_event.json)
  took 5,023.38 s in the worker and 5,038.83 s overall on a Xeon
  6975P-C. It starts from the supplied hydraulic state at forcing
  hour 431, omitting the earlier storms. Pressure preparation and
  solution cost 552.20 and 952.10 s over 200,352 solves. Recession
  accounted for 3,166.93 s of hydraulic work. At 15-minute sampling
  the peak area above 50 mm reached 55.81 km². The maximum water
  residual was 4.63e-5 m³. Both runs reproduced the last 900 s,
  including signed interval volumes, from an independent restart.

The large change in throughput between the two hydrographs makes
a monthly estimate based on dry channel speed unreliable. Keep
restart boundaries across the rise, peak and recession. For the
original forcing intervals and outputs see [the CPU guide](rust_cpu.md).

## Calibration and trajectory checks

The [derivative guide](../HYDRAULIC_ADJOINT.md) describes controls
and conventions. The tangent solves the converged pressure equation
with right-hand side `db − dA x`. Its reverse uses the symmetric
transpose solve. The hydraulic actions follow the recorded accepted
clock, limiter, wet/dry and donor branches. Step acceptance and policy
decisions are outside the derivative. Rebind and record a new trajectory
when a trial exceeds CFL. Only independent forward trials may opt into
adaptive retry. No finite-difference substitution is used in calibration.

| Synthetic inverse problem | Loss, initial → fitted | Withheld depth error, initial → fitted | Forward / reverse per evaluation |
|---|---:|---:|---:|
| [Orton Bradley](../examples/orton_bradley/spatial_gtx1050.json), 1,348 controls | 4,109 → 31.93 | 0.370 → 0.041 µm | 153 / 608 ms median |
| [Refined explicit](../benchmarks/leaf_river_fit_gtx1050.json), 51 controls | 10,932 → 0.0549 | 0.221 → 0.000093 mm | 79.7 / 206.6 ms mean |
| [Refined projected](../benchmarks/leaf_pressure_fit_gtx1050.json), 51 controls | 2,426 → 0.0160 | 0.138 → 0.000085 mm | 53.8 / 148.6 ms mean |

The [44 ms Orton experiment](../examples/orton_bradley/README.md#temporal-resolution-in-a-short-spatial-fit)
reuses a common wet checkpoint. The two momentum components contributed
2,804.63 of 2,814.83 to the initial weighted loss at matching clocks.
The Manning log-field RMS fell by 88% and the infiltration log-field RMS
by just 8%. The 15 evaluations each transferred 30.54 MB to the device
and returned 15.27 MB. Bulk transfers averaged 21 ms combined compared
with 435 ms for the reverse. Those transfer times are already included
in the measured evaluation. Device allocation reported by the worker
reached 1.98 GB. Generating the observations on eight steps while
leaving the four-step estimator untouched increased the final Manning
log-error from 0.0126 to 0.0380. Held weighted error rose from 2.96 to
19.78. Clock sensitivity is a calibration issue even when depth RMS
appears insensitive.

The river fits use Model Optimizers, 512 training and 256 withheld sites
on 304,552 leaves. Each ran 12 accepted updates in 14 evaluations.
The projected fit took 2.87 s active and 135.94 s wall including preparation
and thermal holds. These experiments reached iteration limits on short
windows of four to eight steps. They support short-window distributed inversion.
They do not establish identifiability, calibrated flood probability or
the cost of a full regional storm fit. Avoid using branch ties to test
smooth derivative agreement. The [regional pressure comparison](../benchmarks/leaf_gtx1050.md#regional-pressure-derivatives-and-fit)
reports both the symmetric start and a perturbation away from ties.

For a [32-step projected record](../benchmarks/leaf_32_fit_gtx1050.json),
a 256 MiB history held every accepted input. Mean forward and reverse
took 267 and 560 ms. A 12-update Model Optimizers fit required 11.63 s
of active optimisation and 318.06 s through return on the laptop.
The 288.09 s of cooling during optimisation is included in that wall
time. Withheld depth RMSE fell from 0.534 to 0.000300 mm. All field
comparisons use the same forcing, clock and observation nodes per run.

Two subsequent release changes on the same GTX 1050 reduce the cost
of the 32-step trial with a smaller 64 MiB tape. A single
[observation table](https://github.com/pdurney93/Gpu-execution/blob/2b4e1862a6b0ae2dbdc8168d7291a2847615051d/platform/results/surface-gtx1050/leaf-observation-table.json)
cut the pressure gauge download from 25.14 to 0.84 ms. Explicit
replay also reduced hydraulic submissions from 32 to 11. Sharing the
[flux-balanced state](https://github.com/pdurney93/Gpu-execution/blob/2116ea7d6ba7bac6099318e8605e25e4fe29096a/platform/results/surface-gtx1050/leaf-action-update.json)
between the primal and derivative saved a second traversal of each
cell's faces in reverse. Mean projected forward plus reverse went
from 914 to 819 ms across both changes. Explicit went from 739
to 690 ms. All 49,152 predictions and 304,552 physical Manning
gradients matched their respective references. These tests use
different control values and seed vectors from the calibration fit.

A [64-step fit](../benchmarks/leaf_gtx1050.md#matching-the-64-step-river-inversion)
using the same native derivatives and SciPy L-BFGS-B took 22.39 s
of active optimisation. Wall time through return reached 684.15 s,
including 634.21 s of thermal holds during the fit. Forward and
reverse averaged 0.511 and 0.956 s. All inputs fit on the 512 MiB
history budget. The 15 calls reduced withheld depth error from
0.730 to 0.000438 mm. The fitted log factors reproduced an independent
four-thread server run within 5.03e-15. Both reached the iteration
limit. The server used more replay and different hardware.

For the [six-week channel adjoint](../benchmarks/weekly_gtx1050.md#multi-day-adjoint-and-memory-qualification),
one week of device history gave 6.60 s forward and 19.11 s reverse with
70.82 MB allocated. Saving all six weeks took 380.47 MB and reduced
reverse to 13.68 s. The full physical gradients were identical. On
the same small channel over four days, forward recording and reverse
took 0.622 and 1.298 s on Vulkan, 5.905 and 3.616 s with Warp CUDA
and 0.219 and 2.334 s on four-thread Rust. Warp's differentiable
recorder uses callbacks and its derivative replays use graphs. The
ordinary forward graph is faster than recording. A symmetric channel
produced a 0.38% relative difference in spatial gradients against CUDA
despite an excellent scalar transpose check. With asymmetric inputs
the full gradients agreed within 1.87e-14. Include spatial perturbations
and multiple step sizes in derivative checks.

## Verification and remaining work

The [native transport workflow](../.github/workflows/native-transport.yml)
checks the two installed wheels outside both checkouts under Linux Mesa
Lavapipe. Its peer is pinned. The [reciprocal workflow](https://github.com/pdurney93/Gpu-execution/blob/main/.github/workflows/ci.yml)
builds the exported Vulkan worker from source and uses its own pinned
FloodWarp wheel. Both print their revision pair. The independent CPU and
CUDA paths remain available. For physical tests, record adapter, driver,
clock, available memory and temperatures, reserve RAM for outputs, and
run one backend at a time. Separate first-use shader compilation from
the timed loop. Retain the output schedule and poll the cumulative
budget after each interval. Compare depths, momentum, peak, wet extent
and signed volumes in addition to the accepted clock.

| Reproducible check | FloodWarp revision | GPU Execution revision |
|---|---|---|
| Public structured gravity and local fronts | 870abe3a028f5384ac58c0bb09ffe847abf457f1 | 0213bd67de706aff68af333bc1fa9b310add0ce3 |
| Native derivative through local bands | a309b0dadafb0ab641ec8eb568fcb4d8fba699be | b5e1e876ef5e9efa1292d7c0f650236476c31f51 |
| Signed single-rate pressure derivatives | ec1296167e9a8542531b7e2d82bf8528ee20e3b4 | 1cd300a72d664929be289746d37e1a85a5c4d2df |
| Installed compact pressure and undo | 6949beef2ebc2c96c015194e660043e7ac862975 | 00c9879167067ba483fad8a608257ebf73177891 |
| Extended channel history | 2896caacce6bbeb31536a7b3ec283ff9b39ed6dc | 4874bf0582010a259a1504b583f7c0c31a251da3 |
| 32-step river calibration | 2896caacce6bbeb31536a7b3ec283ff9b39ed6dc | 11e473294e9dc17ad7e2749b071401afc507ecee |
| Aligned versus split faces | c8a78e1d6d14885237f9710eff603473443707ed | dc96d4726d370ea1fdc295089caed7c07e766880 |
| Device observation table | bd51d8e38a51b1222f0b5dbc5928f8f39329cc52 | 2b4e1862a6b0ae2dbdc8168d7291a2847615051d |
| Fast channel limit, both projection regimes | 596ff8347aea9a748c07d67466c1cc7340fa3e9f | d4b2517cbc68064b7c64b126d205420618839501 |
| River window and continuous restart controls | 9d575035d2cbd01d0917a07a4e2d1a6d73a54b3f | d4b2517cbc68064b7c64b126d205420618839501 |
| 64-step river inversion | 75d773ecfa37eb738c731e676440c78bba27f7d9 | 2116ea7d6ba7bac6099318e8605e25e4fe29096a |
| Shared hydraulic and derivative update | bd51d8e38a51b1222f0b5dbc5928f8f39329cc52 | 2116ea7d6ba7bac6099318e8605e25e4fe29096a |

The [installed test for trial checkpoints](../tests/test_rust_local_actions.py)
uses a three-step tape for ten hydraulic steps. A reverse immediately
after a bound trial needs seven extra forward steps. A second reverse
without a new trial must reconstruct the history, produce the same
Manning gradient and leave the original prediction and clock intact.

Next qualify sustained wet-season performance on a cooled workstation.
The prepared Purau 10 m design event was unavailable here. The small
example cannot stand in for it. The 100 km² refined hydrograph was
compressed to an hour. A full six-week comparison on that mesh remains
open. Complete the multirate adjoint at coarse/fine exchanges and extend
pump controller derivatives only after specifying branch conventions.
Structured derivatives require dense execution. Reachable direct
configurations are checked when the solver prepares. Unsupported methods
must stop with a diagnostic. No generic compiler or CPU route should
be used to fill gaps in a Vulkan run.
