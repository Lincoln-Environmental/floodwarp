# Compact explicit baseflow on the 100 km² floodplain

The [42-day case](../../docs/six_week_flood.md) projects to **24.8 minutes
in automatic mode** and **43.4 minutes with the updated default explicit
solver** on an RTX 4070 Ti SUPER. The measured result is a **23.0% reduction
in Warp CPU solve time** across two continuous hours of baseflow.
No complete six-week run or hardware CUDA timing is available for the
refined solver. The projection has about ten seconds of margin to 25 minutes.

## Paired Warp CPU comparison

Both runs started from the supplied initial conditions and used automatic
mode, which selected compact explicit throughout. All 304,552 cells stayed
in the mesh. Inlet flow was 7.317073 m³/s, with the normal-depth outlet,
Manning friction, 2 mm/h infiltration capacity on the plain and zero rain.
All 11,574 accepted steps used the original timestep controls. The eight
15-minute samples matched byte for byte in depth, both momenta and all
four per-cell water accounts. The largest absolute cumulative water
balance residual was 1.17 × 10⁻⁹ m³.

| Two simulated hours | Earlier dev (d5cea321) | Updated |
|---|---:|---:|
| Wall time | 115.01 s | 88.57 s |
| Process CPU time | 114.85 s | 88.36 s |
| Thread waiting in run queue | 0.156 s | 0.192 s |
| Pinned CPU steal | 11.91 s | 10.03 s |
| Cgroup throttling events | 0 | 0 |
| Mean cells advanced per interval list | 21,913 | 14,168 |
| Mean faces in list | 37,975 | 30,483 |
| Repeated kernels per guarded step | 10 | 7 |

These are serial runs on logical CPU 2 of an AMD EPYC 9V74, Warp 1.17.0,
Python 3.14.10, FP64, one BLAS and OpenMP thread. The cgroup quota was
four CPU equivalents. The elapsed times include list building, the
rollback backup, retries and synchronisation. Mesh construction, warm-up,
external water checks and file writes are outside the solver clock.
Guest time and steal time can overlap. All elapsed times are unadjusted.
See the [timings, contention data and field hashes](leaf_compact.json).

In a separate run of the updated default explicit solver, the same
two hours took **82.49 s** with 82.34 s of process CPU, 0.146 s of
thread wait, 9.22 s of pinned CPU steal and no throttling. All eight
samples matched automatic mode on work lists, step counts, state,
per-cell accounts and budgets. These are individual timings of the
same compact algorithm during baseflow. We use identical baseflow
costs for both modes in the GPU model.

### What changed

* The original two neighbour rings still determine whether to switch
  schedules. Every nonzero depth or momentum, rain cell, prescribed
  stage and inflow stays active. A dry neighbour is included if its bed
  is within 1.1 local depths above the active cell's bed. The solver
  evaluates every incident face. Any mass flux into or out of an
  omitted cell cancels the trial before transfer and retries with both
  rings. After 128 steps with no further expansion it can shrink again.
* For an entirely aligned list, the source pass computes velocities
  once for use by the centre and its neighbours. A necessary condition
  for the original compression test skips unnecessary evaluations.
  Graded and split stencils retain general reconstruction. The velocity
  cache adds 32 bytes per leaf, about 9.3 MiB for this case.
* With no rain or infiltration the two Manning updates reuse the same
  depth power. Both momentum updates keep their original order.
* The first CFL proposal runs when building the list. The update gathers
  fluxes with the frozen donor factors and reduces the next proposal.
  A single clock kernel commits the step and opens the next trial.
  Every trial still checks the reconstructed face speeds. The separate
  transport receipt and two-rate pressure paths keep their face passes.

## Switching and drainage

The full-mesh [one-hour switching trial](LEAF_SWITCHING.md) took
**146.26 s** in automatic mode, down from 153.04 s at `d5cea321`.
At all eight samples, field hashes, water budgets, accepted steps,
substeps, pressure solves, iterations and mode transitions matched the
previous automatic run. The new run logged 0.188 s of thread wait,
14.69 s of pinned CPU steal and zero cgroup throttles.

The stress test compresses the river event and a minor shower into one
hour and switches back to compact explicit twice. The existing hydraulic
difference between automatic and explicit remains. Against the archived
explicit solution, the largest sampled depth discrepancy was 65.21 mm
after the abrupt jump to 120 m³/s, falling to 1.35 mm at the end.
The largest relative L1 discrepancy in transverse momentum was 10.10%.
The real six-week inputs use a 12-hour rise.

For a longer drainage test we took the explicit solution at the end of
that hour, 15 minutes after the shower ended, and ran seven more hours
with base inflow and no rain. All 28 intervals selected compact explicit.
The work list stabilised at 17,031 cells even after step counts returned
to normal. Thin films on the banks still participate in fluxes.

| Compact sample | Mean cells | Mean faces | Mean steps per 900 s | Projected GPU ms per 900 s |
|---|---:|---:|---:|---:|
| First two dry hours | 14,168 | 30,483 | 1,446.75 | 249 |
| First 75 minutes of additional drainage | 18,177 | 38,523 | 1,722.6 | 330 |
| Seventh hour of additional drainage | 17,031 | 36,210 | 1,445.5 | 269 |

In the JSON, `post_shower` holds the first five samples and `extension`
holds the next 23. The continuation restarted its clock and accounts
at zero from the conserved fields of the fifth sample. The matching
hashes are included. Only work counts from this continuation enter the
projection. Other checks ran concurrently on separate cores. The
largest absolute water residual in either part was 5.24 × 10⁻¹⁰ m³.

## Six-week GPU projection

The [calculator](../../benchmarks/floodplain_gpu_estimate.py) uses the
[archived FP64 raster calibration](LEAF_GPU.md). It preserves the
104.9 µs step floor, 1.25× variable layout factor and 5 µs per added
kernel. It gives no additional time credit for the three fused launches,
the velocity cache or the shared depth power. There is no independent
measurement of list construction, graph recapture or the packed V-cycle
on the target GPU.

| Contribution in minutes | Earlier automatic | Updated automatic | Updated explicit |
|---|---:|---:|---:|
| Baseflow, 904 h | 18.16 | 16.08 | 16.08 |
| Minor storms and drainage, 38 h | 1.83 | 1.83 | 5.56 |
| River event and drainage, 66 h | 6.66 | 6.66 | 21.52 |
| Hourly checkpoints and CSV | 4.39 | 0.09 | 0.09 |
| Water accounting and depth summaries | 0.49 | 0.18 | 0.18 |
| **Total** | **31.52** | **24.83** | **43.43** |

Totals use unrounded costs. The earlier column reproduces the original
single-sample projection. The old explicit total was 50.12 minutes.
Both current methods share the same compact path and checkpoint writer.
The earlier dry workload priced at 301 ms per interval. The first two
hours now price at 249 ms. To allow for retained films, the updated
columns use that cost for the 402 intervals before the first rain and
the seventh-hour drainage cost for the other 3,214 baseflow intervals.
This gives a weighted mean of 267 ms.

The schedule allows six hours for drainage after each minor storm and
24 hours after the river returns to baseflow. It charges the whole
river event at crest cost. The model assumes packed pressure during
widespread flooding and compact explicit between storms. The actual
controller uses water and source fields, so it may switch at other times.
Every estimate includes all 4,032 forcing intervals and 1,008 hourly saves.

| Sensitivity scenario | Automatic min | Explicit min |
|---|---:|---:|
| No extra drainage | 22.1 | 33.0 |
| Initial dry cost for all baseflow | 23.8 | 42.4 |
| Central assumptions | 24.8 | 43.4 |
| Standalone checkpoint and CSV writes | 25.4 | 44.0 |
| First 75 minutes after shower replay for all baseflow | 28.7 | 47.3 |
| Drainage of 24 h after minor rain and 72 h after the river event | 31.0 | 67.5 |
| Central drainage and 12 µs per added kernel | 31.1 | 43.4 |

The apparent margin to 25 minutes is smaller than the model uncertainty.
For example, using half the number of active faces as the work size
instead of the active cell count gives 25.3 minutes. The assumed
overlap between the writer and the next solve depends on host and
storage performance. Cold compilation, mesh and graph setup, device
transfers and additional outputs are excluded. The scenarios vary one
factor at a time. Actual runtimes can fall outside this range.

## Checkpoints and accounting

The writer uses standard NPZ members with level-1 Zstandard and retains
flush, fsync, file replacement and the full history CSV. The accounting
call can return the depth snapshot used to compute storage, avoiding a
second readback. The 100 accounting and depth samples took 0.265 s
on this host. Python builds without the optional Zstandard module
write DEFLATE files. A Zstandard-enabled build is needed to read
Zstandard checkpoints.

| Checkpoint state | Earlier ms | Standalone ms | Writer ms | Foreground cost ms | File size MB |
|---|---:|---:|---:|---:|---:|
| Dry | 93.7 | 39.6 | 21.0 | 4.1 | 0.54 |
| Dry with retained maxima and accounting | 248.0 | 37.9 | 32.4 | 5.3 | 2.69 |
| Wet | 524.7 | 52.5 | 55.2 | 4.3 | 9.30 |

The standalone medians use five writes per state with 2,016 rows of
synthetic history. The dry fields follow 900 s at baseflow. The wet
fields follow the explicit crest trial. The retained-history proxy
combines dry flow with wet maxima and accumulated accounts. The estimate
charges 100, 804 and 104 checkpoints respectively. The accounting
sample uses the wet snapshot. The old calibration used a minor-rain
snapshot.

The runner formats each CSV row once. At each hour it takes independent
host copies and hands them to one writer. The next solve can proceed
during compression and I/O. The runner checks the pending write before
processing that solve's result and waits for the final save. An
interruption during a pending write can lose up to 75 simulated minutes.

For the overlap test, the main thread ran on CPU 2 and the writer on
CPU 3. Seven trials per state alternated order with a no-write control,
advancing 15 simulated seconds from identical fields. The writer
finished during the solve in all 21 trials. Both runs agreed on steps,
fields and accounts each time. All 21 saves and the 15 standalone
saves reloaded byte for byte.

The foreground cost is the median measured total time less time inside
the concurrent solve, including the snapshot, dispatch and wait. The
projection adds a final unhidden write at the largest worker median.
Overlap can slow the solve itself. The dry, retained and wet median
solve times were 215, 220 and 3,099 ms with the writer, compared with
196, 211 and 3,108 ms alone. The projection assumes this interaction
is negligible on a separate GPU. Use `--serial-writes` to charge the
full standalone medians instead. The JSON includes thread and process
clocks, scheduler contention and steal for each pair. Process CPU
includes both threads.

A separate end-to-end run of the automatic driver on CPUs 2–3 reached
two simulated hours in 84.37 s including both writes, after mesh and
solver construction. The final state and accounting arrays matched
the reference byte for byte. The eight CSV rows matched the checkpoint
history. This run recorded 0.155 s of solver thread wait and no cgroup
throttling. Core steal is only available for single-CPU affinity.

## Verification and reproduction

The CPU suite passed 437 tests with 12 CUDA and two precision skips.
A targeted mixed-precision run passed 39 tests. A separate randomised
check matched the dense state, accounts and steps over 144 intervals,
including 74 with list rebuilds. NVRTC and ptxas compiled 73 forward
kernels each for SM80 and SM89 without reported spills. CUDA execution
and graph replay on hardware remain unverified.

From the source checkout with the grid extra installed, time the full
initial baseflow and the drainage sensitivity on Warp CPU. Use an
available logical CPU for the pinned trials.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m benchmarks.floodplain_baseflow --integration auto --output outputs/baseflow.json
taskset -c 2 python -m benchmarks.floodplain_baseflow --integration explicit --output outputs/explicit_baseflow.json
taskset -c 2 python -m benchmarks.floodplain_switching --device cpu
taskset -c 2 python -m benchmarks.floodplain_baseflow --intervals 28 --after-shower outputs/floodplain_switching --output outputs/recession.json
python -m pytest -q --full-refinement
```

The [baseflow harness](../../benchmarks/floodplain_baseflow.py) restores
the initial state after 8 s and 120 s warm-ups. The paired runs used
the same prepared mesh and additionally timed individual kernels during
the 120 s warm-up. The `profiles` section records those timings separately.
To compare with `d5cea321`, copy just the baseflow harness to its
`benchmarks` folder. The 28-interval command keeps continuous accounts
across the whole recession. Compare flow fields at seven hours with
the archived extension and account for the different ledger origin.

The projection commands use only the Python standard library.

```sh
python -m benchmarks.floodplain_gpu_estimate
python -m benchmarks.floodplain_gpu_estimate --legacy
python -m benchmarks.floodplain_gpu_estimate --initial-only
python -m benchmarks.floodplain_gpu_estimate --post-shower
python -m benchmarks.floodplain_gpu_estimate --serial-writes
python -m benchmarks.floodplain_gpu_estimate --tails 24 72
```

For an NVIDIA device with conditional graph support, substitute local
measurements for the three solver samples. This still extrapolates
the initial dry sample and uses the archived host costs. A complete
trajectory also measures how long each schedule stays active.

```sh
python -m benchmarks.floodplain_crest --device cuda:0 --all-phases --methods explicit auto --output outputs/gpu_samples
python -m benchmarks.floodplain_gpu_estimate --measured outputs/gpu_samples
python -m benchmarks.floodplain_six_weeks run --device cuda:0 --integration auto --output outputs/gpu_auto
```
