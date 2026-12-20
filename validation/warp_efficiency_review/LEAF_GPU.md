# GPU runtime estimate for the 100 km² floodplain

The [current compact solver and checkpoint writer](LEAF_COMPACT.md)
have a central projection of **24.8 minutes in automatic mode** and
**43.4 minutes with default explicit**. Run the calculator with no
options for the current model. This page preserves the original
calibration, two-ring workloads and DEFLATE checkpoint costs.

These are **projections for an RTX 4070 Ti SUPER, FP64, Warp 1.17**.
Only the earlier raster cases ran on the GPU. The quadtree timings and
work counts come from Warp CPU. No complete 42-day trajectory or CUDA
runtime measurement of the new solver is available here.

## Original fixed-schedule estimates

Among the original four fixed schedules, two-rate explicit has the
shortest projected total under the central assumptions. Packed
is competitive at the crest, where its central estimate is 3.2× faster
than default explicit. The exact order depends on GPU kernel costs and
how long water remains on the plain.

| Integration | Baseflow s | Minor rain s | Crest s | 42 days solving, min | With host work, min |
|---|---:|---:|---:|---:|---:|
| Default explicit | 0.30 | 2.20 | 4.89 | 45.2 | 50.1 |
| Two-rate explicit | 0.46 | 0.76 | 1.62 | 37.0 | 41.8 |
| Two-rate packed | 0.56 | 0.72 | 1.51 | 42.3 | 47.2 |
| Two-rate diagonal | 0.55 | 0.71 | 1.37 | 40.8 | 45.7 |

The first three columns each cover 15 simulated minutes. The last adds
4.4 minutes for 1,008 checkpoint writes and 0.5 minutes for accounting.
The decimals help reproduce the calculation. Actual times may vary substantially.

### Sensitivity to drainage and kernel costs

The [forcing file](../../examples/six_week_flood/forcing.csv) has 42
hours of elevated flow including the major storm, plus four smaller
rain events totalling 14 hours. For a planning scenario add 6 hours of
wet conditions after each minor storm and 24 hours after the river
returns to baseflow. This prices 3,616 intervals as baseflow, 152 as
minor rain and 264 at crest cost. It deliberately prices the whole river
event at the peak rate. These are assumed durations. Infiltration,
flood routing and the evolving wet footprint determine actual runtimes.

| Scenario, including host work | Default explicit min | Two-rate explicit min | Packed min | Diagonal min |
|---|---:|---:|---:|---:|
| No tails, 1× variable work, 2 µs extra kernels | 35 | 34 | 28 | 27 |
| No tails, central GPU costs | 40 | 39 | 45 | 44 |
| 6 h / 24 h tails, central GPU costs | 50 | 42 | 47 | 46 |
| 24 h / 72 h tails, central GPU costs | 75 | 48 | 52 | 50 |
| 24 h / 72 h tails, 2× variable work, 12 µs extra kernels | 109 | 67 | 98 | 94 |

These scenarios illustrate sensitivity. They are neither statistical
confidence intervals nor hard bounds. For example, changed wetting
patterns can affect both step counts and the pressure iteration count.

The strongest opportunity is to preserve compaction during baseflow.
Substituting compact explicit cost only for the 3,616 baseflow intervals
in the packed row gives **31.5 minutes**. This calculation assumes free
switching and unchanged hydraulics. The subsequent [automatic scheduler](LEAF_SWITCHING.md)
chooses from the actual footprint, which can differ from this weather
partition. Its GPU runtime still needs a hardware measurement.

### Measured Warp CPU samples

These are additional full-mesh CPU trials. Each row represents one
serial run pinned to logical CPU 2 on an AMD EPYC 9V74. The [input logs](leaf_gpu_inputs.json)
include thread and process clocks, scheduler wait, pinned-core steal,
cgroup activity, accepted steps, pressure iterations and water budgets.
No run in this table incurred cgroup throttling. Wall time is unadjusted.
See [crest CPU timings and errors](LEAF_PRESSURE.md) and [crest logs](leaf_crest.json).

| Forcing | Method | Wall s | Thread wait s | Core steal s |
|---|---|---:|---:|---:|
| Baseflow | Explicit | 13.69 | 0.033 | 1.22 |
| Baseflow | Two-rate explicit | 34.98 | 0.097 | 3.22 |
| Baseflow | Packed | 28.18 | 0.043 | 2.12 |
| Baseflow | Diagonal | 24.22 | 0.022 | 1.56 |
| Minor | Explicit | 230.76 | 0.412 | 20.32 |
| Minor | Two-rate explicit | 67.19 | 0.090 | 4.99 |
| Minor | Packed | 47.63 | 0.045 | 3.47 |
| Minor | Diagonal | 44.10 | 0.045 | 3.40 |

## What drives the estimate

The [six-week example](../../docs/six_week_flood.md) has 304,552 cells.
Forcing changes every 900 s. The [full-solver crest trial](LEAF_PRESSURE.md)
uses a shared state after one hour of baseflow and 15 minutes at peak
forcing. It skips the rising limb. The dry and minor samples both start
from the supplied depth and momenta. All three retain the boundary
conditions, friction, infiltration, depth, momenta and water accounting.

* **Baseflow** uses 7.317 m³/s without rain. Default explicit compaction
  selects 21,860 cells. The two-rate solvers still visit the whole grid.
* **Minor rain** uses the same river flow and the 3.667 mm/h mean for
  the quarter hour ending at hour 102. This drives a dense solve even
  though the river remains at baseflow.
* **Crest** uses 120 m³/s with 9.896 mm/h on the wetted mesh. The timing
  covers 120, 180 and 600 simulated seconds consecutively. Default
  explicit takes 3,203 steps. Two-rate explicit takes 191 coarse steps
  and 3,293 short steps. Packed takes 191 and 1,164, plus 8,282 PCG
  iterations on a 26,516-row pressure graph.

### Archived GPU measurements

The [original hardware record](../hancock_long_storm_review/REPORT.md)
identifies a 16 GiB 4070 Ti SUPER. The [calculator](../../benchmarks/floodplain_gpu_estimate.py)
reads [event_summary.csv](../hancock_long_storm_review/event_summary.csv).
It divides hydraulic loop time by accepted steps and takes medians for
repeated grid sizes in the selected groups.

| Raster cells | Selected Hancock group | µs per accepted step |
|---:|---|---:|
| 384 | Primary dense, 48 events | 104.9 |
| 38,400 | Refinement tiled, 6 events | 253.3 |
| 250,000 | Large dense, moderate rain | 1,020.1 |
| 500,000 | Large dense, moderate rain | 2,040.5 |
| 250,000 | Moving storm, dense, 0.8% wet | 452.4 |
| 250,000 | Spatial storm, dense, 16.2% wet | 563.7 |

The two large wet controls cost about 4.08 ns per cell-step. The million
and two-million-cell controls give 4.16 and 4.13 ns independently.
Directly applying the first rate to the explicit crest gives **3.98 s**.
For smaller work lists, scaling by cells alone misses the per-step cost.
Interpolate linearly through the first four rows. Preserve the 104.9 µs
floor, multiplying the remaining cost by an assumed layout factor of
1.25 for indirect access on the quadtree. The small-grid records include
different scheduling and wetness, so the floor and factor are proxies.

For two-rate runs, charge the 241,932 coarse and 62,620 fast cells at
their respective step counts. At baseflow, use the last two rows to
scale the variable cost of each region relative to the large wet case.
This gives factors of 0.38 for the dry plain and 0.50 for the channel
region. For the compact explicit sample, price just the selected cells
as wet. Apply the wet rates to both rain samples.

### Pressure and synchronisation

Each common step in the [two-rate scheduler](../../src/floodwarp/local_subcycling.py)
adds about eight kernels and each short step adds four. For pressure
add ten kernels per attempted projection for assembly, true residual,
checks and flux correction. The estimator uses accepted step counts,
so additional rejected trials are a source of uncertainty.
Each active packed solve refreshes four coarse arrays. Each
[PCG iteration](../../src/floodwarp/_surface_pressure.py) uses three
two-kernel reductions, direction and convergence updates, plus either
one diagonal kernel or nine [V-cycle kernels](../../src/floodwarp/_leaf_pressure.py).
The resulting added launch counts at the crest are 14,700 for two-rate
explicit, 163,202 for packed and 134,509 for diagonal.

For scale, the 48 [instrumented dense graphs](../hancock_long_storm_review/graph_profiles)
give median kernel durations of 1.68 µs for trial validation, 3.33 µs
for step completion, 4.12 µs for donor budget and 4.72 µs for Euler.
The [larger profiles](../hancock_long_storm_review/large_phase_kernels.json)
show 13.7–18.6 µs for several array operations on 58,368 scheduled cells.
Use **5 µs per added kernel** as a working assumption, varying this to
2 and 12 µs. No archived kernel measures the new leaf PCG directly.
Conditional graph overhead, reduction latency, irregular memory access
and short final GPU batches could change the result.

At the central layout cost, packed saves about 0.85 s of hydraulic
work over two-rate explicit, at the cost of 148,502 extra launches.
The break-even average is about **5.7 µs**. A GPU measurement is needed
to distinguish these methods. Fewer PCG iterations alone do not settle it.

### Cross-checks and host costs

Replaying the [fixed-step controls](../hancock_long_storm_review/integrated_profile.json)
on this CPU gave the following elapsed times for 64 steps on 655,360
cells. The raster cases use the [FP64 reference setup](../hancock_device_cost.py),
with dense scheduling. Local controls use the same 1 m mesh, initial
depth, zero momentum, roughness, gravity and 1/32 s cap on uniform leaves.

| Control | Archived GPU raster, s | CPU raster, s | CPU leaves, s | Raster CPU / GPU |
|---|---:|---:|---:|---:|
| Wet Stoker | 0.1473 | 15.66 | 14.51 | 106× |
| Dry strip | 0.0907 | 14.39 | 9.17 | 159× |

Dividing the measured 517.61 s explicit crest by the wet ratio gives
4.87 s. The different dry ratio and the absence of pressure in either
control rule out a single CPU-to-GPU multiplier. The uniform CPU layout
comparison cannot identify the irregular GPU memory penalty.

The host estimate uses the actual [checkpoint writer](../../benchmarks/floodplain_six_weeks.py),
including compression, flush, fsync and CSV replacement. Each state was
written three times on this host with 2,016 rows of synthetic history
to represent a mid-run file. The median was 0.094 s on dry fields,
0.525 s on crest fields and 0.248 s with dry flow but retained flood
maxima and accounting. The third state combines snapshots to model file
compressibility. It is not a simulated recession. Charge wet saves at
the crest rate, then use the retained-history rate between storms.
Reading accounting and updating depth summaries took 0.725 s for
100 CPU repetitions. Allow for machine-specific storage, host throughput
and PCIe transfers. The estimate excludes cold compilation, initial mesh
and graph setup, additional output, and GPU-to-host transfer time.

## Reproduction

With a checkout, the historical model needs only the Python standard
library. `--tails` gives extra hours after a minor event and after the
river returns to baseflow, respectively.

```sh
python -m benchmarks.floodplain_gpu_estimate --legacy
python -m benchmarks.floodplain_gpu_estimate --legacy --layout 1 --kernel-us 2 --tails 0 0
python -m benchmarks.floodplain_gpu_estimate --legacy --layout 2 --kernel-us 12 --tails 24 72
```

With Warp, grid dependencies and an NVIDIA driver supporting conditional
graphs, use a fresh folder to substitute measured solver times. The
reader accepts any subset that includes explicit and has all three
samples per method. Measured mode uses the current host costs.

```sh
python -m benchmarks.floodplain_crest --all-phases --device cuda:0 --output outputs/gpu_samples
python -m benchmarks.floodplain_gpu_estimate --measured outputs/gpu_samples
```

Each device trial warms and restores the solver before timing. The
reader checks inputs, method, reported device, phase duration, forcing
and agreement of the starting-state hashes. The weather partition and
host costs remain estimates when supplying measured solver times.
