# Six weeks on a 100 km² floodplain

This synthetic benchmark covers a 10 km × 10 km valley with one large
river flood and five rain events. The **120 m³/s** river crest coincides
with the most intense part of a **120 mm, 24-hour storm**. River inflow
averages **10 m³/s** across all 42 days, including the flood.

![Synthetic elevation, actual quadtree faces near the channel, discharge and rainfall](../examples/six_week_flood/overview.png)

## Run the case

Use a Python 3.14 checkout of `dev`. The [runner](../benchmarks/floodplain_six_weeks.py)
uses the [prepared inputs](../examples/six_week_flood) and writes into
`outputs/six_week_flood` by default. Start with a 15-minute pilot.

```sh
python -m pip install -e ".[grid]"
python -m benchmarks.floodplain_six_weeks run --device cpu --until-s 900
```

Continue from that checkpoint through day 42 with

```sh
python -m benchmarks.floodplain_six_weeks resume --device cpu
```

To start a full six-week run in a fresh directory, omit `--until-s`.
Specify an NVIDIA device with `--device cuda:0` on a CUDA host.

```sh
python -m benchmarks.floodplain_six_weeks run --device cpu --output outputs/six_week_full
```

The default is **full explicit MUSCL–Hancock on a fixed quadtree**.
Local Hancock compacts the dry regions
on the device between storms. Rain over the entire domain selects dense
work. The solver checks the wet footprint again after the rain ends.
See [local stepping](grid_refinement.md#water-only-stepping).

### Experimental refined-grid solvers

Use `--integration auto` for compact explicit stepping between storms and
two-rate packed implicit gravity during widespread flooding. It can switch
back within an interval as the plain drains. The solver preserves depth,
both momenta and cumulative water accounts across changes. Checkpoints
record the integration option. Resume with the same option.

```sh
python -m benchmarks.floodplain_six_weeks run --integration auto --device cpu --output outputs/auto --until-s 900
python -m benchmarks.floodplain_six_weeks resume --integration auto --device cpu --output outputs/auto
```

See the [switching rule](grid_refinement.md#automatic-switching-on-local-meshes).
Run `python -m benchmarks.floodplain_switching --device cpu` for the
[continuous one-hour comparison](../validation/warp_efficiency_review/LEAF_SWITCHING.md)
against default explicit. It uses a shortened river pulse and two rain
bursts on the full mesh. The six-week forcing file is unchanged.

To run the same case with a packed pressure V-cycle, use a new directory
and keep the same integration option when resuming.

```sh
python -m benchmarks.floodplain_six_weeks run --integration packed --output outputs/packed --until-s 900
python -m benchmarks.floodplain_six_weeks resume --integration packed --output outputs/packed
```

In `packed` and `diagonal`, the 5 m and 10 m cells take shorter steps.
The 20 m plain advances at its own stability limit up to 8 s. Within
33 m of the centreline, the solver can integrate gravity implicitly.
The two options use identical hydraulic equations and differ only in
the PCG preconditioner. Use `subcycled` for the same time partition with
explicit gravity. Use `single-packed` to disable the time partition or
`wide-packed` to include all 5 m and 10 m cells in the pressure graph.
The `explicit` and `auto` options both use dry-region compaction.

To test channel timing independently, add `--maximum-substep 0.25` to
a subcycled run and its resume command. Use the same option for the
shorter `benchmarks.floodplain_switching` windows. The value limits
the 5 m and 10 m steps in seconds. It leaves the 8 s outer limit
and the start and end of each forcing period unchanged. A changed
cap requires a new run. A smaller cap can keep more pressure faces
explicit, so record the number of projections as well as the depth
and volume differences. In automatic mode the limit applies only
while subcycling.

For the shorter [crest comparison](../validation/warp_efficiency_review/LEAF_PRESSURE.md),
run `python -m benchmarks.floodplain_crest`. This uses a shared flooded
restart after one hour of baseflow and 15 minutes of peak forcing. It
skips the preceding days of weather. Timings in both drivers include
per-interval CPU and scheduling counters where the OS exposes them.

### Estimate GPU time

Run `python -m benchmarks.floodplain_gpu_estimate` to project the six
weeks using [earlier RTX 4070 Ti SUPER timings](../validation/warp_efficiency_review/LEAF_GPU.md).
The [updated model](../validation/warp_efficiency_review/LEAF_COMPACT.md)
estimates **24.8 minutes for auto** and **43.4 minutes for explicit**
including hourly checkpoints. It uses two hours of initial baseflow,
the seventh hour of a separate drainage run after rain and the earlier
minor rain and crest trials. The refined solver has yet to be timed
on that GPU. There is little margin to 25 minutes. Charging full
standalone writes gives 25.4 minutes, and longer wet periods can cost more.

Use `--legacy` to reproduce the previous estimate, `--initial-only` for
dry initial conditions throughout baseflow, `--post-shower` for early
drainage throughout baseflow or `--serial-writes` for standalone I/O.

On a CUDA host with conditional graph support, replace the historical
estimates with three short full-grid trials per method. Use a fresh
directory for each device.

```sh
python -m benchmarks.floodplain_crest --device cuda:0 --all-phases --methods explicit auto --output outputs/gpu_samples
python -m benchmarks.floodplain_gpu_estimate --measured outputs/gpu_samples
```

This measures solver time on the selected device. The six-week totals
then use the measured initial baseflow for every dry interval. They still
assume drainage durations and use the archived host costs for checkpoints
and accounting.

## River and rainfall

Times below are elapsed since the start of the model. Discharge rises
linearly over 12 hours starting at hour 432, holds at 120 m³/s from hour
444 through hour 450 and returns to baseflow over the next 24 hours.
The area under the normalised flood pulse is 24 hours. Baseflow is
`(10 × 1,008 − 120 × 24) / (1,008 − 24) = 7.31707317… m³/s`.

| Storm centre | Duration | Total rain | Gross volume |
|---|---:|---:|---:|
| 4 days 6 h | 3 h | 6 mm | 600,000 m³ |
| 11 days 12 h | 4 h | 9 mm | 900,000 m³ |
| **18 days 15 h** | **24 h** | **120 mm** | **12,000,000 m³** |
| 26 days 6 h | 4 h | 12 mm | 1,200,000 m³ |
| 35 days 12 h | 3 h | 8 mm | 800,000 m³ |

The storms are spatially uniform and triangular in time. The major storm
peaks at 10 mm/h. Its highest 15-minute mean is 9.896 mm/h.
[forcing.csv](../examples/six_week_flood/forcing.csv) holds 4,032 exact
interval averages. Each row gives start and end seconds, total river
discharge in m³/s and rainfall in mm/h. The solver substeps to each
interval boundary. The 900 s forcing interval is independent of the
hydraulic time step.

| Six-week input | Volume |
|---|---:|
| River at the west boundary | 36,288,000 m³ |
| Direct rain over all cells, 155 mm | 15,500,000 m³ |
| **Combined before infiltration and outflow** | **51,788,000 m³** |

The initial water volume of about 193,269 m³ is separate. The external
river catchment contributes prescribed flow. Rain on the modelled
floodplain enters the rainfall account only.

## Terrain and initial conditions

The terrain, roughness, infiltration capacity and event timing are
synthetic assumptions for testing. The case has no field calibration or
assigned return period.

| Width | Leaf cells | Location |
|---|---:|---|
| 5 m | 40,464 | Main channel and banks, 45 m centreline buffer |
| 10 m | 22,156 | Transition out to a 150 m buffer |
| 20 m | 241,932 | Wider floodplain |
| **Total** | **304,552** | **100,000,000 m²** |

The channel falls 4 m west to east and bends about the valley centre.
It has a 30 m flat bed, 1.6 m high banks with four horizontal metres per
vertical metre, and Manning n of 0.035. The floodplain rises transversely
at 0.0009 with up to 0.04 m of relief. Its Manning n is 0.065. Infiltration
is limited by water supply with a constant capacity of 2 mm/h on the
floodplain and zero in the channel. There is no soil reservoir or
evaporation.

The west inlet spans six 5 m faces. The remaining west boundary and the
north and south sides are walls. The east side uses a one-way
[normal-depth outlet](grid_refinement.md#normal-depth-outlet) with
friction slope 0.0004. A zero-gradient outlet produced artificial
backwater during a constant-flow check. On a straight 2 km reach the
outlet depth rose from 0.600 m to 1.594 m in six hours with that boundary.
The Manning outlet held it near 0.601 m over the same period.
The initial depth and velocity follow a Manning estimate fitted to the
discrete inlet at baseflow, with about 0.60 m depth over the bed. Allow
the channel to adjust during the first four days of dry weather.

## Inputs, outputs and restart

- [case.json](../examples/six_week_flood/case.json) summarises the supplied
  inputs. [grid.npz](../examples/six_week_flood/grid.npz) contains cell
  centres, widths, elevations, roughness, initial depth and both momenta,
  infiltration rates, inlet IDs and flow fractions. The runner rebuilds
  connectivity and checks the geometry and inlet ordering before use.
- `run` copies the supplied inputs into an empty output directory.
  To rebuild them from the generator use
  `python -m benchmarks.floodplain_six_weeks prepare --output outputs/variant`.
  You can edit the copied CSV before a new run. Pass the same `--output`
  for that run and any restarts. The JSON summary describes the original
  prepared values and is informational.
- `history.csv` contains 15-minute samples of storage, cumulative rain,
  infiltration, boundary inflow and outflow, the water-balance residual,
  instantaneous maximum depth and total area with depth at least 5 cm.
  That area includes the channel. Each interval checks the integrated
  river and rain inputs and the water balance.
- `checkpoint.npz` holds depth and momentum in `q`, per-cell accounting
  totals, history and `sampled_max_depth_m`. The maximum includes the
  initial state, each sample and any requested stop. Peaks between
  samples may be higher. Use `numpy.load(..., allow_pickle=False)`.
  The writer uses lossless ZIP Zstandard at level 1 on Python 3.14 with
  `compression.zstd`, falling back to DEFLATE when unavailable. Reading
  Zstandard checkpoints requires that module. Existing DEFLATE files
  remain readable.
- The runner takes a snapshot hourly and at `--until-s`, an absolute
  elapsed time in seconds. A single writer compresses the host snapshot
  and replaces both files while the next solve runs. Each progress line
  confirms a completed write. Write errors stop the run by the end of
  the next forcing interval. The final write completes before return.
  An interruption while a save is pending can lose up to 75 simulated
  minutes. A restart requires the same grid and forcing. Use a multiple
  of 900 s to preserve the same stepping boundaries as a continuous run.

## Warp CPU comparison

The [latest paired test](../validation/warp_efficiency_review/LEAF_COMPACT.md)
advanced two hours of baseflow in 88.57 s, down from 115.01 s.
The initial work list now updates 14,180 cells and 30,508 faces.
The following measurements describe the earlier two-ring implementation.

For a repeatable dense control on the same mesh, inputs and outlet run

```sh
python -m benchmarks.floodplain_six_weeks run --device cpu --until-s 900 --dense --output outputs/six_week_dense
```

For the first 900 simulated seconds the full solver took **125.98 s**
with default dense local Hancock and **16.37 s and 17.42 s** with
compaction. Both compact runs matched all three conservative fields
and all four cumulative accounting fields exactly. The 1,437 accepted
steps used 21,860 cells and 37,868 faces after compaction. All 304,552
cells remain in storage and can become wet.

These wall times measure `run_device_loop` on fresh states after warming
both paths, in compact, dense, compact order. They exclude mesh generation,
compilation and checkpoint I/O. The host was an AMD EPYC 9V74 with Warp
1.17 and Python 3.14. One logical CPU ran each solve. Other checks used
separate cores on the same host. The command above includes accounting
and checkpoint I/O in its reported `wall_s` and may also compile kernels.

In a separate stress test the dense solver took 16.70 s for 25 simulated
seconds and 92 steps. This applied 120 m³/s and 9.896 mm/h directly to
the initial state. Enabling compaction selected all 304,552 cells and
gave the same fields. The case runner bypasses this extra selection
work when the whole floodplain is receiving rain. The stress test
does not represent the water levels reached on the actual flood day.

A full-grid CPU run through one simulated hour, including a restart at
900 s, took 5,768 hydraulic steps and matched a continuous run exactly.
The maximum depth was 0.629 m and
the water balance closed within 2 × 10⁻⁹ m³. The entire forcing series
was also exercised on a 16-cell test grid with a restart at the crest.
Only the pilot used the full-resolution hydraulics. At the updated
two-hour baseflow rate, 42 dry days alone would take about 12.4 CPU
hours. Rain activates the floodplain and the crest reduces the stable
time step. A full CPU run with storms would take longer. The local
kernels compiled for SM80 and SM89. GPU wall time has yet to be measured.
