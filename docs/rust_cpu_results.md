# FloodWarp on four Rust CPU threads

**Four threads can reach GTX 1050 throughput.** On the dry-start Orton
Bradley case, EPYC 9V45 ran faster than both archived GPU loops. Xeon
8573C reached 88% of Vulkan throughput. These two Linux guests each
exposed two cores with SMT and 15 GiB of RAM. Four Neoverse-N2
cores without SMT ran within 1.5% of CUDA. These are hosted processors.
An office machine needs its own timing check.

**Resolve the hydraulic clock before interpreting a map.** On the 5 m
release grid the benchmark clock produced a 0.581 m peak. The smallest
cap tested gave 0.250 m at another location and 48 cells above 10 cm
instead of 233. Even the two finest runs differed locally by 16.5 mm.
The [six-clock experiment](../examples/orton_bradley/rust_refinement.json)
cost 24.45 s at the performance setting and 1,034.75 s at the finest
setting on EPYC 9V74. The faster clock satisfies the hydraulic guards
and closes the global budget. Those checks alone cannot establish
time resolution. The [peak trace](../examples/orton_bradley/rust_peak_routes.json)
shows the preceding row supplied 13.54 m³ versus 2.83 m³ to the first
peak cell on the benchmark and 45 ms clocks. Rain less infiltration
there was 0.086 m³ on each.

## What the CPU backend supports

| Area | Available | Limits |
|---|---|---|
| Structured Hancock | Dense, compact and automatic row segments, damped, geometric and legacy prediction, spatial rain, losses and Manning, graded cells, stage and free outlets, structures and pumps | FP64 predictor and fluxes. The benchmark uses FP32 only for the Manning power in the drag calculation. |
| Local Hancock | DIS, block and quadtree grids, packed faces, inflow, normal depth, two-rate explicit and pressure, gauges | Use the local boundary API. Set forcing between intervals. |
| Gravity | Uniform square raster with dense or packed pressure, PCG, bounded Chebyshev, local explicit band. Signed meshes with diagonal or symmetric V-cycle PCG | Experimental. Hydraulic selection can remain explicit. Measure the whole interval and refine the clock. |
| Diagnostics and recovery | Accepted face integrals, ledger, raster peaks and optional hazard, resident snapshots, file restart, local interval undo | For structured interval errors restore a checkpoint. Local schedules must be configured again on reconstruction. |
| Calibration | Resident tangent, adjoint and pressure transpose, sampled outputs, fixed-clock replay and checkpointing | Dense raster or single-rate local method. Pumps are forward only. Adaptive clock and switching decisions are held fixed. |

Select `device="rust:cpu", threads=4` with the
[installation and solver examples](rust_cpu.md). Warp supplies model
preparation and host arrays in FloodWarp. Hydraulic intervals run in
one Rust process with a persistent thread pool. No GPU driver is needed.

## Matched Orton Bradley loops

The paired tests start with dry terrain and soil, 559,985 active cells,
212 coastal faces, rainfall offset 86,250 s, damped prediction, a 1 s
cap and output at thirds of each run. All 180 s loops took 745 accepted
steps and rejected one. The 30 s check took 110 and rejected one.

| Host or reference | Warp CPU 180 s | Rust 1 thread | Rust 2 threads | Rust 4 threads | Speedup over Warp CPU |
|---|---:|---:|---:|---:|---:|
| [EPYC 9V45](../examples/orton_bradley/rust_simd.json) | 137.85 s | 55.74 s | 28.98 s | 21.42 s | 6.44× |
| [Xeon 8573C](../examples/orton_bradley/rust_desktop.json) | 192.64 s | 69.65 s | 35.68 s | 27.97 s | 6.89× |

The baseline is the fastest [screened Warp CPU mode](../examples/orton_bradley/rust_graphs.json),
sparse graphs. The EPYC took 3.09 s against 20.48 s at 30 simulated
seconds. At 180 s it completed 19.48 million nominal active cell-steps/s,
8.40 simulated s/s and 28.75 ms per accepted step. With model construction,
preparation, balance checks and readback it took 22.27 s and used
84.91 CPU s. The worker reserved 526 MB. Rust results were identical
across thread counts. Maximum differences from Warp were 3.82e-10 m
for depth, 2.15e-9 m²/s for momentum and 9.16e-9 m³ for integrated
face volumes. The final residual was −7.28e-12 m³.

With the verified [release inputs](../examples/orton_bradley/README.md)
and rasterio installed, run the following at the FloodWarp root in a
fresh output directory. The checker also accepts the paired JSON records
in the table. It checks reporting times, work, numerical differences,
water budgets and storm outputs before printing throughput ratios.
Ratios above one mean the four-thread CPU loop was faster.

```sh
python -m examples.orton_bradley.rust_cpu orton_bradley_v0.1.0 paired --rescale
python -m examples.orton_bradley.rust_compare paired/timings.jsonl
```

The [physical GTX 1050](../examples/orton_bradley/damped_gtx1050.json)
took 24.498 s in Vulkan and 23.705 s in Warp CUDA graphs. The EPYC
delivered 1.14× and 1.11× those rates respectively. These compare
hydraulic loops across machines. All timings exclude compilation.
The GPU archive itself shows up to 1.34 mm between the two final
depth fields. At 1 mm, three cells changed peak classification.
At 10 cm, both implementations and the CPU counted 233 cells.
The [four-core ARM Neoverse-N2](../examples/orton_bradley/rust_vector_pairs.json)
took 23.38 s with the same exported inputs. It processed 17.85 million
nominal cell-steps/s in 31.38 ms per step on four physical cores without
SMT. This is within 1.5% of CUDA wall time for the loop. No paired Warp
CPU run was made on this host.

The [shared vector kernels](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/shared-vectors.json)
also ran in 21.11 s on a four-thread Xeon 6975P-C.

## Picking a method

| Workload | Choice and evidence |
|---|---|
| Dense rainfall | Use structured dense or auto. The 5 m Orton screen found no eligible gravity step in the benchmark. |
| Narrow wet corridors | Use compact for coherent reaches. On 524,288 cells and 2% wet rows it took 13.8 ms against 180.2 ms dense. The crossover moved towards 80–90% for wide wet rows. Distribution matters. |
| Smooth standing wave | On the 512 × 256 corridor, packed pressure with Chebyshev took 48.8 ms versus 66.5 ms on Vulkan and 110.2 ms on CUDA. Always check the true residual. |
| Varying river and floodplain | Prefer the hydraulic switch. Over one compressed hour it took 41.94 s against 55.58 s for the fastest fixed schedule, 139.90 s for single-rate sparse explicit and 45.07 s for the timing-driven switch. |
| Near the crest | Check local depth against explicit refinement. Rust and Warp pressure agreed within 1.23e-15 m, yet the maximum difference from a 50 ms explicit reference reached 71.9 mm. |

See [sparse tests](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/lateral.json),
[pressure tests](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/compact.json),
[matched schedule trials](../benchmarks/rust_schedule.json) and
[crest accuracy](../benchmarks/rust_accuracy.json).

On that crest, [limiting only the fast mesh](../benchmarks/river_inner_cpu.json)
to 250 ms kept all 15 outer steps, reduced the maximum depth difference
to 5.86 mm with diagonal pressure and took 7.39 s. Subcycled explicit
took 6.44 s with a 9.52 mm difference. At 125 ms the pressure screen
kept every face explicit. Both versions then differed from the reference
by 3.21 mm at most. Pressure at 250 ms also increased the largest
face-volume difference from 1.86 to 10.24 m³. Check the fluxes separately for transport.

With 180 separate 20 s output windows on 304,552 cells, [EPYC 9V45](../benchmarks/rust_hour.json)
took 35.20 s wall time against the [GTX 1050](../benchmarks/leaf_hour_gtx1050.json)
at 39.19 s Vulkan and 21.76 s CUDA. The CPU hydraulic portion took
30.03 s against 28.76 s Vulkan. Output costs affect the ranking.
On the [i7-8750H comparison](../benchmarks/leaf_gtx1050.md), the
short switching run took 5.66 s on four CPU threads, 1.63 s on Vulkan
and 1.35 s on CUDA. In a [60 s baseflow test](../benchmarks/leaf_baseflow_gtx1050.json)
with the same laptop and full fields every 20 s, explicit took
380 ms on four Rust threads, 197 ms on Vulkan and 89 ms on CUDA.
Single-rate pressure reduced accepted steps from 98 to 33 but took
437 ms, 232 ms and 316 ms respectively. The recorded laptop CPU
timings include contention.

A [hosted EPYC 9V45](../benchmarks/rust_baseflow.json) ran the same
60 s protocol in 180 ms explicit and 178 ms with pressure, including
the three full output reads. The hydraulic loops took 142 and 140 ms
against Vulkan's 114 and 120 ms. Output synchronisation reversed
the order. Neither timing includes loading, construction or warm-up.
Repeat with `python -m benchmarks.rust_baseflow`.

Longer CPU-only evidence includes the first [105 hours](../benchmarks/rust_first_storm.json)
and an independent [48-hour major flood](../benchmarks/rust_major_event.json)
on this mesh. The latter ran in 83.7 minutes of hydraulics. Reopening
the last checkpoint reproduced the final 15 minutes exactly. The two
tests have different initial conditions. The complete six-week test
uses a [192-cell control](../benchmarks/rust_explicit.json).
It took 1.03 s on Rust versus 21.93 s on Warp CPU. The production
Purau 10 m inputs were unavailable.

At Orton, the [first 30 minutes](../examples/orton_bradley/rust_coast.json)
required 19,608 accepted steps, one rejection and 815.45 s of hydraulic
work on Xeon 8370C. The last minute replayed exactly after saving and
reopening a 246 MB checkpoint. Peak water-balance error was 6.99e-10 m³.
The rapid dry start overstates sustained throughput.

## Runtime and inversion

The combined predictor, flux and correction took 20.01 of 27.97 s on
the 8573C. The first source half-step took 6.27 s, screening 1.58 s and list work
0.023 s. The separate streaming probe on 6975P-C reached 18.13, 32.40
and 34.69 GB/s on one, two and four threads. Arithmetic, cache reuse and
memory traffic all matter. Doubling logical threads on two physical
cores gave smaller gains than using both cores. Streaming alone cannot
identify a limiting resource. The clock often dominates cost per simulated hour.

The DarcyWarp techniques that transferred well were persistent worker
storage, compact pressure rows, reused stencil geometry and resident
derivative evaluation. On the [900 s baseflow](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/packed-river.json)
keeping the same 26,516 pressure rows and reducing the surrounding
hydraulic work cut the loop from 10.06 to 2.87 s. Parallelising the
[small matrix products](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/parallel-river.json)
on a different host increased the loop from 3.61 to 4.09 s. The
worker keeps the small solve serial. In the [compressed hour](../benchmarks/rust_preconditioners.json),
a V-cycle reduced PCG iterations from 10,217 to 6,785 yet increased
solution time from 1.16 to 2.47 s. A K-cycle was not ported.

For calibration with synthetic observations, the [51-parameter pressure
fit](../benchmarks/rust_longitudinal.json) used 64 accepted steps.
Mean forward and reverse times were 0.358 and 1.897 s, with 33.89 s for
optimisation. The [same inversion on GTX 1050 Vulkan](../benchmarks/leaf_64_fit_gtx1050.json)
used 22.39 s of active fit time, excluding 634 s of thermal waits.
The CPU took less time per forward trial and used 154 MB versus
1,035 MB of action storage. The GPU retained all forward states
and ran the reverse in half the time. The largest difference in
the 51 fitted log multipliers was 5.03e-15.

On a 32-step pressure fit, retaining 32 CPU checkpoints reduced
optimisation from 20.82 to 16.86 s compared with four checkpoints.
Action memory increased from 151 to 165 MB. Estimates were identical.

The [1,348-parameter wet Orton fit](../examples/orton_bradley/rust_wet_fit.json)
took 1.15 and 8.99 s per evaluation and 145.93 s for optimisation after
spin-up. The fixed clock excludes derivatives of adaptive scheduling.
These fits reached their iteration limits. Infiltration was weakly
constrained in the 0.70 s Orton window. Field recovery over a long storm
remains unqualified. In a [separate GTX 1050 experiment](../examples/orton_bradley/README.md),
refining the synthetic observation clock alone increased RMS error
in the fitted log-Manning field from 0.0126 to 0.0380.

GPU candidates include the measured row-edge activity checks, exact
reuse of soil capacity, the fused donor test with conservative retry,
resident output sampling and forward checkpoints for pressure
adjoints. Test each with representative occupancy and data-transfer
costs. Retain independent reference equations and the existing guards.
