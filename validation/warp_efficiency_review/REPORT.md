# Warp solver efficiency on dev

**Start with the [full shallow-water benchmark](FULL_SWE.md).** It compares
the new `implicit_gravity=True` option and explicit tile scheduling with
the original default adaptive MUSCL–Hancock solver. It includes both
momentum components, wetting, drying, sources and water accounting.

The [local switching experiment](LOCAL_SWITCHING.md) tests whether a
small wet front can use explicit Hancock substeps while the remainder of
the same connected grid advances with one pressure solve.

The earlier studies below isolate individual changes. They compare matched
Hancock schedules, stationary transport preconditioners and a reduced
gravity-wave experiment. Each section has its own baseline.

**All wall times below are Warp CPU measurements.** This host had no CUDA
device. CUDA verification covers compilation and compiler resources only.

## Hancock hydraulics with matched schedules

The comparison uses the same solver, forcing, precision, CFL settings and
execution mode on dev at `cc184a67` and with the changes at `3b7dffab`.
Each case uses a four-cell channel and a reservoir at the western end.
The patches add rain over the channel and a rectangle covering about 0.25%
or 6.25% of the grid. Timings are medians of eight warm hydraulic loops per
revision, with the order reversed on alternate pairs. Both processes were
pinned to the same logical CPU on an AMD EPYC 9V74. Model creation, compilation,
capture and field export are outside the loop clock. Speedup divides the
baseline median by the new median.

| Case | Grid | Mode | Simulated seconds | Steps | Before (ms) | After (ms) | Speedup |
|---|---|---|---:|---:|---:|---:|---:|
| Localized rain | 1024 × 512 | tiles | 40 | 59 | 584.28 | 206.15 | 2.83× |
| Broader rain patch | 1024 × 512 | tiles | 40 | 59 | 921.18 | 611.01 | 1.51× |
| Narrow channel | 2048 × 512 | tiles | 12 | 17 | 206.81 | 107.40 | 1.93× |
| Uniform rain | 512 × 256 | dense | 10 | 14 | 196.19 | 204.61 | 0.96× |
| Fully wet floodplain | 512 × 256 | dense | 10 | 20 | 1213.62 | 1116.23 | 1.09× |

All paired runs matched the SHA-256 digests of every saved array, the
timestep control and the predictor fallback mask. Each case had one CFL
retry on both revisions. The largest absolute water residual was 1.40 × 10⁻⁹ m³.
Dense timings varied between batches. The first six-run batch gave a 19%
longer floodplain median. A subsequent alternating kernel profile gave a 3%
shorter median. The table uses alternating runs without instrumentation.
These controls support a localized gain and give little evidence of a general
dense speedup. [Raw times and checks](timings.json)

For sparse sources, try `execution_mode="tiles"`. A fresh compact solver can
start with an empty prior tile list. Each public advance still scans all seeds
on its first trial. During a rain segment, every tile with a nonzero multiplier
was already seeded if the previous accepted step had rain potential. A new
onset, including a zero rate with nonzero slope, forces a rescan. Released
tiles run once to clear scratch. Restarts and mode changes still invalidate
the schedule. Nonlocal structures and pumps disable this reuse. CUDA reserves
adjacent selected tile slots together.

In the compact corrector, one thread owns the west and south faces of an
active cell and any exposed east or north faces. After validation it writes
both face ledgers in one launch. Boundary contributions accumulate in a
fixed order at corners and holes. CUDA rounds the product before adding it
to each FP64 volume. The predictor avoids duplicate midpoint stores.
On uniform square cells the legacy CFL reduction finds the fastest signal
before dividing by the common width. Graded cells keep their own widths.

## Stationary backward Euler diffusion

The new `linear_preconditioner="warp_multigrid"` option requires a fully active
single FP64 layer with positive storage, diagonal dispersion, interior links
and zero face flow. The geometric hierarchy sums storage and crossing links
over 2 × 2 aggregates, including partial edges. Each cycle uses two-thirds
damped Jacobi before and after coarse correction. A coarse cell gathers its
own residual. The shifted diagonal refreshes on timestep changes, including
retries. A CUDA graph can replay the fixed cycle with stable buffer addresses.

This comparison uses a 128 × 128 unit grid, no-flow boundaries, one second
of diffusion, a relative tolerance of 10⁻¹⁰, a 1,200-iteration cap and
restart length 30 for every method. The clock
includes solver construction, setup, the solve and final concentration.
It excludes building the common problem and computing the independent
discrete cosine transform solution. The CUDA default is diagonal scaling.
The CPU default is the existing packed Gauss–Seidel cycle.

| Dispersion | Old diagonal (ms) | New diagonal (ms) | New Warp cycle (ms) | New CPU default (ms) | Iterations, diagonal → Warp cycle | Warp cycle max error |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 36.45 | 34.55 | 38.77 | 25.06 | 7 → 7 | 8.46 × 10⁻¹⁴ |
| 1 | 216.43 | 183.18 | 56.74 | 48.08 | 33 → 11 | 3.22 × 10⁻¹² |
| 20 | 878.83 | 758.59 | 103.87 | 89.48 | 139 → 20 | 1.89 × 10⁻¹¹ |
| 100 | 2127.36 | 1858.66 | 165.48 | 126.14 | 335 → 28 | 8.40 × 10⁻¹¹ |

The Warp cycle was slower than diagonal scaling for the weakest case.
At dispersion 20 and 100 it was 8.46× and 12.86× faster than **old diagonal
scaling** on this CPU. The existing CPU cycle remained faster on this family.
Neither default changed. Every solve accepted a single step without a retry.
The maximum absolute mass discrepancy for the Warp cycle was 3.27 × 10⁻⁹.

Following the DarcyWarp CPU approach, the common Warp FGMRES implementation
fuses each projection update with the next dot product. Both modified
Gram–Schmidt passes keep the coefficient
column on device. A 15-column restart makes 15 host reads during projection,
down from 270. Start and restart residual checks still use the full operator.
The solver allocates only the basis directions reached. At equal preconditioner,
all paired CPU cases retained their concentration digests and iteration counts.
CUDA uses 32 lanes per 256-element FP64 partial, with a fixed shuffle order.
Last bits can change relative to serial sums, including at convergence thresholds.

## Earlier local-inertial gravity-wave experiment

[The validation script](../warp_gravity.py) tests the parallel hierarchy on
a time-dependent pressure operator. It is outside the production package.
It assumes a closed, fully wet square-cell basin with constant roughness,
no advection and no external sources. A cell at or below 0.1 mm invalidates
the run. This local-inertial control preceded the integration of gravity
into the [full Hancock step](FULL_SWE.md). Its timings apply only to the
reduced model. The two implementations now share pressure solver kernels.

The model updates face depth and friction estimates at the midpoint, using
the previous increment to predict depth. With surface increment δ, midpoint
flux q*, known pressure and drag contribution b, and shared nonnegative
face coefficient K, continuity gives

```text
q* = b − K grad(δ) / Δt
(I − div K grad) δ = −Δt div(b)
h_new = h_old − Δt div(q*)
q_new = 2 q* − q_old
```

K includes the frozen face depth, gravity, drag factor and squared half-step.
The solver rebuilds all coarse links each step, warm-starts the increment
and uses device-controlled preconditioned conjugate gradients. It recomputes
the true residual of the fine system after the solve. The target is the larger
of 10⁻⁹ times the right-hand-side norm and 10⁻¹² m times the square root of
cell count. The final check allows 1% slack in the squared norm. Failed
trajectories yield no solution. Tests include a stationary lake and the
discrete midpoint phase of a small standing wave.

The 256 × 128 control has 2 m cells, a variable bed, 1 m mean depth, two
initial wave modes and Manning n of 0.03. The clock covers 64 simulated
seconds, including all coefficient updates. Times are medians of three warm
loops. Separate replays compare fields every 16 seconds against native
explicit local-inertial integration capped at 0.05 s. The implicit model
omits general source, structure, boundary and diagnostic work. The diagonal
and multigrid PCG rows isolate the preconditioner on the same operator.

| Method | Step (s) | Steps | Total iterations | Wall (s) | Sampled RMSE (mm) | Maximum sampled error (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Native explicit | CFL | 278 | — | 3.355 | 0.0512 | 0.135 |
| Diagonal PCG | 1 | 64 | 1228 | 1.228 | 0.0494 | 0.242 |
| Multigrid PCG | 1 | 64 | 434 | 0.983 | 0.0494 | 0.242 |
| Diagonal PCG | 4 | 16 | 1377 | 1.259 | 0.0417 | 0.142 |
| Multigrid PCG | 4 | 16 | 229 | 0.446 | 0.0417 | 0.142 |
| Diagonal PCG | 8 | 8 | 1409 | 1.200 | 0.1361 | 0.577 |
| Multigrid PCG | 8 | 8 | 166 | 0.324 | 0.1361 | 0.577 |
| Diagonal PCG | 16 | — | — | failed | — | — |
| Multigrid PCG | 16 | 4 | 123 | 0.219 | 0.5826 | 2.285 |

At 4 s the V-cycle gave a 2.82× speedup over diagonal PCG with the same
sampled depth error. All accepted implicit runs had absolute final volume
errors under 10⁻¹² m³. At 16 s the diagonal solve reached the 200-iteration
cap on its first step and missed the residual target. Multigrid converged
but the timestep error had grown substantially. A successful linear solve
alone cannot qualify the timestep.

Halving the explicit reference cap from 0.05 s to 0.025 s changed the
sampled fields by 0.00710 mm RMS, with a maximum change of 0.0187 mm. This
is material when comparing the small differences at 1 s and 4 s. The
reference is a second discretization of the equations.

A second basin used 512 × 256 cells at the same spacing, doubling the
physical lengths of the two wave modes. At 4 s the multigrid solve took
214 iterations and 1.708 s versus 1,345 iterations and 5.002 s for diagonal
PCG, a 2.93× gain. Both had 0.00931 mm sampled RMS error. The explicit
control took 278 steps and 12.628 s with 0.0196 mm sampled RMS error.
These results support further testing of a pressure solve on fully wet
domains. They give no performance estimate for moving shorelines, open
outlets or an advective flood. [Both basin runs](gravity.txt)

## CUDA checks and reproduction

The Warp 1.17.0 ahead-of-time compiler and CUDA 12.9 `ptxas` compiled the
changed modules for SM 80 and SM 89. All 76 selected forward entry points
per target had zero spill stores and loads. The SM 89 predictor used 122
registers per thread and the contact kernel used 62. An experimental flux
shortcut raised the contact register count and was discarded. Inspection
found the FP64 shuffle tree in the projection kernels and no atomic adds
in the compact accepted-face kernel. [Compiler counts](cuda.json)

Runtime throughput, graph capture, device parity and the optimal operating
range on CUDA still need hardware measurements. The controls use the first
CUDA device when available and otherwise select CPU. The gravity experiment
requires CUDA conditional graph support on GPU. The native production
solver remains independent of that experiment.

```sh
python -m validation.warp_efficiency
python -m validation.warp_gravity
python -m pytest -q tests/test_hancock_compact.py tests/test_full_swe_pumps.py tests/transport/test_warp_multigrid.py tests/test_warp_gravity.py
```

For a same-device comparison, use [the same harness](../warp_efficiency.py)
with each installed revision. The older revision supports the diagonal
and auto controls. Compare identical modes before changing preconditioner.
Use eight repeats and alternate revisions to match the timing protocol.
The public module defaults to five repeats for a single installation.

```python
from validation.warp_efficiency import run

records = run(device="cuda:0", repeats=8, preconditioners=("diagonal", "auto"))
```

For the second pressure control, call `validation.warp_gravity.compare`
with `nx=512`, `ny=256`, `dts=(4.,)` and the selected device.

The [transport tests](../../tests/transport/test_warp_multigrid.py) check
masked FP32 and FP64 projection against scalar passes on the same device,
partial warps, recursive reductions, odd grids, restarts, a shortened
timestep, graph replay and rejected-trial isolation. The [hydraulic tests](../../tests/test_hancock_compact.py)
compare corner, mask-hole, stage and changing-rain ledgers. The
[gravity tests](../../tests/test_warp_gravity.py) cover two independent
analytical checks and rejection of a dry initial state.
