# The implicit Hancock default on Warp CPU

**Local switching ran 2.88–5.44× as fast as default explicit Hancock on
three connected wet grids with a front or opening.** The gain over the
previous local implementation was 1.43–1.81× on those grids. The
retained outlet was effectively tied with explicit Hancock. For extensive
wetting and drying or high velocities, prefer explicit Hancock.

## Selecting the integrator

| Factory options | Behaviour |
|---|---|
| Omit both | Explicit adaptive MUSCL–Hancock, the overall default |
| `implicit_gravity=True` | Pressure steps with local explicit substeps when needed |
| `implicit_gravity=True, local_switching=False` | Earlier whole-grid switching |

These are full shallow-water solves including momentum advection in both
directions. Use a fresh solver for each comparison. The factory alias
`solver_method="explicit"` selects a different local-inertial model.

```python
from floodwarp import create_overland_solver

model = create_overland_solver(**grid_inputs, device="cpu", implicit_gravity=True)
model.set_water_depth(depth=initial_depth)
stats = model.run_device_loop(duration=duration)
print(stats["steps"], stats["pressure_steps"], stats["local_steps"])
print(stats["pressure_iterations"], stats["pressure_chebyshev_sweeps"])
```

The solver rebuilds the explicit band every trial. Cells can return to
the pressure step as the front moves or smooths out. High speeds, a band
covering more than a quarter of active cells, nearby dry cells or a stage
boundary in the band can require an explicit step everywhere. The next
trial checks again. See the [selection and flux rules](LOCAL_SWITCHING.md#how-the-switch-works)
and the [supported inputs](../../docs/INPUTS.md#experimental-hancock-scheduling-and-timestep-controls).

## Full solver measurements

Times are median wall seconds on one logical CPU. Both ratios divide
the named comparison time by the new implicit time. The last columns
count accepted steps in the default and new solves, then how many of
the new steps used a local band.

| Case | Explicit | Prior local | Implicit | vs explicit | vs prior local | Steps | With band |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pulse with rain and infiltration | 2.2164 | 0.7168 | 0.4076 | 5.44× | 1.76× | 147 → 15 | 15 |
| Wet-bed front | 1.4207 | 0.7046 | 0.4935 | 2.88× | 1.43× | 140 → 14 | 14 |
| Free opening | 1.4657 | 0.4893 | 0.2705 | 5.42× | 1.81× | 137 → 14 | 14 |
| Rainfall basin | 5.1152 | 2.2864 | 2.0703 | 2.47× | 1.10× | 590 → 170 | 0 |
| Wave 128 × 64 | 2.6171 | 0.7646 | 0.3995 | 6.55× | 1.91× | 640 → 63 | 0 |
| Wave 256 × 128 | 8.2133 | 2.1457 | 1.1180 | 7.35× | 1.92× | 590 → 59 | 0 |
| Wave 512 × 256 | 26.7575 | 6.8430 | 3.8207 | 7.00× | 1.79× | 588 → 59 | 0 |
| Small wet dam | 0.1201 | 0.1445 | 0.0828 | 1.45× | 1.74× | 175 → 130 | 6 |
| Stoker shock | 0.6939 | 0.9021 | 0.5816 | 1.19× | 1.55× | 385 → 378 | 1 |
| Ritter dry front | 0.9027 | 1.0904 | 0.7305 | 1.24× | 1.49× | 552 → 552 | 0 |
| Thacker shoreline | 0.4916 | 0.5846 | 0.4441 | 1.11× | 1.32× | 339 → 339 | 0 |
| Retained outlet | 0.5448 | 0.5968 | 0.5347 | 1.02× | 1.12× | 97 → 97 | 0 |

On the three wave basins and the rainfall basin, every accepted step
used pressure without a local band. On the Ritter, Thacker and retained
outlet cases every step used the original explicit update, which
reproduced the default fields exactly. Command reuse can save host
time even during full-grid explicit steps. The small timing differences
on these cases are sensitive to system load.

### What changes under CPU graph replay

A separate comparison used `use_cpu_graph=True` for both current modes.
This removes most host dispatch from both loops. Wall time still includes
graph capture. The three connected grids retained substantial gains.
The mostly explicit cases ran slower with the pressure screen enabled.
Each graph run reproduced its corresponding host fields exactly.

| Case | Explicit (s) | Implicit (s) | vs explicit |
|---|---:|---:|---:|
| Pulse with rain and infiltration | 2.1462 | 0.5301 | 4.05× |
| Wet-bed front | 1.4074 | 0.5258 | 2.68× |
| Free opening | 1.4900 | 0.3162 | 4.71× |
| Rainfall basin | 3.6544 | 1.3889 | 2.63× |
| Small wet dam | 0.0546 | 0.0703 | 0.78× |
| Stoker shock | 0.4860 | 0.5483 | 0.89× |
| Ritter dry front | 0.5440 | 0.6178 | 0.88× |
| Thacker shoreline | 0.2786 | 0.3451 | 0.81× |
| Retained outlet | 0.4191 | 0.4453 | 0.94× |

The rainfall graph row is a separate rerun in isolation. In the first
batch, which overlapped compilation on other cores, default Hancock
varied from 4.14 to 13.03 seconds. Repeating all four pairs in isolation
narrowed the default range to 3.60–3.72 seconds. The raw file retains
both batches.

### Protocol

The current solver is [5d5c71cc](https://github.com/Lincoln-Environmental/floodwarp/commit/5d5c71ccfbbf63c0a12372dfa0e910eee603096f).
The [prior local solver](https://github.com/Lincoln-Environmental/floodwarp/commit/43a630c07bffcc2f52add42a457333b5d11b6ccd)
used both switches set to true. The primary comparison used the
unmodified factory and loop defaults for explicit Hancock and added
only `implicit_gravity=True` for the new method. Two Python processes
shared one logical CPU on an AMD EPYC 9V74 with Warp 1.17 and Python 3.14.
Each case and method had one warmup. Three methods rotated first
position over six groups on the connected grids and three groups on
the other cases. The graph comparison alternated two methods over
four groups after warmup. Independent checks ran on other cores during
part of the measurement period.

Wall time includes inputs, construction, initialization, the complete
hydraulic loop with rejected attempts, final depth and momentum reads,
and water accounting. JIT compilation during warmup, file output and
analytical references were excluded. The [raw results](implicit_default.json)
include every timed repetition, loop times, digests, errors and step
counts. The [connected cases](LOCAL_SWITCHING.md#end-to-end-cpu-time)
use 256 × 128 cells at 2 m spacing and 16 seconds of simulated time.
The remaining inputs come from the [full solver cases](../warp_default.py).

## Accuracy and conservation

The previous and new local solvers made the same number of pressure,
local and total accepted steps and CFL rejections on every case.
Changing the linear iteration changes floating-point results. Across
all twelve cases the largest final depth change from the previous local
solver was 1.04 × 10⁻¹¹ m. The largest change to either momentum component
was 3.59 × 10⁻¹¹ m²/s. No pressure solve required a retry. The worst
verified residual was below 19.1% of the allowed norm. The maximum
absolute water balance error was 7.28 × 10⁻¹¹ m³.

The following are final depth RMS errors in millimetres. The pulse and
opening use the same [fourfold spatial refinement](LOCAL_SWITCHING.md#accuracy-and-water-balance)
of the original explicit solver, averaged back onto the coarse cells.
The other references are analytical cell averages.

| Case | Explicit | Implicit |
|---|---:|---:|
| Pulse with rain and infiltration | 0.684253 | 0.685236 |
| Wet-bed front | 1.451845 | 1.451876 |
| Free opening | 0.002116 | 0.003015 |
| Small wet dam | 2.048738 | 2.049849 |
| Stoker shock | 6.467970 | 6.434302 |
| Ritter dry front | 3.919213 | 3.919213 |
| Thacker shoreline | 2.079189 | 2.079189 |

In a separate 96 s check the spreading pulse exceeded the band limit.
The solver took 112 local steps and 73 whole-grid explicit steps. The
wet-bed front and opening each used a band on all 84 steps. Final depth
RMS differences from default Hancock were 0.548 mm for the pulse,
0.125 mm for the front and 0.0175 mm for the opening.

The installed wheel resumed checkpoints written by the previous revision
in all three modes. To resume an older whole-grid pressure checkpoint,
set `local_switching=False` alongside `implicit_gravity=True`. Older local
checkpoints work with the new implicit default. Resuming a local solve can
produce small differences within the pressure tolerance.
For saved Python options, `create_model_from_config` keeps the historical
whole-grid behaviour when the switch is absent. Save `local_switching=True`
explicitly when recording new local options.

## Where the work went

- The screen supplies the maximum depth and speed for the macro CFL.
  Uniform interior cells share a predictor. Boundary cells still use
  one-sided reconstruction. Both directions of contact-HLL run in a
  single launch per substep. Each shared face retains a single owner.
- The band keeps a byte mask and a bounded index list. Seven idle
  fine-grid pressure vectors hold original centres, balances and face
  integrals. Original centres are restored before the conservative
  update, including on rejection. The dedicated band arrays on the
  256 × 128 grid shrank from 2,457,764 to 65,700 bytes. This excludes
  the existing solver and pressure hierarchy, scalar control extensions,
  allocator overhead and host commands.
- Host stepping reuses Warp launch commands for matching arrays and
  parameters. Graph capture records the kernels directly. All grid
  selection, subcycling and pressure decisions stay on device during
  graph replay.
- For the symmetric positive definite pressure matrix A with diagonal D, the absolute row
  sums of I − D⁻¹A are 1 − 1/D. Diagonal scaling makes D⁻¹A similar
  to a symmetric operator. From a zero start, after k Chebyshev
  steps the relative residual norm is bounded by
  `sqrt(max(D)) / T_k(1/r)`, where r bounds those row sums.
  Use 14 steps for r ≤ 0.4 and 32 for r ≤ 0.79. The bounds are below
  7.7 × 10⁻¹⁰ and 5.3 × 10⁻¹⁰ respectively. The second range applies
  to the local solver. Harder systems retain the packed V-cycle PCG
  solver. Zero initial residuals skip the hierarchy setup. Both paths
  still recompute the actual residual before accepting the step.
- The same FP64 Warp stencil operates on consecutive cells per CPU
  work item and one cell per CUDA thread. NVRTC and ptxas compiled
  all 19 forward kernels in the pressure and local modules for SM 80
  and SM 89 without register spills. **No GPU was available to test
  execution, graph replay, accuracy or throughput on CUDA.**

## Reproduce

Run these commands from the checkout with the development package
installed. The runner compares the three current modes. To time the
prior local solver, use revision `43a630c0` of the package and its
runner. Its `local` row sets both flags. For wave basins on the older
revision call `validation.warp_local_switching.run("large", "local", device="cpu")`
directly, substituting `"basin"` or `"strong"` as needed. For CUDA, use
`--device cuda:0` and omit `--cpu-graph`.

```sh
python -m validation.warp_local_switching --device cpu --case pulse --case front --case opening --repeats 6
python -m validation.warp_local_switching --device cpu --case rain --case basin --case strong --case large --repeats 3
python -m validation.warp_local_switching --device cpu --case weak --case ritter --case stoker --case thacker --case outlet --repeats 3
python -m validation.warp_local_switching --device cpu --cpu-graph --repeats 4
python -m pytest -q tests/test_hancock_local.py tests/test_hancock_pressure.py
```
