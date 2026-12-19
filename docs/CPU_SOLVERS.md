# CPU scheduling, local timesteps and packed transport

FloodWarp advances the surface shallow-water equations explicitly. A packed
multigrid V-cycle can help the linear system in stationary implicit solute
transport. For the surface equations the useful changes are in work selection,
memory access and the cost of dispatching steps.

## Choosing an execution path

- On CPU, forward Hancock runs using `execution_mode="tiles"` now pack required
  tiles in raster order without atomics. When at least 90% of the padded tiles
  are scheduled, kernels read the grid consecutively. The 90% cutoff is a
  heuristic. Activity, neighbours and one final sweep of released tiles are
  still tracked. Hybrid runs and adjoints keep their existing scheduling rules.
- For a long native raster SWE run in one process, try
  `solver.run_device_loop(duration=20., use_cpu_graph=True)`. This records the
  native trial loop once per call. It still checks the CFL, retries rejected
  steps and enforces the step budget. Warp CPU capture is process-wide. Avoid
  concurrent Warp work, Python step callbacks and custom solver subclasses.
  For short calls, the capture cost can outweigh the saving. The default host
  loop remains available.
- With the local-inertial solver, try
  `solver.run_spatially_adaptive_loop(duration=90., max_levels=5, wet_max_level=2, buffer_wetting_front=True)`.
  This optional CPU guard holds potentially reachable dry cells on the base
  clock. The radius is the number of ticks before the next schedule rebuild.
  The guard includes prescribed stages and predicted source water. It can
  schedule extra cells across barriers or during widespread rain. Check
  `buffered_cell_classifications` and compare local depths with a refined
  global timestep. The base CFL is still fixed within each macrostep.
- For a stationary, fully wet, fully active FP64 `StructuredGrid3D` layer with
  scalar or axis-aligned dispersion, try the following solver.

```python
from floodwarp.transport import TransportSolver

solver = TransportSolver(
    problem, backend="warp", device="cpu",
    method="backward_euler", advection="upwind",
    linear_preconditioner="packed",
)
```

The default preconditioner remains diagonal. When no interior diffusion links
exist, both choices take that diagonal path. Explicit transport, live
hydraulic receipts, changing water storage, inactive masks, terrain meshes,
multiple layers, full cross tensors and CUDA are outside the packed path.

The preconditioner stores all levels in contiguous CPU buffers. Each 2 × 2
aggregate sums storage, sinks and parallel face conductances. Coarse matrices
are the Galerkin projection of the diffusion operator with extraction, boundary
losses and outgoing advection on the diagonal. A cycle uses forward and
backward Gauss–Seidel, summed residuals and piecewise constant corrections.
Numba reads Warp CPU arrays through shared NumPy views. A changed trial
duration updates every diagonal. FGMRES retains the full upwind operator,
true residual, positivity checks, mass budget and retry policy.

## Raster forcing and diagnostics

For uniform source rates, pass scalars to `set_source_rates`. On a fully
active raster the solver fills the Warp buffers directly. Masked rasters
keep zero rates outside the domain. Both inputs are checked before either
rate is replaced. Rejected momentum also leaves the accepted state intact.

Depth and momentum getters return independent snapshots of the requested
components. On CUDA the raster solver packs the requested components before
transfer. Its cumulative water report reduces rain, soil, depth, inflow,
outflow and evaporation to at most 1,024 rows of six FP64 numbers (48 KiB).
Graded widths weight the four depth fields. Inflow and outflow are already
volumes. Pumps and intakes retain their own ledgers. CUDA summation order
can differ from the host calculation.

On a fully active 1,024 × 1,024 raster, one Intel Xeon Platinum 8573C hardware
thread gave the following timings with Python 3.14.10 and Warp 1.17.0. Each
entry averages two process medians of 25 calls after three warmups, running
the revisions in reverse order on the second pair. These measure individual
operations and exclude the hydraulic solve.

| Operation | `7be0c83` (ms) | Updated (ms) |
| --- | ---: | ---: |
| Set two scalar rates | 24.69 | 1.05 |
| Set two spatially varying rates | 26.08 | 8.57 |
| Read depth | 2.26 | 1.55 |
| Read both momentum components | 2.29 | 1.90 |
| Read water accounting | 6.17 | 3.50 |

The tests in `tests/test_full_swe.py` compare the reduced totals with
direct integration on uniform and graded grids and check snapshot ownership.
The CUDA kernels were compiled offline for SM 89. GPU timings and numerical
parity still need a CUDA device.

## Local water balance at reduced precision

With `FLOODWARP_PRECISION=mixed` or `fp32`, local time stepping (LTS) keeps
the unused fraction of a depth update in each cell's existing FP64 volume
register. Rain, other sources and infiltration use the same metered amounts
in storage and accounting. The outflow limiter reserves enough water for
the two FP32 rounding operations when it rescales a discharge. These changes
apply to the indexed and graph kernels.

At each completed macrostep, `compute_diagnostics` includes the retained
volume in `total_surface_water_volume` and also reports it separately as
`lts_storage_remainder_m3`. The depth raster retains its original precision.
The next LTS call uses that volume even if the schedule capacity changes.
Resetting depth or switching to global stepping starts from the raster,
which can round storage once at the transition. Traditional subgrid geometry
supports FP32 and FP64. The conditioned mixed path rejects it.

In the 8 × 8 draining valley test, 1,800 s of nominal 20 mm/h rain delivers
64 m³. On the CPU the mixed-precision balance residual fell from
−3.98 × 10⁻⁶ m³ to −1.42 × 10⁻¹⁴ m³, including 5.36 × 10⁻⁷ m³ held in
the register. This measures closure against applied rainfall. Rounding
the source rate and timesteps gave 64.00000078 m³ of applied rain.
Separate tests apply eight increments of 2⁻²⁶ m to a closed 1 m column
and check each volume, the final depth raster, a reset and a mode change.

```bash
for precision in fp64 fp32 mixed
do
  FLOODWARP_PRECISION=$precision python -m pytest -q tests/test_local_inertial.py tests/test_sources.py tests/test_rainfall.py
done
```

## CPU measurements

These are synthetic tests pinned to one AMD EPYC 9V74 hardware thread per
process with Python 3.14.10 and the project pins. Other cores could be busy.
Times are medians of four warmed trials. First-use compilation is excluded.
No GPU or concurrent-model throughput was measured. Run
`python -m validation.cpu_solvers` from the repository root to repeat the
current comparisons. The last section of that script sets the case sizes.

### Hancock

The baseline was `c4a0c92`. For a version comparison, call the same
`validation.cpu_solvers.hancock` function against each package with
`graph=False` for the baseline. Alternate version order and compare the
returned `check` records. Each fresh solver advances the same 20 seconds.
Times include loop and graph capture, excluding model setup and output checks.

| Case | Grid | Original tiles | Updated tiles | Updated tiles with CPU graph |
|---|---|---:|---:|---:|
| Flowing channel | 512 × 256 | 68.6 ms | 63.3 ms | 41.2 ms |
| Rain across the grid | 512 × 256 | 628 ms | 416 ms | 399 ms |
| Wet floodplain | 512 × 256 | 2.715 s | 2.036 s | 1.904 s |
| Flowing channel | 2048 × 512 | 322 ms | 236 ms | 219 ms |

Hashes matched for all checkpoint fields, control data and fallback flags.
The water residuals and timestep statistics also matched. Each case had one
rejected CFL trial and 28 accepted steps except the wet floodplain, with 41
accepted steps. The million-cell run is a sparse four-cell-wide channel.
Use a full storm on the intended terrain to estimate a production runtime.

A separate 639 × 95 partial-flood test varied the last active tile column.
At 90% and 95% occupancy, direct sweeps took 327 and 332 ms for six simulated
seconds, compared with 356 and 371 ms with the original tile traversal.
The state hashes matched on both sides of the cutoff, including at 75% and 85%.

A single captured 240 s run on 129 × 51 cells covered three rainfall pulses
and intervening dry periods. Dense host stepping, tiled replay and hybrid
replay matched across 337 accepted steps and one retry. Integrated rainfall
was 849.7875 m³ and the water residual was 1.82 × 10⁻¹¹ m³.

### Local-inertial release

A circular 1 m deep pool expands onto a dry 512 × 256 grid of 10 m cells
over 90 s. The last two columns compare the final depths with the same grid
using global steps capped at 0.125 s. Halving the cap from 0.25 s changed the
reference by at most 2.62 mm. This is a temporal convergence check.

| Method | Base steps | Time | Max absolute difference | RMS difference |
|---|---:|---:|---:|---:|
| Global CFL | 65 | 2.390 s | 74.2 mm | 2.30 mm |
| Local | 87 | 1.348 s | 496.0 mm | 17.85 mm |
| Local with buffer | 69 | 1.120 s | 68.5 mm | 2.09 mm |

All three relative water-balance errors were below 3 × 10⁻¹⁵. Mass balance
alone missed the front error. The buffered and ordinary global runs differed
by up to 9.18 mm. On a smooth, fully wet test the buffer had no effect on the
final depths. The original unbuffered mixed-precision schedule also triggered
the negative-depth guard on the 160 × 80 release regression. The buffered
case completed in FP64, FP32 and mixed precision. The safeguard remains active.

### Implicit solute transport

The closed 256 × 256 grid uses 1 m cells, a Gaussian and a rectangular pulse
over a constant background. Each run accepts one 1 s backward Euler step
without retries. The dimensionless diffusion number is D Δt / Δx².
Both solvers use relative tolerance 10⁻¹⁰, absolute tolerance 10⁻¹², restart
30 and an iteration ceiling of 1200 so the strongest diagonal case can finish
the same step. The normal ceiling is 300. The closed-grid reference is the
discrete Neumann solution by cosine transform.

| Diffusion number | Iterations, diagonal / packed | Diagonal | Packed | Shared problem setup | Speedup including setup |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 7 / 3 | 0.125 s | 0.131 s | 1.093 s | 0.99× |
| 1 | 33 / 7 | 0.632 s | 0.152 s | 0.864 s | 1.47× |
| 20 | 140 / 15 | 2.486 s | 0.344 s | 0.850 s | 2.79× |
| 100 | 346 / 21 | 6.296 s | 0.518 s | 0.927 s | 5.00× |

Each method time includes construction of the solver and preconditioner.
The last column adds one shared problem preparation to each method time.
The largest absolute concentration error across both methods was 3.34 × 10⁻¹⁰
or less. A separate pure-advection case took 56 iterations for both settings
and returned identical concentrations. Initial Numba compilation can cost
seconds on a cold machine. The strongest benefit is for repeated,
diffusion-dominated solves on the same prepared grid.
