# Full shallow-water solves against default Hancock

**The full semi-implicit solver was about twice as fast on the rainfall
basin and 3.51–4.00× as fast on the wave basins.** These are end-to-end
CPU measurements against the original default. Two rainfall batches gave
2.14× and 1.94×. GPU speed is unknown.

Try `implicit_gravity=True` for deep, slow-moving water. Keep the default
explicit adaptive MUSCL–Hancock method for sharp fronts or fast outlets.
The five cases that used explicit steps throughout took 3–17% longer with
the pressure option enabled.

For an existing model, keep its physical inputs and other default settings.

```python
from floodwarp.model import advance, create_model

model = create_model(**model_inputs, implicit_gravity=True, local_switching=False)
stats = advance(model=model, end_time=end_time)
print(stats["pressure_steps"], stats["steps"], stats["pressure_retries"])
```

Use a fresh model for the explicit comparison and omit both options.

The results below use whole-grid switching. On current dev, enabling
implicit gravity alone selects [local switching](IMPLICIT_DEFAULT.md).

## What changed in the comparison

The baseline is the public `create_overland_solver` factory on
[`cc184a67`](https://github.com/Lincoln-Environmental/floodwarp/commit/cc184a676a05cd1ed27eaaa7dd1e086e8076a715)
before the efficiency work. We omit `solver_method`, `execution_mode`,
timestep options and graph flags. This selects dense adaptive
`fv1_hancock` with contact-HLL. In this repository, explicitly passing
`solver_method="explicit"` selects the **local-inertial** solver.
All three columns below use the full shallow-water equations.

On [`7b7c82ff`](https://github.com/Lincoln-Environmental/floodwarp/commit/7b7c82ff3e4c08b7f6a081f9dd0bcfdbb9f8a8f3)
we run the same factory twice, once unchanged and once adding only
`implicit_gravity=True`. Each solve advances depth and both momentum
components, including momentum advection, through the same physical
duration. States, pressure and fluxes use FP64. All runs keep the
factory's FP32 Manning depth power.

### End-to-end CPU time in seconds

| Case | Original explicit | Current explicit | Semi-implicit | vs original | vs current |
|---|---:|---:|---:|---:|---:|
| Rainfall basin | 4.202 | 4.072 | 1.964 | 2.14× | 2.07× |
| Wave 128 × 64 | 2.143 | 2.125 | 0.597 | 3.59× | 3.56× |
| Wave 256 × 128 | 7.434 | 7.002 | 1.858 | 4.00× | 3.77× |
| Wave 512 × 256 | 30.501 | 32.202 | 8.698 | 3.51× | 3.70× |
| Weak wet-bed front | 0.122 | 0.125 | 0.130 | 0.94× | 0.96× |
| Retained outlet | 0.439 | 0.427 | 0.452 | 0.97× | 0.94× |
| Ritter dry front | 0.807 | 0.728 | 0.852 | 0.95× | 0.85× |
| Stoker shock | 0.577 | 0.573 | 0.655 | 0.88× | 0.88× |
| Thacker shoreline | 0.378 | 0.416 | 0.443 | 0.85× | 0.94× |

These are median wall times for four complete warm runs, including
input generation, construction, initialization, execution, reading
depth and both momentum fields, and the water budget. They exclude
interpreter startup, initial JIT compilation and writing output files.
The speedup columns divide the explicit median by the semi-implicit
median. A ratio below one means the option took longer.

### Synchronized hydraulic loop in seconds

| Case | Original explicit | Current explicit | Semi-implicit | vs original | vs current | Steps | Projected | PCG iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rainfall basin | 4.190 | 4.065 | 1.952 | 2.15× | 2.08× | 590 → 170 | 170 | 0 |
| Wave 128 × 64 | 2.140 | 2.121 | 0.592 | 3.61× | 3.58× | 640 → 63 | 63 | 561 |
| Wave 256 × 128 | 7.425 | 6.996 | 1.852 | 4.01× | 3.78× | 590 → 59 | 59 | 509 |
| Wave 512 × 256 | 30.470 | 32.178 | 8.647 | 3.52× | 3.72× | 588 → 59 | 59 | 457 |
| Weak wet-bed front | 0.116 | 0.122 | 0.123 | 0.94× | 0.99× | 175 → 175 | 0 | 0 |
| Retained outlet | 0.429 | 0.418 | 0.443 | 0.97× | 0.94× | 97 → 97 | 0 | 0 |
| Ritter dry front | 0.802 | 0.722 | 0.846 | 0.95× | 0.85× | 552 → 552 | 0 | 0 |
| Stoker shock | 0.569 | 0.564 | 0.648 | 0.88× | 0.87× | 385 → 385 | 0 | 0 |
| Thacker shoreline | 0.371 | 0.409 | 0.435 | 0.85× | 0.94× | 339 → 339 | 0 | 0 |

The loop includes trial selection, rejected work, linear solves, both
source half steps and accepted water accounting. Each run uses one call
to `run_device_loop`. The projected column counts accepted pressure steps.
Every pressure step passed the independent residual check. The rainfall
run used Chebyshev sweeps, which explains the zero PCG count. A pressure
step may still contain explicit contact-HLL faces.

Each case had one untimed warm-up per configuration. The measurements
reverse the order of the two explicit controls on alternate triples, with
the pressure run in the middle. Both revisions used the same logical CPU
on an AMD EPYC 9V74. The shared host introduced timing noise.
Some independent validation jobs ran on other logical CPUs. The two
explicit controls produced identical depth and momentum digests, steps,
rejection counts and water budgets across all nine cases.

A second rainfall batch used fresh processes, eight timed groups and
balanced ordering. Each method occupied each position twice. End-to-end
medians were 5.085 s for the original explicit default, 5.096 s for the
current default, 3.078 s for the [full V-cycle version](https://github.com/Lincoln-Environmental/floodwarp/commit/e878aa9415210a899805c2b1550b6737af0d233d)
and 2.624 s for the final semi-implicit version. That gives 1.94× versus
the original default and 1.94× versus the current default. Within-group
ratios against the original ranged from 1.84× to 2.09×. Treat 2× as
an approximate result on this case. The largest final depth change
between the V-cycle and the accelerated solve was under 2 × 10⁻¹² m.

[Raw times, controls, field digests and errors](full_swe.json)

## Accuracy

Separate replays recorded cell averages at one quarter, one half,
three quarters and the end of each run. Reporting stops can shorten
a step. For the four pressure cases the original explicit solver ran
again with the same physical domain and finer cells. We average fine
cells back to coarse cells before taking errors over space and time.

| Case | Refinement per axis | Explicit RMS (mm) | Semi-implicit RMS (mm) | Explicit max (mm) | Semi-implicit max (mm) |
|---|---:|---:|---:|---:|---:|
| Rainfall basin | 4× | 0.37616 | 0.38699 | 3.89141 | 3.77771 |
| Wave 128 × 64 | 4× | 0.35649 | 0.25244 | 4.36955 | 2.79681 |
| Wave 256 × 128 | 4× | 0.02374 | 0.00688 | 0.39388 | 0.02571 |
| Wave 512 × 256 | 2× | 0.00525 | 0.00214 | 0.12314 | 0.04243 |

The reference is a numerical estimate. Changing it from 2× to 4× in
both directions shifted the rainfall depths by 0.150 mm RMS. The
0.011 mm gap between the two rainfall RMS errors is smaller than that
sensitivity. On the single uninterrupted rainfall run the semi-implicit
and original explicit final depths differed by 0.191 mm RMS, with a
maximum difference of 2.22 mm. The raw file includes the corresponding
momentum differences in m²/s. All timed runs had nonnegative depths,
finite states and absolute water residuals below 10⁻⁹ m³.

* The three wave basins have 2 m cells, a variable bed, two surface
  modes, 1 m mean depth and Manning n of 0.03. They run for 64 s.
  The 128 × 64 case uses five times the initial displacement of the
  other two. The largest basin doubles both wavelengths relative to
  the middle basin.
* The 160 × 96 rainfall basin has 5 m cells and an initially dry
  perimeter. It runs for 240 s with a 0–160–80–0 mm/h hyetograph,
  a spatial rain multiplier, spatial roughness and exponential
  infiltration. All three modes receive 1,920 m³ of rain.
* Ritter, Stoker and Thacker run for 32 s on 256 × 16 cells. The
  [retained outlet](../fixtures/fv1_retained_outlet_crop_0.4) uses
  the original 100 × 100 terrain, stage faces, roughness and initial
  momentum for 2 s. We keep the current factory defaults for gravity
  and CFL. All four used explicit steps throughout and had identical
  depth and momentum to the original default at every sampled time.

### Why the weak front stays explicit

A wet-bed dam break starts from a depth of 1.08 m on one side and
1 m on the other. The test runs for 20 s with 2 m cells. At
[`f94c09ef`](https://github.com/Lincoln-Environmental/floodwarp/commit/f94c09ef0116e5120254375da93996b25d33cf3d)
the initial 8 cm jump shrank below the original face threshold after
three steps. The solver switched to pressure while a sharp front remained.
The resulting RMS depth error was 4.77 mm against the analytical Stoker
cell averages, versus 2.05 mm for the default.

The current solver also checks changes in surface slope. It reproduced
the default's 2.05 mm error on this test, taking 175 explicit steps.
A second sweep used five rows at six initial jumps from 2 to 25 cm
and three cell widths (2, 1 and 0.5 m). It used explicit steps throughout.
The raw data include errors before and after the check. This heuristic
still needs validation on other flow regimes.

The [pressure tests](../../tests/test_hancock_pressure.py) also move a
transverse momentum pulse 2.5 m in a 0.5 m/s current in both grid
orientations. A local-inertial update would miss this transport. In the
small standing-wave test, depth RMS error divided by initial amplitude
fell from 0.00219 to 0.000564 to 0.000143 on 32, 64 and 128 cells.
Other checks cover still water with a high elevation datum, disconnected
pools, stage knots, pump transfers, a forced linear failure, restart,
per-cell transport receipts and partial multigrid blocks.

## How the step works

After the first source half step, a device kernel checks for fast flow,
open boundaries, exposed sills and strong surface jumps. It keeps the
ordinary Hancock update if any wet cell has |u| + |v| above half the
gravity-wave speed, or if the estimated timestep gain is below four.
On wet three-cell stencils deeper than one sixteenth of the maximum
depth, a surface second difference above 0.05% of maximum depth also
selects explicit integration. At gravity Courant two this corresponds
to a directional depth-change estimate of 0.1% of maximum depth.
The final CFL test still uses the trial fluxes. The pressure path limits
the advective Courant number, bounds the gravity Courant number by two
for accuracy and applies the original gravity CFL at explicit HLL faces.

On smooth interior wet faces the [pressure step](../../src/floodwarp/hancock_pressure.py)
keeps Hancock's advective predictor. It replaces the explicit gravity kick
with a correction at the shared face. Let Δ be an unscaled first difference,
δ the cell depth increment, and b the predicted face discharge including
the old surface gradient and an upwind correction for unresolved jumps.
For cell spacing Δx and step Δt the system is

```text
K = g h_face (Δt / (2 Δx))²
(I − div K Δ) δ = −(Δt / Δx) div b
F = b − (Δx / Δt) K Δδ
```

Here div is the sum of outward face differences. The pressure link K
vanishes at walls, openings, wet/dry interfaces, large bed steps and
surface jumps of at least 5% of the shallower depth. Explicit HLL fluxes
enter the same right-hand side. Corrected discharge F transports both
reconstructed velocity components. The native corrector applies pressure,
bed forces, donor limiting, drag, source terms and the water ledgers.

The [linear solver](../../src/floodwarp/_surface_pressure.py) chooses the
following methods on the device.

* When every diagonal entry is at most 5/3, the Jacobi iteration has
  spectral radius at most 0.4. Fourteen Chebyshev sweeps suffice for
  a relative residual below 10⁻⁹ from a zero start. They require no
  intermediate dot products. The rainfall case used this path on 169
  steps and needed no iteration on one.
* Stronger systems use preconditioned conjugate gradients with a packed
  V-cycle of up to four levels. Each 2 × 2 aggregate gathers crossing
  links and accounts for partial boundary blocks. Symmetric two-thirds
  damped Jacobi sweeps surround the coarse correction. The hierarchy
  refreshes on each trial. These design choices draw on the packed
  DarcyWarp CPU implementation while retaining parallel Warp kernels.
* Both paths recompute the fine-grid residual before acceptance. The
  target is the larger of 10⁻⁹ times the RHS norm and 10⁻¹² m times
  the square root of cell count. The check allows 1% slack in the
  squared norm. A failed solve shrinks the next trial to at most
  half the rejected duration under the default timestep predictor.
  The PCG cap is 200 iterations.

In the 512 × 256 case the pressure arrays occupy 11,509,892 bytes
(87.8 bytes per cell), down from 15,343,748 bytes at `04f1fa73`.
This counts the union of Warp buffer ranges. It excludes allocator
overhead, the base solver and 40 extra control bytes. The matrix product
reuses fine smoothing scratch. Coarse mass comes from aggregate dimensions.

## Configuration and diagnostics

For the whole-grid method in this report, pass `implicit_gravity=True`
and `local_switching=False` to `create_overland_solver` or `create_model`.
Keep the dense compact adaptive Hancock settings, uniform square cells,
one-sided free faces, contact-HLL, FP64 predictor and fluxes, standard
forcing and legacy CFL. The option has its own checkpoint identity.
Hydraulic and transport adjoints are unavailable for this integrator.
Compare `pressure_steps` with `steps` in the loop report. A low share
means little opportunity to recover the cost of screening. The report
also separates PCG iterations, Chebyshev sweeps, pressure retries and
the largest fraction of the residual target used on accepted steps.
Pressure retries also count in `rejected_cfl_trials`.

### Separate option for sparse problems

Use `execution_mode="tiles"` with explicit Hancock when most of the
raster stays dry. The following runs change the scheduling option on
`f94c09ef`. The explicit code is unchanged since that revision. Each
case uses four warm pairs in alternating order with the factory
timestep cap on both sides. The complete checkpoint arrays,
control values and predictor fallback flags matched exactly.

| Case | Steps | Original default (s) | Current tiles (s) | Speedup |
|---|---:|---:|---:|---:|
| Localized rain | 59 | 2.492 | 0.212 | 11.78× |
| Broader rain patch | 59 | 2.675 | 0.638 | 4.19× |
| Narrow channel | 17 | 1.498 | 0.134 | 11.16× |
| Uniform rain | 14 | 0.219 | 0.279 | 0.79× |
| Wet floodplain | 20 | 1.363 | 1.395 | 0.98× |

The tile scheduler already existed on dev. These gains combine switching
schedules with the new optimizations. With tiles on both revisions, the
[matched-schedule study](REPORT.md#hancock-hydraulics-with-matched-schedules)
measured 2.83× for localized rain, 1.51× for a broader rain patch and
1.93× for the narrow channel. Dense rain can be slower with tiles.
The uniform-rain test above is a channel and floodplain, a different
physical case from the rainfall basin.

## Reproduce on CPU or GPU

The [comparison runner](../warp_default.py) times the installed version
with default Hancock and whole-grid implicit gravity. From the repository root with
the dev wheel installed, run the following commands. Substitute
`--device cuda:0` on a CUDA machine.

```sh
python -m validation.warp_default --device cpu --case rain --case basin --case strong --refine 4
python -m validation.warp_default --device cpu --case large --refine 2
python -m validation.warp_default --device cpu --case ritter --case stoker --case thacker --case weak --case outlet
python -m pytest -q tests/test_hancock_pressure.py
```

Without refinement, the error column measures agreement with the
same-grid explicit solution. To use the historical control, import
`simulate` from the same runner with the original version of FloodWarp
installed in a second environment. Call `simulate(case, device="cpu")`
for timing and `simulate(case, device="cpu", samples=4, refine=4)`
for a four-times-finer reference. For the separate tile controls use
`validation.warp_efficiency.hydraulic` with `schedule="default"` on
the original and `schedule="tiles"` on dev.

The two pressure solvers share the Warp implementation on CPU and
CUDA. On supporting CUDA runtimes the outer loop, method selection and
PCG iteration use conditional graphs. The uncaptured path can synchronize
for each condition. There was no GPU available for this study. Warp 1.17
and CUDA 12.9 compiled 76 selected forward entry points per target for
SM 80 and SM 89 with zero reported spill loads or stores. See
[compiler counts](cuda.json). The CUDA parity and replay test needs
hardware. Neither GPU throughput nor GPU numerical parity has been measured.
