# Resident Rust CPU hydraulics

For method selection, matched throughput and accuracy limits, see the
[four-thread results and capability table](rust_cpu_results.md).

The [wheel workflow](https://github.com/pdurney93/Gpu-execution/actions/workflows/surface-cpu.yml)
can also build a CPU release for Linux x86-64, Linux ARM64, Windows x64
and Apple Silicon. Download the appropriate artifact, extract it, then
install the wheel in a clean Python environment with
`python -m pip install path/to/file.whl`. The tested Linux x86-64
artifact needs glibc 2.35 or newer. On older distributions build locally.

Use stable Rust and a system linker to build the CPU wheel. Use the same
Python 3.14 environment for both packages. A prebuilt CPU wheel needs
neither Rust nor a GPU driver at runtime.

```sh
GPU_EXECUTION_NATIVE_WHEEL=cpu python -m pip install ../Gpu-execution
python -m pip install '.[test]'
FLOODWARP_RUST_CPU=1 python -m pytest tests/test_rust_hancock.py
```

```python
from floodwarp.model import advance, create_model, diagnostics

model = create_model(terrain=terrain, device="rust:cpu", threads=4,
                     execution_mode="auto", timestep_predictor="damped",
                     rainfall=1.e-5, explicit_maximum_dt=1.)
with model.solver as solver:
    print(solver.prepare())
    print(advance(model=model, end_time=60.))
    print(diagnostics(model=model), solver.execution_diagnostics())
```

The same device works with `create_overland_solver`. Select one thread for
qualification. The default is four per worker. Close workers promptly when
using several models. The CPU wheel and direct Vulkan wheel are different
builds of the same package. Use separate environments for these wheels or
point SURFACE_CPU_BIN at a locked release build in a source installation.

Structured explicit Hancock uses FP64 state, contact HLL, adaptive, MC or
minmod slopes, one-sided free outflow, velocity-extrapolated stage curves,
spatial Manning, rainfall, exponential losses and the standard donor and
CFL gates. Explicit alternatives include `flux_scheme="low_froude_hll"`,
`free_boundary_reconstruction="constant"` and `stage_boundary_momentum`
set to `"discharge_extrapolation"` or `"characteristic"`. Characteristic
data alone cannot prescribe a supercritical inflow or inundate dry land.
The worker rejects these states. Use one-sided contact HLL with gravity. Uniform and graded spacing are supported. Use dense or compact
to pin the schedule. Auto chooses between these schedules at trial boundaries.
The work counters include rejected trials. Use capture_device_state and
restore_device_state for a resident checkpoint or save_checkpoint and
load_checkpoint for an external restart. Restore after an interval error.
Accepted-clock replay, gauges and control rebinding use the shared resident
trajectory interface. Set `routed_contact_infiltration=True` to carry
unmet constant sink demand to the second source half-step. This rule
leaves exponential infiltration unchanged.

### Structures and pumps

Supply standard Hancock `structures` at model creation. The Rust forward
worker supports circular and rectangular culverts, bridges, sharp and
broad-crested weirs, one-way links, maximum discharge caps and pumps.
It evaluates the shared donor and receiver limits after the accepted
surface update. Pump options include fixed capacity, head-flow curves,
screw pumps, internal lifts and external outlets. Change enabled states
between intervals with `solver.set_pump_enabled(enabled={"lift": False})`
for a pump named lift. Transfer volumes are available through
`solver.get_structure_diagnostics()`. The water ledger lists external
pumping under `pump_outflow`. Internal transfers do not cross surface
faces. Compact runs keep endpoint cells and their neighbours eligible.
Checkpoints retain cumulative transfers, pump hysteresis and switch state.

Dense fixed-clock actions support passive structures. Observe
`structure_volume` and `structure_discharge` by zero-based link index.
These report the signed volume and discharge of the last accepted step.
Use the `structure_` prefix on width, height, invert_a, invert_b, crest,
manning, length, entrance, exit_loss, weir_factor, crest_length and
capacity. Each field contains one value per link. Circular pipes use
width for diameter, bridges use invert_a for both ends and weirs use
crest for both sills. Use `op.replay(controls=...)` for absolute changes.
The worker reorders shared sills on each geometry change. The tangent
and transpose condition on the accepted incidence order and binding
limits. Pumps remain forward only.

Set `track_hazard=True` when constructing a structured model to record
two additional endpoint maxima. `solver.get_hazard()` returns
`maximum_speed` in m/s and `maximum_unit_discharge` in m²/s. The second
field is the maximum of instantaneous depth times speed. The worker
samples the initial state and each accepted wet endpoint above the model
dry threshold. It excludes rejected trials and predicted midpoints. Use
the same diagnostic option to reload a file checkpoint.

## Fixed-clock derivatives

For dense structured runs, request linearization when first preparing the
worker. The automatic layout uses dense execution when recording
derivatives. Pass FloodWarp Observation rows and use the accepted
trajectory directly.

```python
with solver.record_trajectory(rows, linearize=True, checkpoint_budget=3) as op:
    predicted = op.predictions
    tangent = op.jvp(direction)
    gradients = op.vjp(seed, fields=direction)
```

The native tangent and reverse actions hold the timestep schedule and
hydraulic branch decisions fixed. They cover initial state, bed heights, roughness,
spatial rainfall multipliers, rain and stage series and exponential
losses. The checkpoint budget controls reverse replay. Large explicit
reverse passes use the same worker pool as the forward solve. They
accumulate overlapping contributions in a fixed order. Direction uploads
send only selected planes. On a derivative plan, `op.replay(controls={"bed": z})`
tests a new bed at fixed depth and momentum. The caller’s bed and water
state are restored after replay.

With implicit gravity, replay differentiates the accepted links, both
sides of the pressure equation, velocity and hydrostatic corrections.
When the explicit band is active it also differentiates all ten substeps
and their time-averaged fluxes. On a local quadtree, derivatives require
a fixed single-rate method. A fixed-clock derivative does not account for
changes in step length, active branches or threshold crossings.

### Memory for long structured clocks

On a dense explicit trajectory without structures, a CPU worker can
retain accepted inputs across multiple saved observation times.
Set `SURFACE_CPU_TAPE_MIB` to reserve an optional budget, with
`SURFACE_CPU_TAPE_STRIDE` set to the spacing in accepted steps.
The default extra memory is zero and default spacing is one. Per-worker
allocation excludes public checkpoints and derivative scratch from this
budget. Binomial replay covers the gaps. The checkpoint identity and
the entire requested clock prefix must match before a frame can be
reused. The native solver reconstructs each required stencil at least once.

The [reduced channel](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/weekly-actions.json)
has 192 cells. Four EPYC 9V45 threads with 640 MiB retained all 60,480
weekly-run inputs. Recording the six weeks took 0.960 s and reverse
took 2.964 s. With 64 MiB and stride ten those times were 0.775 and
6.387 s. All 192 Manning gradients were identical and the transpose
discrepancy was 7.65e-14 or smaller. Compare the
[GTX 1050 control and branch-tie limitations](../benchmarks/weekly_gtx1050.md).
Do not extrapolate this result to the 304,552-cell mesh.

```sh
SURFACE_CPU_TAPE_MIB=64 SURFACE_CPU_TAPE_STRIDE=10 python -c 'from benchmarks.hancock_month import history
print(history("rust:cpu", days=42, weekly=True, budget=6)[0])'
```

On the [Orton 24-step trajectory](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/series-tape.json)
the extra memory did not reduce combined evaluation time. Eight
ordinary checkpoints used 1.85 GB overall and took 0.839 s forward
plus 7.034 s reverse. Two roots and 1,100 MiB of retained inputs
used 2.50 GB and took 1.165 plus 6.850 s. Two roots and 275 MiB
at spacing four used 1.64 GB and took 0.818 plus 7.712 s.

### Single-rate local trajectories

Use the same Observation type with a single-rate explicit or semi-implicit
Rust local solver. The trajectory creates a separate resident worker from the current
state. It leaves the live solver and its face ledger unchanged. A record
uses one fixed set of source rates and boundary types. Observation times
are absolute and after the current time.

```python
from floodwarp.hydraulic_adjoint import Observation

rows = [Observation(solver.time + 1., [0, 1], "stage"),
        Observation(solver.time + 2., [4], "volume")]
with solver.record_trajectory(rows, checkpoint_budget=3) as op:
    print(op.predictions)
    gradient = op.vjp([1., -1., 0.5], fields=["manning", "boundary"])
    response = op.jvp({"manning": gradient["manning"]})
```

For pressure derivatives, set `implicit_gravity=True` and pass the
usual `pressure_mask` to `create_local_solver`. Both diagonal and packed
preconditioners work. The operator differentiates the accepted
provisional flux, pressure load, conductance and corrected flux. The
same packed matrix and verified residual are used for the tangent and
transpose. Solver counts in derivative reports include primal replay.
Leave automatic switching and local subcycling off when recording.
The pressure variant of the river check uses eight one-second windows.
Run `python -m benchmarks.rust_local_actions --integration single-packed`.

Requesting only a subset of gradients also reduces transfer size on
current CPU workers. When normal-depth outlets depend on Manning n,
asking for n also retrieves the exterior gradient to apply the rating
chain rule. The 304,552-cell example reads 2.45 MB. During
`linearized_trial`, the forward operation saves intermediate states for
the first matching reverse request. The checkpoint budget includes the root.
Changing a control, omitting a plane or requesting another budget invalidates
that reuse. See the [paired pressure timings](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/signed-roots.json).

The [river pressure record](../benchmarks/rust_projected.json) used
26,516 pressure rows, 512 depth and momentum gauges, and all normal
outlets. On EPYC 9V45 the original full-face schedule took 157 ms in the
eight-step forward loop, 504 ms for the tangent and 605 ms for the
reverse. The transpose discrepancy was 1.36e-13. The explicit record in
that file sampled every half second and covers four seconds.

The [paired comparison](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/packed-river.json)
on a separate EPYC 9V45 compared full and compact pressure support.
Over 900 seconds at baseflow with 45 output times, the hydraulic loop
fell from 10.06 to 2.87 s. Both used 495 accepted steps, five retries,
451 solves and 3,608 PCG iterations. The compact run processed 15.26
million cells and 27.59 million faces. A separate eight-step pressure
record with a Manning direction took 216 ms for the tangent and 341 ms
for the reverse, down from 563 and 700 ms on full support.

The [river action check](../benchmarks/rust_local_actions.json) samples
depth and x momentum at 512 wet cells and signed outlet volumes at
eight times on the 304,552-leaf mesh. Run it with
`python -m benchmarks.rust_local_actions`. The first installed release
used four checkpoints. On EPYC 9V45, recording eight accepted steps took
138 ms inside the worker, tangent evaluation took 503 ms end to end and
reverse took 935 ms including 18 step evaluations. The reverse workspace
used 168 MB in addition to the model. The two projections of Manning and
inlet sensitivities agreed to 4.45e-16. This checks the derivative on a
short baseflow window. It does not measure inundation extent sensitivity.

The [packed CPU comparison](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/packed-actions.json)
on Xeon 6975P-C reduced recording from 166 to 27 ms in the worker,
tangent time from 604 to 143 ms and reverse from 790 to 429 ms.
The same input checksum, output times and gauge count appear in the
[GTX 1050 release study](../benchmarks/leaf_adjoint_gtx1050.json).
The retained Vulkan run took 69 ms for its forward loop and 128 and
265 ms for the two public actions. These are different hosts and
storage policies. The seeded prediction differed by less than 2e-14
and the directional projection by less than 3e-15. Compare worker
allocations only where the totals include the same arrays.

With [active checkpoints and the signed interior flux transpose](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/compression-history.json)
on EPYC 9V74, the same explicit river reverse took 206 ms, down from
446 ms in a paired run. The tangent took 184 ms. The reverse used 18
hydraulic step evaluations and 148 MB of action storage. The two
directional projections agreed to 2.23e-16.

The [spatial river fit](../benchmarks/rust_river_fit.json) uses
51 log Manning nodes, 200 m apart along the x axis. Run
`python -m benchmarks.rust_river_fit --optimizer scipy`. The benchmark
uses the synthetic floodplain's initial flow and roughness, with a
known perturbation over cells initially deeper than 1 cm. Eight
observations in four seconds cover 512 training and 256 withheld sites.
The synthetic targets contain no noise. With 14 evaluations on EPYC 7763,
the fit took 8.15 s. Mean forward and reverse times were 47.61 and
528.96 ms. The withheld depth RMS fell from 0.2212 mm to 0.000093 mm
and withheld x momentum RMS from 0.001147 to 0.00000302 m²/s.
The log parameter RMS fell from 0.0926 to 0.000557. The driver stopped
at the 12-update limit. These results check the implementation on the
same grid and clock that generated the observations. They do not
establish field identifiability over a flood event.

Fields include q by component, depth, hu, hv, bed, stage, rain,
infiltration, boundary_inflow, boundary_outflow and signed volume.
The four cumulative cell ledgers and the volume since recording began
are in m³. Supply one control per cell for bed, manning, rain and infil,
or an (n, 3) initial q array. Use `op.boundary` for the exterior control
vector in west, east, south, north order. Stage faces use metres,
inflow faces use m³/s per face and normal-depth outlets use friction
slope. Changing Manning also changes the normal-depth rating at constant
slope. Wall and free-outflow faces have zero boundary sensitivity.

`op.replay(controls=...)` accepts replacement fields. Use
`with op.linearized_trial(controls) as trial` for a derivative at a new
point on the same clock. Inadmissible steps raise an error. Checkpoint
budgets include the root. Additional slots store three FP64 values per
cell. Sparse checkpoints store only nonzero states with their indices.
Binomial replay reconstructs the rest of the stencil.
Differentiation follows the accepted limiter, dry and donor branches.
It excludes changes of boundary type and derivatives of timestep
choices. A new record is needed when forcing changes between windows.
Run `python -m benchmarks.rust_local_actions` with the prepared river
mesh to check the transpose with depth, momentum and outlet volumes.

## Semi-implicit gravity

Set `implicit_gravity=True` for the experimental full-SWE projection on a
uniform square grid. FloodWarp's exposure and Froude tests still select
explicit steps in unsuitable conditions. Set `local_switching=False` to
disable the local explicit band. The default `pressure_layout="auto"` packs
the pressure graph for sparse water. Pin `"packed"` or `"dense"` to compare.
Choose `pressure_solver="pcg"` for diagonally preconditioned CG or
`"chebyshev"` for the production bounded spectral ranges with CG outside
those ranges. Check pressure_steps, local_steps, pressure_retries and
pressure_residual_fraction on the returned interval.

After a projected final step, pressure_system, pressure_jvp and pressure_vjp
expose the accepted symmetric system and its linearized solves. These
derivatives hold the graph and timestep fixed. Rebinding or restoring
invalidates the graph. Preparation and pressure solve timings in
execution_diagnostics are included in the whole hydraulic interval.

Run the existing lake, Ritter, Stoker, Thacker, weak shock and wetting
benchmarks with `python -m validation.rust_cpu`. The runner reports
cell-average analytical errors separately from backend differences.
Use `python -m validation.rust_cpu --implicit basin weak` for pressure
comparisons on the same initial conditions.

Run the matched peak window with the [verified release inputs](../examples/orton_bradley/README.md)
and rasterio. Each duration starts from the original dry terrain.

```sh
python -m examples.orton_bradley.rust_cpu orton_bradley_v0.1.0 cpu-results --qualify
```

## Refined meshes

Use `create_local_solver(grid, device="rust:cpu", threads=4)` for single-rate
explicit Hancock on a rectilinear grid, block mesh or quadtree. The
existing set_boundary_inflow and set_boundary_normal_depth methods use
the signed local face order. Pass `sparse=True` to run_device_loop between
storms. The worker covers all wet and forced cells and their receiving
neighbours. It expands the list before the next trial if water enters a new
cell. Use get_interval_face_volumes for the last interval, or the standard
step_with_receipt for coupling one accepted water step.

Use `solver.run_gauges(times=[60., 120.], gauges=[("depth", [10, 12]),
("volume", [7])])` for sparse local observations under the current
forcing. Times are absolute and strictly increasing. The result contains
one row per window under `gauges`. Volumes start at the beginning of
the request, while the four cell ledgers remain cumulative across calls.
The worker sends one final state. All windows share the step limit. A
failed hydraulic window restores the starting state and previous ledger.
With `leaf_undo` support the same guarantee applies to ordinary
device-loop intervals. Changes to the public host state are detected
before reuse. Restoring the previous accepted water state does not
replace the caller's forcing for the next interval.

On the [900 s channel](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/transactions.json),
a four-thread Xeon 6975P-C returned 767.48 MB for 45 full output windows.
Taking 128 samples each window and returning the final state once used
17.11 MB. Wall time fell from 3.48 to 2.45 s. Both schedules agreed on
the full final state, totals and samples. After a deliberate failure
and retry, the last interval volumes matched the uninterrupted run.

The local solver mirrors accepted cell state and cumulative quantities
to FloodWarp at the end of each interval so existing checkpoint and
transport workflows can use them. The loop_seconds field excludes this
transfer. The returned interval_seconds includes input binding, backup
and host synchronization. Use `implicit_gravity=True` and `pressure_mask=mask` for selected pressure
rows. The default packed preconditioner uses FloodWarp's static aggregates
and a native symmetric V-cycle. Set `pressure_preconditioner="diagonal"`
for Jacobi PCG. The worker verifies the true residual in volume units.

A boolean `subcycle_mask` selects fast cells. The pressure mask must lie
inside this region. Fast steps own crossing faces. Each slow donor has a
volume budget that includes its outer faces, and a rejected outer step
restores the complete fast state. The interval face volumes include
accepted fast contributions. The one-step transport receipt uses the
synchronised single-rate update as in Warp.

With `auto_switch=True` and gravity enabled the prepared model can return
to compact explicit updates. FloodWarp's thresholds apply to the wet and
forced stencil including two neighbour rings. The interval report lists
switches, substeps, pressure work and residuals. The separate `sparse`
flag is available for manually selected single-rate explicit and Rust CPU
pressure runs. For sparse pressure, pass `sparse=True` to run_gauges or
run_device_loop. The CPU worker includes every packed pressure row and
all incident faces, even on dry ground. With a large pressure mask this
can require the full mesh. Automatic switching keeps its usual occupancy
thresholds. A fixed single-rate pressure trajectory uses compact support
automatically.

Run the full 15-minute base case and the shortened flood and recession
with the prepared six-week inputs. The separate weekly command compares
six weeks on the reduced uniform channel.

```sh
python -m pip install '.[grid]'
python -m benchmarks.rust_cpu base
python -m benchmarks.rust_cpu switching
python -m benchmarks.rust_cpu switching --method auto --compare
python -m benchmarks.rust_cpu weekly
```

[Installed release results](../benchmarks/rust_explicit.json) include the
eight-phase, one-hour forcing sequence on 304,552 cells and the separate
reduced six-week channel. The first 900 s on the full mesh produced the
same conservative state as Warp. The dry channel phases used compact
lists and rainfall reactivated the entire floodplain.

## Spatial inverse example

Use the same Orton Bradley release inputs and rasterio as above. Install
Model Optimizers for the default driver or explicitly select the standalone
SciPy L-BFGS-B driver with the shared adjoint callback.

```sh
python -m examples.orton_bradley.rust_calibration orton_bradley_v0.1.0 --optimizer scipy
```

The model runs with four worker threads. This conditional inverse problem
fixes the state after 30 s and fits log multipliers for Manning roughness
and initial infiltration capacity over the next 0.68 s. The observations
are synthetic. The reported withheld errors use separate spatial blocks.
The output separates parameter binding, forward and reverse actions,
gradient projection and optimisation time. Use `--windows 6 --iterations 6`
to fit the series at 0.68 s intervals through 34.08 s. The two saved
roots split the series. Each native reverse injects its observations at
the corresponding accepted times. Reported component errors combine
all observation times, with the same spatial holdout at every time.

Use `--checkpoints 8` to allow more saved states. The
[paired six-output comparison](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/series.json)
also seeds face discharge and integrated coastal volumes. On a Xeon
6975P-C with four logical CPUs the reverse time fell from 23.61 to
19.64 s with eight slots. The number of recomputed steps fell from 156
to 42. The larger budget allowed six roots and two replay slots.
Tracked array payload during the pullback rose from 1.36 to 1.85 GB,
including resident snapshots. This excludes allocator overhead, host
arrays and the Python process. The 93,816 samples and all five gradient
fields matched exactly at both budgets.

A separate [pressure inversion](../benchmarks/rust_pressure_fit.json) uses
the shared 48 × 24 smooth pool benchmark. Run
`python -m benchmarks.rust_inverse --optimizer scipy`. Each evaluation
uses a fixed schedule of 12 pressure steps and fits 30 parameters for
Manning and infiltration. The last time and 24 sites are held out. On a
Xeon 8573C the 23 evaluations averaged 4.39 ms forward and 53.20 ms
reverse. The fit took 1.39 s with four threads. It stopped at the limit of
20 iterations. Held depth RMS fell from 2.09 to 0.23 micrometres.

For a [fixed-clock comparison](../benchmarks/rust_pressure_fixed.json),
add `--fixed-clock`. Three updates used five evaluations with four
threads on EPYC 9V74. The resulting parameters matched adaptive recording
exactly and differed by at most 6.91e-12 from the corresponding
[GTX 1050 run](../benchmarks/pressure_fixed_gtx1050.json). Held depth
RMS reached 1.372 micrometres. Median forward and reverse times were
4.43 and 40.03 ms for Rust versus 26.03 and 22.39 ms for Vulkan.
One CPU root required 78 replay steps per evaluation. Vulkan retained
its tape. Compare the physical parameters because the SciPy driver
reports half the penalised sum of squares. GPU fit totals include
cooling waits and use a different driver.

A subsequent [source transpose comparison](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/inner.json)
reduced reverse time from 20.79 to 15.55 s at eight slots on a Xeon
6973P-C. The worker contracts the nonlinear second source step before
scattering the three state sensitivities to faces and bed terms. Relative
gradient norm differences stayed below 6.01e-16 on all five fields.

The [six-output fit](../examples/orton_bradley/rust_series.json) held out
1,024 gauges in whole spatial blocks. On EPYC 7763 each of the nine
evaluations averaged 0.161 s binding, 1.632 s forward, 34.571 s reverse
and 0.017 s projection. Two trajectory roots required 156 hydraulic
replays for the 24-step clock. The six-iteration run took 327.66 s for
optimisation and 338.55 s including preparation, targets and spin-up.
The separate tangent and transpose check agreed to 5e-22. Withheld
depth RMS across the six times fell from 1.44e-6 m to 2.23e-7 m.
The optimiser reached its iteration limit. The synthetic signals are
small and the initial state is shared. Do not infer field accuracy.

The [uniform slope transpose](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/transpose.json)
cut reverse time for 24 steps with eight slots from 14.55 to 11.59 s
on a Xeon 6975P-C. The two-slot run took 14.53 s with identical gradients.
All 93,816 forward samples matched exactly. Relative gradient errors
against the full local Jacobians were at most 7.13e-15.

### Wet initial conditions

The [wet conditional fit](../examples/orton_bradley/rust_wet_fit.json)
starts after 180 s of the storm with a 45 ms cap. The spin-up took
151.14 s on four EPYC 7763 threads. Four outputs at 175 ms intervals
provided training data at 4,096 sites and independent checks at 1,024.
Changing Manning shifted a separately adapted step by up to 35 ns.
We recorded the target clock once, then used `linearized_trial` for
all 14 evaluations, retaining exact schedule and CFL checks. The
19 accepted steps required 35 replay steps with eight checkpoints.

| Binding s | Forward s | Reverse s | Gradient projection s | Fit s | Fit with preparation and spin-up s |
|---:|---:|---:|---:|---:|---:|
| 0.197 | 1.153 | 8.992 | 0.016 | 145.93 | 299.39 |

The first four columns are means. The separate short tangent and
transpose check matched to 2.1e-20. At the 12-iteration limit,
held-out depth RMS fell from 6.74 to 0.85 micrometres. Log Manning
RMS against the synthetic truth fell from 0.102 to 0.023. Log initial
capacity excess RMS barely changed, from 0.176 to 0.169. A good match
to this short record does not identify both distributed fields.
The derivative holds the spin-up state fixed. Run the following
command to reproduce both the independent gradient check and the fit.

```sh
python -m examples.orton_bradley.rust_calibration orton_bradley_v0.1.0 --optimizer scipy --wet --windows 4 --checkpoints 8
```

## Regional calibration on the refined river

The [paired CPU runs](../benchmarks/rust_regional.json) used 51 longitudinal
log-Manning coefficients, 512 training sites, 256 withheld sites and
four checkpoints. The EPYC 9V45 exposed four hardware threads. All three
fits evaluated the same native analytic objective contract 14 times
and stopped at the 12-update limit. Forward and reverse times are means
per evaluation. Fit time includes binding, projection and optimisation.

| Method | Conditional duration | Forward ms | Reverse ms | Fit s | Withheld depth RMS before → after, mm |
|---|---:|---:|---:|---:|---:|
| Explicit | 4 s | 26.38 | 135.69 | 2.33 | 0.22118 → 0.000093 |
| Pressure, V-cycle PCG | 2.48 s | 36.17 | 146.28 | 2.78 | 0.13842 → 0.000085 |
| Pressure, diagonal PCG | 2.48 s | 30.31 | 121.44 | 2.19 | 0.13842 → 0.000085 |

Compare the [explicit](../benchmarks/leaf_river_fit_gtx1050.json) and
[pressure](../benchmarks/leaf_pressure_fit_gtx1050.json) GTX 1050 Vulkan
fits with the same input hash, sites, observation times, truth and prior.
Active optimisation took 4.04 and 2.87 s on the GPU, excluding cooling.
CPU used SciPy L-BFGS-B and the GPU used Model Optimizers. Estimates
differed by at most 3.17e-14 and 2.23e-14 respectively. Objective histories
agreed within 8.01e-11 after applying the half-sum convention. Optimiser,
hardware and checkpoint policy differ. Compare like hydraulic methods
only. Neither elapsed time nor the synthetic fit establishes field
identifiability or performance for an entire storm.

Run `python -m benchmarks.rust_river_fit --optimizer scipy` and repeat with
`--integration single-packed` or `--integration single-diagonal`. Extend
the clock with `--repeats` or adjust the checkpoint budget with
`--checkpoints`. For a later Orton start, add
`--wet --windows 4 --checkpoints 8` to the CPU spatial calibration
command. This selects a 180 s spin-up at a 45 ms cap and a fixed
175 ms sampling interval.

The [39.68 s record](../benchmarks/rust_longitudinal.json) repeats
the prescribed four-window sampling pattern 16 times on the same river.
The Xeon 6975P-C used four threads, 64 accepted single-rate diagonal
pressure steps, nine checkpoints and 129 reconstructed steps per reverse.
A forward evaluation averaged 0.358 s and a reverse 1.897 s. The fit
took 33.89 s and the complete experiment took 42.50 s. At the 12-iteration
limit, the returned solution reduced held-out depth RMS from 0.730 to
0.000438 mm. The tangent and reverse products differed by 2.7e-13
relative. The data are synthetic. The independent Orton adaptive-clock
test later in that job failed its schedule equality check.

### Matching the physical GPU pressure fits

These tests fit 51 longitudinal log-Manning factors on 304,552 cells.
Both workers used single-rate diagonal pressure and the same observation
times, training and held-out indices, hydraulic inputs and synthetic
truth. Each 12-iteration run stopped at the iteration limit. Times
include the observation and optimisation work within the fit. The GPU
fit times exclude waits for cooling, 288 s and 634 s respectively.
Storage is the action workspace from reverse diagnostics, excluding
the model and the operating system.

| Steps and worker | Mean forward s | Mean reverse s | Fit s | MB | Reconstructed steps per reverse |
|---|---:|---:|---:|---:|---:|
| [32 CPU, four checkpoints](../benchmarks/rust_32_fit.json) | 0.211 | 1.204 | 19.89 | 151 | 78 |
| [32 GTX 1050 Vulkan](../benchmarks/leaf_32_fit_gtx1050.json) | 0.267 | 0.560 | 11.63 | 758 | 32 |
| [64 CPU, nine checkpoints](../benchmarks/rust_longitudinal.json) | 0.358 | 1.897 | 33.89 | 154 | 129 |
| [64 GTX 1050 Vulkan](../benchmarks/leaf_64_fit_gtx1050.json) | 0.511 | 0.956 | 22.39 | 1,035 | 64 |

The 32-step comparison uses EPYC 9V74. The maximum absolute difference
in fitted parameters was 1.19e-14. Across 14 evaluations, comparing
the CPU objective with half the sum of the GPU data and prior terms
gave a maximum difference of 9.32e-10. At 64 steps, both runs needed
15 evaluations and agreed on fitted log multipliers to 5.03e-15.
Vulkan retained all forward states. The Rust checkpoints also store
forward states, with sparse storage on the wet reach and additional
reconstruction between checkpoints. Repeat the 32-step CPU comparison
using the following command.

```sh
python -m benchmarks.rust_river_fit --optimizer scipy --integration single-diagonal --repeats 8 --checkpoints 4
```

On the [same EPYC 7763](../benchmarks/river_inner_cpu.json),
increasing the 32-step example's checkpoint budget from 4 to 32 kept
the mean forward time at 0.21 s. The reverse reconstructed 32 instead
of 78 steps and its PCG work fell from 660 to 384 iterations. Mean
reverse time fell from 1.271 to 0.988 s. Total fit time fell from 20.82
to 16.86 s. Action storage rose from 150.73 to 165.41 MB. The objective
history and estimates were identical. Increasing the budget was
inexpensive here because most of the plain stayed dry. Measure again
under widespread rain before allocating the same number of checkpoints.

## CPU qualification results

The [full-grid calibration](../examples/orton_bradley/rust_spatial.json)
used the SciPy driver. Fourteen evaluations averaged 0.421 s forward and
3.330 s reverse. The fit took 56.92 s, or 70.58 s with model construction,
preparation, spin-up and targets. It reached the 12-iteration limit.
Withheld depth RMS fell from 3.70e-7 m to 4.10e-8 m. The short synthetic
window tests computation and gradient transport. It cannot establish
field identifiability.

The [600 s Orton run](../examples/orton_bradley/rust_extended.json)
took 353.74 s on a Xeon Platinum 8573C with four logical processors.
The first 180 s took 57.66 s. The number of accepted steps per minute
grew from 236 to 774 as the flood developed. Never extrapolate the
dry start at a constant simulated-time rate.

The [30-minute Orton replay](../examples/orton_bradley/rust_coast.json)
ran on a Xeon Platinum 8370C with four logical processors. The loop took
815.45 s for 19,608 accepted steps and one rejection. Every minute the
212 coastal face integrals agreed with net boundary exchange. The highest
one-minute mean was 17.775 m³/s over minutes 23 to 24. Peak depth reached
3.442 m and 14,049 cells reached 10 cm. The final budget in m³ was
267,798.83 rain less 82,877.38 infiltration and 14,491.18 discharge,
leaving 170,430.27 stored. The largest absolute residual was 6.99e-10 m³.
Saving the 246 MB checkpoint at minute 29 cost 2.21 s. Loading took 0.88 s
plus 0.68 s to prepare a new worker. The last minute reproduced all 27
arrays exactly. Run `python -m examples.orton_bradley.rust_coast DIRECTORY`
with the extracted v0.1.0 directory.

The [refined automatic run](../benchmarks/rust_automatic.json) on the
same machine used 5,378 outer steps, 1,067 fast substeps and 1,011
pressure solves. The complete hydraulic loop took 57.50 s, including
5.92 s in pressure preparation and 6.06 s solving. At baseflow the Rust
loop took 4.54 s versus 9.11 s for Warp CPU, with identical conservative
fields. The full explicit hour was measured on a different runner.
After the hour, switching changed total stored volume by 22.76 m³ out of
233,274 m³ relative to explicit stepping. The two accepted clocks differ.
The final automatic ledger residual was 1.20e-7 m³. Use
`python -m benchmarks.rust_cpu rank` to compare the methods on a common
state at the onset of the storm.

## Optional refined schedules

The default
`subcycle_predictor="cell"` uses the original fast-cell proposal. With a
subcycle mask, `"face"` uses 95% of the previous accepted face bound
when that bound is tighter. A clipped final step never becomes the
prediction. The saved limit rolls back with the fast cells and resets
at every output. Both modes check all face and interface limits.

The default `cpu_policy="hydraulic"` preserves the production switch.
For automatic pressure models only, `cpu_policy="measured"` keeps compact
execution below the two-ring threshold. Above it, the worker samples
two accepted steps for each available method. These include single-rate
pressure, explicit and the two subcycled variants when prepared. The
explicit sample uses compact storage when both cells and faces cover
less than 80% of the graph. Trial work, rejected steps, pressure solves
and list rebuilding all count towards elapsed time per simulated second.
A method must improve measured cost by 12% to displace the incumbent.
The worker samples again after 192 accepted steps or a 50% increase
in cost over a 12-step block. Every sample advances the same state.

Timing-dependent decisions can change the accepted clock. Use hydraulic
selection or a pinned method for reproducible replay. See the interval
report's `schedules` for actual transitions. The controls are also
available through `solver.configure_cpu_schedule` before preparation.

With the same `subcycle_mask` as the Warp or Vulkan model, set `maximum_substep=.25` in `create_local_solver`
or call `solver.configure_cpu_schedule(maximum_substep=.25)` before
preparation to limit channel steps to 250 ms. Pass all requested
schedule options together. The default is no additional limit.
This cap leaves the outer clock and CFL checks in force. It only applies
during subcycling, so select a fixed two-rate mode for a refinement
study. Reapply it when rebuilding the model from a state checkpoint.

For implicit local subcycling, `warm_pressure=True` tries the previous
inner depth increment scaled by the timestep ratio. Each outer trial
starts from zero. The worker assembles the new system first and keeps
the guess only when it at least halves the residual norm. The convergence
criterion and independent residual check stay unchanged. On the
[crest and recession comparison](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/inner.json)
the multigrid pressure solve took 1.82 s cold and 1.74 s warm.
Diagonal preconditioning was faster at 0.68 s cold and 0.72 s warm.
Total run times on the Xeon 6973P-C were 9.53, 9.17, 8.04 and 8.23 s,
respectively. The largest change in depth from warm starts was
2.04e-11 m. Cold starts remain the default.

Run `python -m benchmarks.rust_cpu policies` to compare seven choices on
the [60 s GPU diagnostic](../benchmarks/leaf_gtx1050.md). Run
`python -m benchmarks.rust_cpu restart --hours 6` for the original forcing
from time zero, hourly checkpoints and a separate worker replaying the
last 15-minute interval. The example writes only to a temporary directory.


### One hour with 20-second gauges

Run `python -m benchmarks.rust_schedule` on the published mesh. The
[eight schedules](../benchmarks/rust_schedule.json) used one EPYC 7763
runner and four worker threads. Wall times cover the eight forcing
changes, 180 windows and final field transfers in each phase. All cases
used the same 512 depth and momentum sites and integrated all outlet face volumes.

| Method | Predictor | Wall s | Hydraulic s | Outer steps | Largest gauge depth change, mm |
|---|---|---:|---:|---:|---:|
| Hydraulic auto | Cell | 41.94 | 41.70 | 5,616 | Reference |
| Hydraulic auto | Face | 42.21 | 41.96 | 5,616 | 7.65 |
| Measured auto | Face | 45.07 | 44.81 | 5,638 | 42.03 |
| Subcycled explicit | Face | 80.97 | 80.72 | 540 | 112.75 |
| Subcycled packed pressure | Face | 63.19 | 62.94 | 540 | 7.75 |
| Subcycled diagonal pressure | Face | 55.58 | 55.33 | 540 | 7.75 |
| Sparse explicit | Single rate | 139.90 | 139.65 | 7,999 | 113.03 |
| Packed pressure | Single rate | 118.28 | 118.03 | 2,774 | 7.78 |

Default auto used compact explicit stepping throughout baseflow and
switched to two-rate pressure at the crest. It took 24.5% less time
than the fastest fixed method. The face predictor reduced inner retries
from 395 to 89 but took more accepted substeps. Timing-based selection
spent 7.4% longer than default auto. It chose subcycled explicit for
16 crest steps. Keep this option for profiling because its method
sequence and hydraulic results can change with the host load.

The largest absolute budget error across all cases was 1.22e-7 m³.
Gauge differences are relative to the default adaptive trajectory.
They include integration and clock effects. See the time refinement
study below before choosing a pressure method for local depths.

### Comparing preconditioners on the compressed hour

The [four-thread EPYC 9V45 study](../benchmarks/rust_preconditioners.json)
kept the same 180 output times but batched gauges once per forcing phase.
The two single-rate schedules used compact support. The single-rate clock
accepted 2,774 steps and rejected 416. Automatic hydraulics accepted 5,616
outer steps without an outer retry. Inner retries are counted separately.
The pressure residual ratio stayed below one throughout.

| Method | Predictor | Loop s | Pressure prep s | Solve s | PCG iterations | Inner retries |
|---|---|---:|---:|---:|---:|---:|
| Auto V-cycle | Cell | 31.02 | 3.74 | 2.47 | 6,785 | 395 |
| Auto diagonal | Cell | 30.22 | 3.85 | 1.16 | 10,217 | 395 |
| Auto diagonal | Face | 28.63 | 3.25 | 1.14 | 10,397 | 89 |
| Single-rate V-cycle | Cell | 62.38 | 13.19 | 7.26 | 20,541 | — |
| Single-rate diagonal | Cell | 60.24 | 13.44 | 3.59 | 35,759 | — |

With the same automatic cell predictor, the largest sampled depth
difference when changing only the preconditioner was 2.10e-11 m.
Switching to face feedback changed the integration clock and moved some
sampled depths by 7.65 mm. Try diagonal PCG first on this mask. Keep
the cell predictor for the established automatic clock. Run
`python -m benchmarks.rust_schedule --pressure` to repeat.

## Paired timing and accuracy

### Current release with vectorised reconstruction and contact fluxes

[Orton Bradley scaling](../examples/orton_bradley/rust_simd.json) used the
5 m release grid, dry start, 559,985 active cells, damped prediction,
one-second cap and the same 60, 120 and 180 s output targets as the
[GTX 1050 study](../examples/orton_bradley/damped_gtx1050.json).
The EPYC 9V45 guest exposed two cores with four SMT threads and 15 GiB.
The 30 s check took 3.087 s for Rust and 20.475 s for the previously
screened Warp CPU sparse graph mode. Both took 110 steps with one retry.

| Method at 180 s | Hydraulic loop | ms/step | Wall through readback |
|---|---:|---:|---:|
| Warp CPU, sparse graphs | 137.85 s | 185.03 | 138.24 s |
| Rust, 1 thread | 55.74 s | 74.82 | 56.56 s |
| Rust, 2 threads | 28.98 s | 38.90 | 29.81 s |
| Rust, 4 threads | 21.42 s | 28.75 | 22.27 s |
| GTX 1050, direct Vulkan | 24.50 s | 32.88 | — |
| GTX 1050, Warp CUDA graphs | 23.71 s | 31.82 | — |

Every run accepted 745 steps and rejected one. The CPU loops exclude
construction (313 ms for Rust at four threads), worker setup (366 ms),
output, balance checks and final readback (125 ms). The four-thread
process consumed 84.91 CPU seconds over 22.27 s wall. Worker arrays
occupied 526 MB. The 19.48 million nominal cell-steps/s correspond to
8.40 simulated s/s, 6.44 times the Warp CPU rate. This CPU ran faster
than both archived GPU timings. Different processors can reverse the
result. On EPYC 7763 the same [vectorised predictor](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/prediction.json)
reduced a paired loop from 33.05 to 29.96 s. All eight fields agreed
exactly with the scalar prediction path. On the 9V45 the final correction
and second source took 8.01 s, prediction 5.09 s, the first source
4.49 s and face work 3.79 s. Inter-thread output differences were zero.
Warp differed by at most 3.82e-10 m in depth, 2.15e-9 m²/s in momentum
and 9.16e-9 m³ in face volume. The largest sampled absolute water
residual was 1.10e-11 m³. Repeat with `--rescale` or use `--qualify`
to repeat the ten-way Warp mode screen as well.

On the same guest, the [compressed refined hour](../benchmarks/rust_hour.json)
uses the [physical GPU comparison](../benchmarks/leaf_hour_gtx1050.json)
clock of 180 windows at 20 s. Input and trial hashes matched, as did
outer steps, substeps, pressure solves and iterations in each phase.
The largest phase-end storage difference was 3.79e-10 m³. This compares
aggregates and does not assert pointwise equality of hydraulic fields.

| Phase wall time including worker output | Rust CPU, 4 threads | GTX 1050 Vulkan | GTX 1050 CUDA |
|---|---:|---:|---:|
| Base | 3.59 s | 4.71 s | 1.58 s |
| Crest | 5.67 s | 4.87 s | 3.73 s |
| High river | 5.83 s | 5.10 s | 3.83 s |
| Recession | 6.91 s | 6.73 s | 4.69 s |
| After flood | 5.68 s | 7.77 s | 3.36 s |
| Shower | 1.02 s | 0.96 s | 0.61 s |
| Draining | 1.30 s | 1.40 s | 0.80 s |
| After shower | 5.20 s | 7.64 s | 3.16 s |
| Total | 35.20 s | 39.19 s | 21.76 s |

The native Rust loop itself took 30.03 s, including 3.12 s assembly,
3.15 s pressure solution and 0.59 s active-list work. The Vulkan loop
was faster at 28.76 s. The CPU gained ground on host output and on
compact baseflow. There were 5,616 outer steps and 1,016 substeps,
395 rejected inner trials, 969 solves and 6,785 iterations. The largest
pressure residual divided by its tolerance was 0.985. Water budget
error stayed below 2.39e-7 m³. Run `python -m benchmarks.rust_hour`
with the prepared six-week case installed to reproduce this test.

### Portable execution on three operating systems

[These installed-wheel runs](../examples/orton_bradley/rust_desktop.json)
use a single release of the worker and identical dry-start initial arrays.
Linux prepares the model using FloodWarp. Windows and macOS read the
exported inputs with NumPy and run the installed GPU Execution CPU wheel
directly. This isolates the native loop from the geospatial installation.
All runners used the portable, locked Rust 1.100.1 release with one pool.
The x86-64 worker detects AVX2 at runtime. ARM used the portable path.

| Hosted processor | 1 thread | 2 threads | 3 threads | 4 threads | Warp CPU sparse graph |
|---|---:|---:|---:|---:|---:|
| Linux Xeon Platinum 8573C | 69.65 s | 35.68 s | — | 27.97 s | 192.64 s |
| Windows Server Xeon 6973P-C | 64.90 s | 34.24 s | — | 25.99 s | — |
| macOS 15 Apple M1 virtual machine | 88.67 s | 43.82 s | 37.23 s | — | — |

Linux and Windows exposed two cores with SMT. The Mac exposed three
cores, so the four-thread case was omitted. At the largest pool size,
the independent 30 s checks took 4.05, 3.83 and 11.43 s respectively.
The Mac used only 15.73 worker CPU seconds during that short loop.
Host scheduling and differences in processor models preclude attributing
timing differences to the operating system.

The 180 s runs agreed exactly within each platform across thread counts.
All accepted 745 steps and rejected one. The peak across platforms
differed by less than 7.5e-11 m and every peak extent matched at
1, 10 and 100 mm. The Linux 4-thread worker processed 417.75 million
cells and 837.08 million faces including retries. The 27.97 s hydraulic
loop included 6.27 s in source preparation, 1.58 s screening, 20.01 s
in the combined predictor, flux and correction pass and 0.023 s in list
maintenance. Construction took 0.40 s, preparation 0.58 s, balance
checks 0.023 s and readback 0.20 s. Through readback the job took
29.24 s and 109.35 CPU seconds. The loop speedup over Warp was 6.89×.

The [compressed hour on that Xeon](../benchmarks/rust_hour_xeon.json)
took 44.88 s for hydraulics and 49.34 s across the 180 windows. All eight
phase-end state hashes matched the EPYC run. This guest was slower than
both measured GPU implementations.

To repeat on another host, export from the installed FloodWarp environment
at the repository root. Transfer only the generated snapshot and script
to the machine with the matching CPU wheel, Python 3.14 and psutil.

```sh
python -m examples.orton_bradley.rust_desktop --export orton_bradley_v0.1.0 orton-start.npz
python -I examples/orton_bradley/rust_desktop.py orton-start.npz
```

### Four independent ARM cores

The [paired Linux ARM64 and Windows runs](../examples/orton_bradley/rust_vector_pairs.json)
load the same exported 5 m model format. The Linux Neoverse-N2 runner
reported four cores, one hardware thread per core and 15.6 GiB.
The release build used rustc 1.100.1 and the worker used all four
threads. The 30 s loop took 3.35 s versus 3.51 s on the earlier build.
At 180 s the current and previous loops took 23.38 and 24.74 s.
The worker used 89.63 CPU seconds across three hydraulic intervals.
The 745 accepted steps and single rejected trial match the archived
GPU run. Output checks required exact agreement between builds on
conservative state, peak, discharge and cumulative face volumes.
The largest absolute budget residual was 9.25e-12 m³. Setup took
0.40 s, final readback 0.11 s and wall time from worker construction
through shutdown 23.94 s. Loading the exported inputs took 0.50 s
separately.

The two revisions span the ARM NEON implementation and other worker
changes. The observed 5.8% throughput gain is for the combination.
On Windows x64 with an EPYC 7763 guest the equivalent build comparison
took 30.69 against 30.75 s. That difference is too small to interpret.
These tests exercise the CPU-only wheel with exported inputs. Use the
Linux x86-64 jobs above for paired comparisons against Warp CPU.

### Timestep sensitivity in shallow water

The [5 m refinement study](../examples/orton_bradley/rust_resolution.json)
covers the first 30 s of peak rainfall on initially dry terrain. It uses
the same 10 s reporting times at each cap. Times below are for four
threads on a Xeon 6973P-C. RMS compares active final depths with the
smallest cap tested.

| Clock or cap in s | Steps | Loop s | Peak mm | Coastal m³ | Final cells ≥1 mm | RMS mm |
|---|---:|---:|---:|---:|---:|---:|
| Damped, 1 | 110 | 3.15 | 7.270 | 0.300552 | 14,468 | 0.17754 |
| 0.0225 | 1,335 | 36.34 | 1.649 | 0.193072 | 209 | 0.01144 |
| 0.01125 | 2,667 | 72.48 | 1.460 | 0.190305 | 136 | 0.00377 |
| 0.005625 | 5,334 | 146.18 | 1.431 | 0.189513 | 111 | 0.00103 |
| 0.0028125 | 10,668 | 288.40 | 1.427 | 0.189296 | 113 | 0 |

The finest pair differed by up to 0.034 mm. Eight cells changed class
at 1 mm. With the benchmark clock the maximum difference was 6.19 mm
and 14,355 cells changed class. The 0.01125 s result agreed with the
[GTX 1050 at that cap](../examples/orton_bradley/temporal_refinement_gtx1050.json)
within 2.68e-10 m on peak depth and 3.18e-9 m³ on coastal volume.
The largest absolute budget error across the five runs was 3.28e-11 m³.
Matching backend results, satisfying CFL and closing the budget are
insufficient to establish time resolution. Refine the clock for the
threshold and event of interest before interpreting inundation or fitting
parameters. Use `python -m examples.orton_bradley.rust_resolution DIRECTORY`.

### Refining all 180 seconds

In the [full 180 s study](../examples/orton_bradley/rust_refinement.json)
all runs use the three published reporting times, the original storm
offset, active mask, soil and coastal stages. The 1 s row uses the
damped predictor. Smaller caps use the legacy controller to enforce the
listed maximum. Runtime is for four EPYC 9V74 threads. The reference
column compares final depth at all active cells with the finest run.

| Cap s | Accepted | Loop s | Peak m | Net coastal m³ | Peak ≥10 cm, cells | RMS to finest, mm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 745 | 24.45 | 0.5810 | 32.771 | 233 | 3.606 |
| 0.09 | 2,001 | 64.84 | 0.2943 | 26.682 | 103 | 1.111 |
| 0.045 | 4,002 | 129.36 | 0.2701 | 23.905 | 68 | 0.395 |
| 0.0225 | 8,001 | 258.09 | 0.2554 | 22.762 | 54 | 0.159 |
| 0.01125 | 16,002 | 518.20 | 0.2508 | 22.462 | 48 | 0.079 |
| 0.005625 | 32,001 | 1,034.75 | 0.2499 | 22.378 | 48 | 0 |

The benchmark peak moved from row 271, column 794 to row 384, column
425 under refinement. The largest local depth change was 0.480 m. Even
the finest pair differed locally by 16.5 mm, despite agreeing on all
48 cells reaching 10 cm. The largest ledger error was 1.02e-10 m³.
Total infiltration agreed to within 2.2e-7 m³. The extra 10.39 m³ net
coastal discharge at the benchmark clock corresponds to lower final
storage. Treat the published 745-step run as a throughput comparison.
For inundation, investigate convergence on the cells, thresholds and
reporting times of interest. Reproduce with
`python -m examples.orton_bradley.rust_refinement DIRECTORY`.

### Tracing the change in peak location

Run `python -m examples.orton_bradley.rust_peak_routes DIRECTORY`.
The [full-grid face integrals](../examples/orton_bradley/rust_peak_routes.json)
at row 271, column 794 explain most of the change. From the preceding
row alone, the cell received 13.539 m³ on the benchmark clock and
2.829 m³ with a 0.045 s cap. Local rain less infiltration was 0.0861 m³
on both clocks. Depths at 60, 120 and 180 s were 22, 133 and 581 mm
against 6, 34 and 131 mm. In the surrounding nine by nine cells,
net incoming volume was 24.36 against 5.90 m³. Both site ledgers
closed to within 3e-13 m³ across all output times.

Two 91 × 91 crops replayed both recorded clocks. Across the central
nine by nine cells, the largest change in peak depth from cropping
was 6.66e-8 m. In fresh crop runs, changing the timestep cap from
0.18 to 0.0225 s reduced the first site's peak by 294 mm. Repeating
with FP64 Manning powers gave essentially the same result. Setting
the dry threshold to 1e-8 m changed those two peaks by less than
1 mm each. Halving bed relief reduced the gap to 78 mm. Changes to
roughness also affected routing. These diagnostic perturbations
highlight sensitivity to slope and drag. Retain the production
terrain and roughness when checking convergence on the full domain.

### Earlier paired studies

The [expanded Orton Bradley comparison](../examples/orton_bradley/rust_graphs.json)
screened five Warp modes with and without CPU graph replay on the same
Xeon 6975P-C runner. It exposed two physical cores with four SMT threads
and 15 GiB of memory. The short 30 s window selected sparse CPU graphs
at 19.865 s, with sparse host execution close at 19.899 s. Rust took 4.118 s.
Use the 180 s results for the main comparison. Every worker accepted
745 steps and rejected one, with outputs at 60, 120 and 180 s.

| Hardware and method | Hydraulic loop | ms per accepted step | Wall through readback |
|---|---:|---:|---:|
| Warp CPU, sparse graphs | 140.25 s | 188.26 | 140.62 s |
| Rust, 1 thread | 73.29 s | 98.38 | 74.18 s |
| Rust, 2 threads | 37.35 s | 50.14 | 38.24 s |
| Rust, 4 threads | 28.26 s | 37.93 | 29.13 s |
| GTX 1050, Vulkan | 24.50 s | 32.88 | — |
| GTX 1050, CUDA graphs | 23.71 s | 31.82 | — |

The four-thread worker sustained 14.76 million nominal active cell-steps/s
or 6.37 simulated seconds/s. This is 4.96 times the Warp CPU rate and
86.7% and 83.9% respectively of the separate [physical GPU measurements](../examples/orton_bradley/damped_gtx1050.json).
The build used a locked portable release and runtime AVX2 dispatch.
Model construction took 295 ms, initial preparation 369 ms and final
readback 132 ms. The initial worker allocation was 526 MB. Process CPU
time was 112.37 s during a 29.13 s run. The runner has two exposed cores.
These figures cannot predict performance on four physical desktop cores.

A later [four-face AVX2 run](https://github.com/pdurney93/Gpu-execution/blob/main/platform/results/surface-cpu/contact.json)
on another Xeon 6975P-C runner used the same dry start, mask, forcing,
output times and 745/1 step counts. With four threads it reduced face
time from 7.16 to 4.01 s and total hydraulic time from 27.69 to 24.41 s
(32.76 ms/step and 17.09 million nominal active cell-steps/s). Wall time
through final readback was 25.40 s. All eight compared fields matched
the preceding CPU release exactly. This is within 0.4% of GTX 1050 Vulkan
time and about 3.0% slower than CUDA graphs. Small differences across
hosts do not establish a speed advantage. The measured 1/2/4-thread
streaming bandwidth on that runner was 18.26/36.62/37.47 GB/s.

In the original scaling study all three Rust thread counts agreed exactly on conservative state, peak
depth, both face discharges and cumulative volumes. Relative to Warp the
maximum absolute errors were 3.82e-10 m in depth and peak, 2.15e-9 m²/s
in momentum and 9.16e-9 m³ in integrated face volume. Peak depth was
0.580970 m. Cumulative outlet volumes were 2.340, 13.650 and 32.771 m³ at
the outputs. The final water residual was -7.28e-12 m³. The earlier
[EPYC 7763 comparison](../examples/orton_bradley/rust_scaling.json)
used a worker predating the interior-face and soil capacity optimisations.
It took 50.45 s with four threads versus 188.40 s for Warp sparse host
execution on that runner. Use paired builds on the same host to attribute
changes to a particular optimisation.

The [refined crest](../benchmarks/rust_crest.json) starts each method from
the same 900 s baseflow state. Over 120 s of heavy rain, single-rate
explicit took 29.72 s, packed single-rate pressure 32.13 s, explicit
subcycling 7.19 s and automatic pressure 9.25 s. Pressure with a diagonal
preconditioner took 8.38 s. Automatic and explicit subcycling used very
different inner clocks. Compared with single-rate explicit, their maximum
local depth differences were 65.21 mm and 0.47 mm respectively.

On the EPYC 9V74 [short diagnostic](../benchmarks/rust_policies.json),
face prediction reduced automatic pressure retries from 100 to 16 and
wall time from 3.36 s to 2.74 s. Peak sampled depth disagreement with the
original clock reached 6.62 mm. Measured scheduling took 2.58 s and
two-rate explicit 2.38 s. The two rainy and returning intervals ended
before the survey could compare all methods. Use the per-interval
schedule and timing receipts when interpreting these results.

The [six-hour continuation](../benchmarks/rust_restart.json) ran 34,741
steps in 88.58 s, or 94.79 s with inputs, model, checkpoints, host transfers
and output. A fresh worker restored the 20,700 s checkpoint and reproduced
the state, totals, sampled peaks and last interval volumes exactly. The
water residual was 1.66e-9 m³. The first six hours cover baseflow alone.

The [105-hour run](../benchmarks/rust_first_storm.json) continued from the
same initial conditions through the first minor storm and 90 minutes of
recession. Run `python -m benchmarks.rust_cpu restart --hours 105` on the
original 304,552-cell mesh. On a four-vCPU Xeon 8573C the 583,741 steps
took 1,604.90 s in the worker and 1,631.37 s overall before the replay
check. The dry 100.5 hours accounted for 1,375.54 s. Pressure assembly
and solution took 26.57 and 41.82 s across 8,100 solves. All accepted
residual ratios were below 0.768. No hydraulic retries occurred.

The model received 600,000 m³ of rainfall and lost 593,857 m³ to
infiltration. The largest absolute ledger residual was 5.87e-6 m³.
Maximum floodplain depth at 15-minute outputs was 5.8 mm. This window
does not cover major overbank flow. Reloading the last interior checkpoint
and repeating the last 900 s gave identical state, totals, sampled peaks
and interval face volumes. The six-week test on the small mesh remains
separate.

To isolate the large flood, run
`python -m benchmarks.rust_cpu restart --start-hour 431 --hours 48`.
This restarts from the supplied initial conditions one hour before the
inflow rises. It includes the original 12-hour rise, six hours at
120 m³/s, 24 hours of recession and five hours back at base discharge.
Rainfall uses the unmodified 15-minute record. The time offset selects
forcing only. Earlier storms and 431 hours of spin-up are absent from
this independent event window.

The [48-hour event](../benchmarks/rust_major_event.json) completed in
5,038.83 s on four Xeon 6975P-C threads. Hydraulic execution took
5,023.38 s, of which recession accounted for 3,166.93 s. There were
88,405 outer steps, 222,662 local substeps, 200,352 pressure solves and
1,453,424 pressure iterations. Pressure preparation took 552.20 s and
solution 952.10 s. All pressure residual ratios were below one. Over
12 million m³ of rainfall and 11.0 million m³ of river input the largest
absolute ledger error was 4.63e-5 m³. The independent restart reproduced
the final 900 s exactly, including all signed interval volumes.

At 15-minute samples, maximum floodplain depth reached 0.7633 m and
55.8111 km² exceeded 5 cm at peak extent. The largest hourly sample of
the preceding 15-minute mean outlet flow was 217.96 m³/s at forcing
hour 457. At hour 479 the inlet was back at 7.317 m³/s, the outlet
was still at 9.178 m³/s and no floodplain cells exceeded 5 cm.

### Separating backend error from integration error

Run `python -m benchmarks.rust_cpu accuracy` to reproduce the
[time refinement study](../benchmarks/rust_accuracy.json). On the 120 s
crest, Rust and Warp packed pressure took 9.64 s and 25.13 s respectively
including interval transfers. Both used 15 outer steps, 281 accepted fast
steps and 270 pressure solves. The maximum depth difference was 1.23e-15 m
and both momentum differences stayed below 1e-14 m²/s.

The 0.05 s explicit solution provides a time refinement reference on this
mesh. Halving the explicit limit from 0.1 to 0.05 s still changed local
depths by up to 2.08 mm. Relative to 0.05 s, maximum differences were
11.30 mm for adaptive explicit, 10.91 mm for explicit subcycling and
71.88 mm for packed pressure. The packed depth RMS was 0.39 mm and
the area classified differently above 5 cm on the floodplain was 50 m².
Reducing the packed outer cap from 8 to 2 s left a 69.39 mm maximum.
At cell 152638 the pressure and reference depths were 0.522 and 0.583 m.
Treat local values near the crest with care. Pressure convergence and an
accurate global ledger alone cannot establish local temporal accuracy.


Run `python -m benchmarks.rust_crest_clock` to separate the
[effects of pressure and the clock](../benchmarks/rust_crest_clock.json).
Every depth discrepancy above 1 cm occurred within 33 m of the
centreline. Widening the pressure mask left the maximum at 71.88 mm.
Removing subcycling gave 71.59 mm. With a 0.25 s limit on the entire
mesh, diagonal pressure and explicit Hancock both took 480 steps with
no rejected trials. They differed by up to 5.29 mm. Relative to the
0.05 s explicit reference the two errors were 5.86 and 9.52 mm
respectively. At 0.3125 s the pressure error rose to 16.38 mm. A
converged linear solve can still leave a significant clock error.


### Refining only the channel

Run `python -m benchmarks.rust_crest_clock --inner` to reproduce the
[paired trials](../benchmarks/river_inner_cpu.json). On EPYC 7763 the
0.05 s explicit reference took 120.93 s. Each two-rate run kept the
same 15 outer steps. See the [complete comparison](../benchmarks/leaf_gtx1050.md#refining-the-fast-clock-independently)
for the three limits and the separate GPU windows.

For this 120 s crest the fastest tested method within 1 cm of reference
depth at every cell was explicit subcycling capped at 0.25 s. Pressure
at the same limit reduced peak absolute depth error from 9.52 to
5.86 mm. It also increased the maximum signed face volume difference
from 1.86 to 10.24 m³. Check the fluxes before coupling transport.
Pressure preparation cost 1.48 s, solution 0.45 s and the worst
residual ratio was 0.989. At 0.125 s projection was inactive and
both versions produced identical depths and integrated volumes.
All six runs matched the reference floodplain extent at 5 cm and
closed the water budget within 1.43e-7 m³. Select the clock based on
the interval, variables and accuracy needed for the site.


### Public advance and full output at baseflow

Run `python -m benchmarks.rust_baseflow` with the grid extra installed.
This reuses the [GTX 1050 protocol](../benchmarks/leaf_baseflow_gtx1050.json)
and checks the input identity, steps, rejections, pressure iterations
and water ledger at each 20 s output. The [four-thread EPYC 9V45
run](../benchmarks/rust_baseflow.json) used 2.96 s to read the mesh and
forcing. Each method warmed up for 0.62 simulated seconds and restored
the initial state exactly before starting its clock.

| Seconds | Compact explicit | Compact diagonal pressure |
|---|---:|---:|
| Model construction | 0.287 | 0.358 |
| Backend preparation | 0.230 | 0.188 |
| Hydraulic loop | 0.1423 | 0.1397 |
| List maintenance within loop | 0.0141 | 0.0031 |
| Public advance and readback | 0.1802 | 0.1784 |
| Vulkan advance and readback | 0.1973 | 0.2321 |
| CUDA graph advance and readback | 0.0888 | 0.3163 |

Explicit took 98 steps without retries, processing 1.75 million cells
and 2.94 million faces. Pressure took 33 steps and five retries with
1.16 million cells and 2.10 million faces. System preparation took
27.4 ms and 454 PCG iterations took 45.9 ms. The largest CPU budget
residual was 1.20e-9 m³. At the three outputs, differences in reported
storage, boundary volumes, rain and infiltration from the archived
CPU, Vulkan and CUDA values were at most 1.17e-10 m³.
The CPU methods were close on public time. Vulkan hydraulic loops
alone were faster at 114 and 120 ms. Use the actual output frequency
when choosing between devices.
