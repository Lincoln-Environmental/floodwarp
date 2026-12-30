# Accepted-step hydraulic derivatives

Import `HydraulicLinearization` and `Observation` from `floodwarp.hydraulic_adjoint`.
Use a dedicated solver with immutable inputs. Construction advances it to the
last requested time using the normal accepted-step path, including retries.
Initial conditions can be a restored hydraulic state. Each observation is a
vector. Node numbers follow the flattened solver arrays, south row first.

```python
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation

rows = [Observation(60., [45, 52]), Observation(120., [50], "flux_x", scale=solver.dy)]
state = HydraulicLinearization(solver, rows, checkpoint_budget=8)
response = state.jvp({"manning": direction.ravel()})
cost, gradient = state.objective_gradient(targets, weights, fields=["manning"])
```

Use `q` (n by 3), `soil`, `volume_x`, `volume_y` for initial conditions.
Other arrays are flat. Controls include manning, rain, rain_rates, multiplier,
infil, f0, fd, conductivity, stages_x/y and, for a configured MUSCL boundary
hyetograph, levels_x/y. Fields with no hydraulic effect on an executed branch
have zero derivative on that branch. Times, gravity, bed, masks, cell dimensions
and boundary types are fixed. Use `vjp(weights, fields=..., device=True)` for
device gradients. `sample(rows)` shares the step workspace for grid JVPs and
VJPs at recorded times. Use views serially.

## Prescribed stage time series on FV1

Pass `stage_series_qx=model.stage_series_x` and
`stage_series_qy=model.stage_series_y` to `HydraulicLinearization` when
using a first-order model with prescribed time series. FV1 samples each
uniform boundary level at the **start** of the step and limits its duration
to the next knot on either axis. The host recorder and `model.advance`
share that code. Replay and both derivatives interpolate in device
kernels. The `levels_x` and `levels_y` vectors replace the corresponding
fixed `stages_x` and `stages_y` controls. Higher-order forcing remains
configured on those solvers.

The CPU two-boundary test in `tests/test_fv1_stage_adjoint.py` reproduces
the original public stage setters exactly. Two full-run directional
differences gave relative errors of 4.17e-11 and 2.17e-10.

## Optional FV1 surface evaporation

For first-order FV1 with `contact_hll` and `velocity_extrapolation`, enable
`surface_evaporation=True` and call `solver.set_evaporation_rate(rate_m_s=rate)`.
The standalone finite-supply kernel from the continuous-Hancock development
branch removes the smaller of available depth and demand times the accepted
step length. It acts after rain and infiltration, before face fluxes. Both
momentum components decrease in proportion to the remaining depth. The
default stays disabled and allocates no evaporation fields.

Use `evaporation` as the differentiable rate field in m/s. The cumulative
realised loss `evaporation_sum` in metres is a separate observation and
initial-state control. Its passive ledger needs only an initial checkpoint.
The optional FV1 `align_step_clock=True` mode uses representable clock
increments for sources and fluxes without rounding above the CFL limit.
As with the rest of the sweep, derivatives condition on that accepted clock
and on the executed supply branch. Transport receipts with a separate
evaporation ledger and compensated-water arithmetic are unsupported.

Run `python -m pytest -q tests/test_full_swe_evaporation.py` to check
finite supply, reservoir balances, momentum, disabled defaults, disk and
device rollback, and the elapsed time of a 10-second run starting on day
33. Dense and sparse CPU tests gave relative directional errors below
1.12e-10 against public forward perturbations, including a drying cell and
two observation times. CUDA tests were skipped on the CPU host.

## Discretisation and storage

The solver remains the sole forward model. The derivative module specialises
its Warp kernels at import/use time. It uses explicit forward-mode product and
chain rules for JVPs and Warp reverse mode on single-item kernels with
functional vector assignments and pre-overwrite primal values for VJPs.
Only installed solver source is used. Changes to these kernels require the
directional tests to be rerun. The wet contact flux at equal, stationary
traces uses its general algebraic extension. The dry square root has a zero
branch derivative. Min/max ties follow Warp. A wet/dry, limiter, contact,
donor, friction or supply switch can invalidate a local linear approximation.
Use finite perturbations on both sides and examine the resulting active set.
The forward physics and timestep controller are unchanged.

Storage is one working step, at most B device snapshots of h, hu, hv, soil
and the tile release mask, scalar schedule data per step and requested
outputs. Cumulative face volumes are passive sums. Only the initial snapshot
needs these primal values. Their adjoints still propagate through every
increment, including at stationary wet faces. A binomial subdivision replays
prefixes. The original run estimates the number of steps from maximum_dt,
tags snapshots with actual accepted indices and reuses them on descent.
A JVP or replay can refresh these slots from the exact schedule. Check
`checkpoint_recomputations` and `checkpoint_replays_saved` separately.
B=1 incurs quadratic work.
No step matrix is constructed. The previous CFL predictor, rejection counters
and transient scheduling metadata do not enter the hydraulic update once
the accepted times are given. The schedule uses exact start times, durations
and forcing intervals. This is a derivative replay, not a general simulation
restart. Do not change forcings or topology on a retained solver.

The public forward path can use sparse, dynamic or tiled scheduling.
Replay uses the regular face limiter, static active-index lists where
available, per-stage dynamic face lists and the original Hancock tile
scheduler. A random restart clears stale stencils before building the
next work list. CPU launches use the active tile count. CUDA retains a
padded launch with device-side rejection of out-of-range threads. FV1
replay uses a full grid. To match an interval started with
`run_device_loop`, pass `device_loop=True` so that the final time cap
rounds the same way. That option records individual accepted durations.

CUDA uses the same Warp kernels but has not been timed or verified here.
Replay requests CUDA graph capture by default after warm-up.
Set `use_cuda_graph=False` to disable it. The full reverse schedule
remains host controlled, with host synchronisation per forward step.
Transport, sediment, enhanced geometry, local-inertial hydraulics and
research fluxes are outside this full-SWE interface.
The full-SWE exponential infiltration law is supported. Hancock's mixed
Manning, wet contact flux and predictor arithmetic use real-arithmetic
derivatives of the casts. Quantisation sets a floor on finite-difference
accuracy. These are Hancock's selectable arithmetic modes with FP64 state.

### FV1 circular culverts

Use the native disjoint circular links with FP64 state. In input order,
`structure_volume` measures the signed transfer over the last accepted
step and `structure_discharge` measures the corresponding rate. For a
hydrograph, sample the rate at each required accepted time. Controls
per culvert are `structure_diameter`, `structure_invert_a` (inlet),
`structure_invert_b` (outlet), `structure_length`, `structure_manning`,
`structure_entrance`, `structure_exit_loss` and `structure_capacity`.
One-way flags, connectivity and the bed grid are fixed. Keep perturbations
on the selected opening, flow-direction and limiting branches.

Replay runs the production exchange after the FV1 update. The same
opening law and limits determine available donor water, discharge
capacity, equalisation, momentum withdrawal and drying. Only the last
accepted rate enters the observations. Cumulative ledgers stay private
and have no effect on later derivatives. The transfer has no independent
dynamic state, so checkpoints require no extra culvert arrays.

A four-culvert sparse CPU case includes a partially filled barrel,
reversed full flow, one-way closure and capped discharge. A second case
activates the equalisation limit. Public full-forward perturbations at
1e−5 gave relative errors 1.05e−10 and 1.21e−10 for combined depth,
momentum, transfer and discharge. Absolute transpose discrepancies were
below 3.3e−17. Run `python -m pytest tests/test_fv1_culvert_adjoint.py -s`.

### Hancock links

For a solver configured with hydraulic structures, `structure_volume`
measures signed transfer during the last accepted step and
`structure_discharge` measures this transfer divided by its duration.
Indices follow the original link order. Native controls are
`structure_manning`, `structure_length`, `structure_entrance`,
`structure_exit_loss`, `structure_weir_factor`, `structure_crest_length`
and `structure_capacity`. The weir factor includes the forward solver's
gravity-dependent multiplier. Use its chain rule to optimise the input
discharge coefficient. Only applicable controls on active branches have
a hydraulic effect. The geometry controls follow the surveyed inputs.

| Control | Applies to |
| --- | --- |
| `structure_width` | Circular diameter, box width or bridge width |
| `structure_height` | Box or bridge height |
| `structure_invert_a` | Culvert inlet or the shared bridge invert |
| `structure_invert_b` | Culvert outlet |
| `structure_crest` | Sharp or broad weir crest elevation |

The tangent maps one circular diameter to width and height, a bridge
invert to both ends, and a weir crest to the two sills and discharge
crest. The transpose sums these effects. The endpoint availability
budget also differentiates its sorted sill entries. Sill ordering,
connectivity and one-way flags stay fixed. The derivative reuses the
request, shared endpoint budget, acceptance and momentum updates.
Each endpoint traverses its incident links in the production order.
The budget pullback first finds which cumulative withdrawal or joint head
limit controls the transfer. Its second pass distributes the cotangent
over the corresponding links. The state update pullback recomputes total
incoming and outgoing volumes to differentiate proportional momentum
withdrawal. Neither reduction stores per-link prefix histories or imposes
a fixed maximum number of links at a shared cell.

## Verification record

Warp 1.17 CPU. Run `python -m pytest tests/test_hydraulic_adjoint.py` and
`python benchmarks/hydraulic_adjoint.py`. Independent full-forward differences
for seven accepted steps with heterogeneous friction, rainfall knots, initial
momentum, exponential infiltration, soil and flux measurements gave relative
errors 2.75e-10 (Hancock), 3.25e-10 (FV2), 2.37e-10 (FV1) and 2.79e-10
(MUSCL Euler) at step 2e-6 in FP64. Inner products agreed within 4e-16.
The mixed Manning stage-series test compares budgets 1 and 4.

Measured Hancock channel, FP64, one second with inflow, dry floodplain and
periodic rain. JIT warm, single runs, seconds. Five checkpoints. Each row
has one adjustable Manning value per cell and one scalar response.

|Cells / schedule|Steps|Build|Forward|JVP|VJP|Forward, setup and gradient|Extra replay steps|Snapshot MB|Process peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|4,096 dense|21|.0075|.0347|.0887|.1833|.2239|35|.99|224|
|16,384 tiles|21|.0042|.1253|.3117|.6867|.8343|35|3.94|278|
|4,096 sparse adaptive|16|.0024|.0338|.0799|.1338|.1655|25|.99|278|

Peak RSS includes Warp, compilation and earlier cases. The adaptive example
gave 3.346996e-5 for the tangent and frozen-time perturbation versus
3.314661e-5 when reselecting steps (about 0.98% different relative to the
adaptive result). These short CPU results do not establish long-event cost.

A 10 s continuation of the 4,096-cell rainfall and inflow test used 225
accepted steps. With 12 checkpoints, each configuration used 2,374,656 bytes
of checkpoint storage and 570 prefix steps beyond the reverse pass.
Dense, dynamic and tile-scheduled runs gave exact observation replay. The
1e-4 perturbation crossed a local transition. The 1e-5, 1e-6 and 1e-7
central differences were -3.828736e-4, -3.828731e-4 and -3.828737e-4
against a tangent of -3.828731e-4. For windows that fit in memory the forward
now saves step-entry states and avoids all prefix recomputations.

Run `measure(32, 128, mode, duration=10., checkpoints=12)` from the
benchmark for the longer example. Extend duration to lengthen the periodic
rainfall series as well as the simulation. This remains a short channel
benchmark. It does not reproduce a 30-day catchment run.

## Longer accepted-step check

A 60 s run with 4,096 adjustable Manning values used 1,337 accepted steps
and 4,788 prefix replays. With 12 checkpoints the snapshot size stayed at
2,374,656 bytes, the packed schedule grew to 32,088 bytes and the derivative
workspace took 3,733,228 bytes. Peak process RSS was 228 MiB. The tile
forward took 3.399 s, forward with recording 3.234 s, JVP 6.986 s and
reverse 20.427 s. Forward with recording plus the reverse took 23.662 s.
Preparation took .0084 s. All times are single CPU measurements.

The observation replay was exact. For
`measure(32, 128, "tiles", duration=60., checkpoints=12, perturbation=1.e-6)`
the adaptive and frozen differences agreed. The relative discrepancy from
the tangent was 2.82e-5. Full adaptive differences at 3e-7, 1e-7 and 3e-8
gave 2.27e-5, 1.69e-5 and 2.64e-6 respectively. This sensitivity to
perturbation size limits how much precision to assign the local gradient.
The longer event costs six forward runtimes per reverse sweep on this grid.


## Verification after scheduling and structure changes

Run `python -m pytest -q tests/test_hydraulic_adjoint.py`. Warp 1.17 on
CPU passed 13 cases and skipped the CUDA case. The seven-step mixed
Manning and wet contact test gave relative errors 8.57e-5 and 8.73e-5
with FP64 and FP32 predictors at perturbation 3e-5. At 1e-5 these rose
to 2.63e-4 and 2.57e-4. At 1e-4 a limiter transition increased both
to about .0028. Inner products agreed within 4.3e-9 relative.
The derivative of signed volume for a stationary wet face was .0135
for unit momentum perturbation, verified by full forward differences.
A shared sharp-crested weir, circular culvert and bridge test perturbed
initial conditions, crest length, barrel Manning coefficient and bridge
length together. The six-step discharge and depth vector differed from
a central difference by 5.24e-11 relative at 1e-5. A separate wide-opening
case exercises the head limits. Recheck near switching surfaces.

Warm CPU runs with 12 checkpoints. Gradient timing starts before recording
and includes a stand-alone VJP before the JVP. The table reports one run
per configuration. CPU load and compilation caches vary between runs.

|Cells and rain extent|Steps|Build s|Forward s|JVP s|VJP s|Full gradient s|Extra steps|Snapshot bytes|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|16,384 dense, channel|41|.0244|.0968|.4051|.7461|.8708|38|6,556,160|
|16,384 tiled, channel|41|.0038|.1294|.2789|.5952|.7105|38|6,563,504|
|4,096 tiled, full grid|1,337|.0024|2.5148|7.6249|20.4342|23.2079|3,808|1,641,840|

Reproduce the channel-only cases with
`measure(64, 256, mode, duration=2., channel_rain=True, checkpoints=12, perturbation=1.e-5)`.
Both gave 1.20e-9 relative directional error. The 60 s case used
`measure(32, 128, "tiles", duration=60., checkpoints=12, perturbation=3.e-8)`.
It gave 2.64e-6 relative directional error. All three replayed exactly.
Peak process RSS across the three runs was 281.4 MiB. The long case saved
980 prefix replays and 30.9% of checkpoint storage relative to the earlier
1,337-step run. A fully rain-forced grid gives little opportunity for
tile savings. The observed VJP took 8.13 forward runtimes on that case.

## Longer periodic-rain check and coupled loop

For SHANZ, set `device_loop=True` on HydraulicLinearization. This records the
accepted steps of `run_device_loop` with a Python observer. It retains the
single interval target through substeps and rejected trials. A sequence
of calls to `step` can round its target differently. The observer requires
a host loop. Ordinary unobserved CUDA loops still use their configured
graph policy. Sparse FV1 and tiled Hancock tests reproduced observations
exactly with dot discrepancies below 4e-16.

Run `measure(32,128,mode,duration=120.,checkpoints=24,perturbation=3.e-8)`
from `benchmarks.hydraulic_adjoint` after a small warm-up. This doubles
the earlier channel duration. Rain falls on the initially dry floodplain
as well as the channel. The same 2,777 steps, 4,096 Manning parameters,
5,685 prefix replays and 66,648 schedule bytes applied to both CPU runs.

| Mode | Prepare s | Forward s | Record s | JVP s | VJP s | Record + VJP s | Checkpoint bytes | Process peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiles | .0027 | 5.734 | 5.777 | 15.939 | 38.063 | 43.840 | 3,216,864 | 234,472 |
| dense | .0042 | 4.640 | 4.829 | 13.697 | 33.371 | 38.200 | 3,212,544 | 238,312 |

Both modes gave exact replay and directional change 1.29205418436e-4.
At 3e-8 the centred frozen and adaptive changes both gave 1.29206830420e-4,
a relative difference of 1.09e-5. To check sensitivity, rerun only the
two public dense forwards in `measure` at steps 1e-5, 1e-6 and 1e-7. Their
relative differences were 3.63e-4, 3.31e-5 and 5.20e-6. This test samples
a channel depth and exercises wetting switches. It cannot certify derivatives
at discontinuities or establish 30-day runtime. Tiling was slower in this
example. All measurements are single runs on a shared CPU.

See [Green–Ampt](GREEN_AMPT_ADJOINT.md) for local-inertial source terms
and [transport](TRANSPORT_ADJOINT.md) for the separate FV1 tracer and
sediment derivative interfaces.

## Hybrid scheduling and a month of continuous flow

The opt-in hybrid scheduler and legacy/geometric proposal choice are
ported from `feature/hancock-hybrid-channel` at eaf3db17. Use compact
adaptive Hancock with one-sided reconstruction and FP64 contact HLL.
The hybrid forward schedules channel runs and film cells. Linearisation
replays the same face equations on sparse Hancock tiles, including release
history, so a perturbation of film momentum sees the actual flux law.
This does not require dense execution. The default schedule is unchanged.

`routed_contact_infiltration=True` enables the second half-step recovery
of unmet constant infiltration from the continuous Hancock work at
4ce04ccf. A first uptake of U over time h leaves an extra rate
max(0, r − U/h) for the second half. Routed water can fund either demand.
The opt-in rule applies to both schedules and is dormant for exponential
losses. The wet-cell test checks the first uptake derivative through the
second source update and the subsequent propagation of that change.

Run `python -m benchmarks.hancock_month` from the checkout. This is a
coarsened lowland test of temporal scaling, 16 by 12 cells at 1 km,
grade 2e-5, initially dry floodplain, 0.45 m channel, sustained western
reservoir, open outlet and one 30-minute storm daily. The 10 m benchmark
in `validation/hancock_channel.py` has a different slope and storm pattern.
The table uses a 60 s step cap, FP64, one run per mode on shared CPU,
Warp 1.17. Forward timing is the first independent perturbed run. Gradient
includes the unperturbed recording and one reverse pass over 192 Manning
coefficients. Setup and compilation are separate.

| Schedule | Setup s | Forward s | Record s | JVP s | VJP s | Gradient s | Process peak KiB | Checkpoint bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | .0745 | 15.95 | 16.90 | 11.39 | 24.60 | 41.50 | 221104 | 1576160 |
| Hybrid | .0227 | 21.68 | 22.11 | 16.45 | 36.90 | 59.01 | 223252 | 1580256 |

Both completed 43,200 accepted steps with 256 snapshots, 52,992 extra
recomputations after a tangent and 1,036,800 bytes of device schedule.
Python time records also grow linearly with steps. The two predictions,
JVPs and VJPs agreed exactly. The nine depth responses to a common
roughness scaling gave relative error 6.30e-9 against independent public
forwards at ±1e-6. This small spatial problem favours dense execution.

The derivatives are conditional on the accepted schedule. A one-day
hybrid run with the cap raised to 90 s took 1,041 steps. The comparison
against freely adaptive solves at ±1e-5 gave 1.72% relative discrepancy.
The one-day 60 s dense control took 1,440 steps and gave 7.99e-9 at
±1e-6. Do not extrapolate these numbers to a fine-grid catchment.



Run `python -m pytest tests/test_hancock_opening_adjoint.py -s` to
check all five geometry controls against full public solver perturbations.
A broad weir, circular barrel, high-invert box and reverse-flow bridge
gave relative error 1.42e−10 at step 1e−5. The donor depth derivative at
the box matched the imposed change in inlet elevation under the active
supply limit.
A 24-link case in the same test module activates a high-invert prefix
limiting one twelve-link donor and a joint head limit at a twelve-link
receiver. The combined state and transfer directional error was 3.40e−11
at a perturbation of 1e−5. The test independently checks both limiter
regimes and the transpose identity.

## Direct Vulkan trajectory and gauges

With a prepared Hancock model on `vulkan:0` and the GPU Execution
release worker from 341606d or newer, use the existing observation
format to record exact accepted clocks and sample only requested fields.

```python
from floodwarp.hydraulic_adjoint import Observation

rows = [Observation(60., [45, 52]), Observation(120., [50], "flux_x", scale=solver.dy)]
with solver.record_trajectory(rows, checkpoint_budget=2) as trajectory:
    predictions = trajectory.predictions
    accepted = trajectory.schedule
    volumes = trajectory.replay([Observation(120., [50], "volume_x")])
```

Use a dedicated solver with fixed inputs. Output times are absolute.
The accepted schedule contains the start time and duration of every
accepted step in FP64. Rejected attempts remain in the diagnostics.
The worker checks interval water balance before publishing observations.
Depth, momentum and soil use cell indices. Signed mass flux per unit
width and cumulative volume use face indices. Use the observation offset
for stage and a scale for discharge. Momentum flux is unsupported.

The checkpoint budget limits retained snapshots at interval boundaries.
Replay temporarily needs one additional device snapshot to protect the
live solver. It can resample at any recorded output time. Recomputed
intervals use their original accepted clocks. Host storage
includes 16 bytes per accepted step plus observation data. Release the
trajectory before replacing the plan. To enable resident derivative actions, prepare
the dense plan with `linearize=True` before the first advance.

### Repeated Vulkan control trials

With GPU Execution b5b0da3 or newer, save the initial state once with
`initial = solver.capture_device_state()`. Restore it before each trial
using `solver.restore_device_state(state=initial)`. Then change roughness
with `solver.set_manning(manning_n=field)` or use the existing rainfall,
multiplier and exponential infiltration setters. An existing rainfall
curve with the same knots and existing soil planes reuse the worker,
hydraulic buffers and recorded commands. Restoring the checkpoint also
restores the control fields. A new forcing layout requires a new plan
and invalidates previous device checkpoints. Finish trajectory replay
before changing the inputs. A file restart still checks that the
receiving model has the recorded physical roughness.

### Fixed-clock Vulkan control trials

GPU Execution 25feb3e or newer accepts the recorded FP64 timesteps in
bounded blocks. Install the matching Python package and release worker.
The solver reuses the initial checkpoint and the command buffers even
when the trial would predict a different timestep. The midpoint CFL
test and forcing knots still apply. An unsafe step raises an error and
the trajectory restores the live solver. Use a fresh adaptive solve to
assess a parameter change that crosses these limits.

```python
with solver.record_trajectory(rows, checkpoint_budget=3) as trajectory:
    reference = trajectory.predictions
    trial = trajectory.replay(controls={"manning": trial_n})
    difference = trial - reference
```

Values replace physical fields. Supported control names are manning,
rain, infil, rain_rates, multiplier, f0, fd and conductivity. Prepare
the rainfall or soil layout before recording. A partial control update
uses the other initial fields. Replaying changed controls bypasses all
intermediate checkpoints because their hydraulic states belong to the
reference run. Observation times must already exist. This interface
evaluates predictions and supports numerical checks of subsequent
derivative work. It does not evaluate a JVP or VJP.

With GPU Execution beac165 or newer, use `levels_x` and `levels_y` for
stage elevations at existing time knots (one signed elevation per knot).
On an axis without a forcing curve, use `stages_x` or `stages_y` for
the static face array. Changing knot times requires a new trajectory.
Saved device states restore both the elevations and the host configuration.

GPU Execution b83a990 or newer also accepts `controls={"q": trial_q}`
for trajectories starting at time zero. Each row is depth, x momentum
and y momentum. Use shape (ny * nx, 3) or (ny, nx, 3). Inactive cells
must be zero and dry cells must have zero momentum. The trial replaces
the initial storage and maximum depth. It leaves the live solver intact.

### Fixed-clock checks on the GTX 1050

Run `FLOODWARP_CUDA_RESTART=1 FLOODWARP_VULKAN=1 python -m pytest tests/test_vulkan_hancock.py`
with NVIDIA Warp and the direct release worker. The wet storm test spans
roughness, rain, infiltration, boundary stage and all three initial
hydraulic components. Its largest discrepancy between the Vulkan central
difference (step 1e-4) and the CUDA tangent was 1.08e-7. The CUDA tangent
and transpose contractions differed by 1.46e-13. These are numerical
checks across observations with different physical units.

At the stationary front, initially equal velocity slopes are a limiter
tie. The executed derivative of a piecewise operation need not equal
a central difference across its branches. In a separate initial-state
probe, the two forward central differences agreed within 1.10e-7 while
the native CUDA tangent differed from the CUDA difference by 6.37e-4.
The stationary-front regression therefore compares both perturbed
forward solutions. No gradient accuracy claim applies at this tie.

After a successful trial, `track.last_replay` gives the performed steps,
worker loop time, balance check, maximum balance error, control binding,
gauge collection and wall time including restoration. The replay wall
clock starts after validating the requested observation times. With GPU
Execution 22893ba or newer, call `solver.take_transfers()` after setup
and between trials to read and reset staged copy counters. Transfer
times are already included in the enclosing operations. Device-only
checkpoint copies and inline progress messages are excluded. The
[Orton Bradley example](examples/orton_bradley/README.md#short-control-trials-on-the-full-5-m-grid)
demonstrates the timing scopes.

### Installed software Vulkan regression

The installed-wheel job also runs the wet-storm control test on Lavapipe
with a native Warp CPU derivative reference. It uses the damped predictor,
FP64 Manning powers, two checkpoints and the original central-difference
step of 1e-4. The 23 observations include depths, momentum, face fluxes,
signed cumulative volumes and infiltration. Roughness, spatial rainfall,
rain rates, infiltration coefficients, stage levels and initial state
vary together. The NVIDIA test retains the legacy predictor and mixed
Manning powers.

In the local Mesa run against the release worker at
`b9166dfe536a953781ee90dfdd52f8bc11e9ac80`, the maximum absolute
Vulkan difference versus the native tangent was 7.65e-13 or smaller.
The projected difference versus native reverse was 1.58e-12 and the
native transpose discrepancy was 4.17e-17. These numbers test forward
replay against Warp derivatives. The tested revision predates the resident
hydraulic tangent and adjoint.

A separate test using the damped clock and FP32 Manning powers had
one of 23 components outside tolerance at 1e-4 (maximum error 6.02e-7).
At 1e-3 the maximum was 7.35e-8. Subtraction amplifies rounding in the
power operation. Use FP64 for small derivative checks and inspect a
range of perturbations before interpreting a mismatch near a switch.
The physical performance qualification retains FP32 Manning powers.

For forward prediction only, `replay(controls=trial, adaptive_on_rejection=True)`
recovers from an unstable prescribed clock by restoring the initial
checkpoint and recomputing every requested interval adaptively. Inspect
`last_replay["adaptive_retry"]`. A new clock changes the conditional
derivative, so record a fresh trajectory there before differentiating.

## Vulkan pressure operator

After an accepted projected step on a uniform square grid, call
`solver.pressure_jvp(rhs=db, east=de, north=dn)` to obtain the directional
change in the solved depth increment under the key `delta`. These inputs
perturb the assembled right hand side and the two positive face weights of
the symmetric system. Call `solver.pressure_vjp(seed)` for its transpose
action, returning `rhs`, `east` and `north`. Inputs accept scalars or raster
planes. Both actions return `residual_fraction` and preserve accepted state.

The timestep, pressure graph and branch decisions stay fixed. An absent
link has zero sensitivity. Use `solver.pressure_system()` only for
diagnostics. The next explicit step, a restore or a control update
invalidates this workspace. Recompute the projected step before reuse.
These calls differentiate the assembled coefficients. For a calibration
gradient use the trajectory interface below.

## Native Vulkan trajectory derivatives

Use a dense Hancock plan. For global semi-implicit pressure, set
`implicit_gravity=True, local_switching=False` on a uniform square grid.
Use `local_switching=True` for a moving explicit band within the same
pressure step. Prepare the linearized solver before the first advance.

```python
with solver.record_trajectory(rows, linearize=True, checkpoint_budget=2) as track:
    predictions = track.predictions.copy()
    tangent = track.jvp(direction)
    gradient = track.vjp(weights, fields=direction)
```

The worker differentiates source splitting, friction, reconstruction,
contact fluxes, gravity, donor limiting, momentum correction and the
accepted state update. Projected steps solve
`A du = db - dA u` and `A w = seed` with a true residual check.
The two passes share the hydraulic trial code. The reverse pass rebuilds
bounded blocks of accepted states from checkpoints. The operator acts
on native arrays including initial conservative state, bed, Manning
roughness, rain, spatial multipliers, prescribed losses, exponential
infiltration and stage series where present. Observations can include
cell components, soil water, face flux and cumulative face volume.

For passive links, request `structure_volume` or `structure_discharge`
by opening index for the **last accepted step** at each observation.
Positive flow follows the configured inlet to outlet. Use one vector in
input order per control, with the same `structure_` names as Warp.
Fields include width, height, invert_a, invert_b, crest, manning, length,
entrance, exit_loss, weir_factor, crest_length and capacity. Width sets
both dimensions of a circular opening, invert_a sets both bridge sills
and crest sets both weir sills. Use the independent fields for each
opening. For example, `track.replay(controls={"structure_width": widths})`
replaces absolute widths for a forward trial and restores the original
state afterwards. The worker recomputes signed incident ordering if
sills cross. Its derivative uses the order of the reference trajectory.
Changing endpoints, check-valve flags or opening type requires a new
plan. Pump controllers support forward execution only.

The derivative holds the accepted clock, selected pressure links, switches,
wet cells, limiters and donor branches fixed. At a branch threshold a
two-sided derivative can fail to exist. No gradient of the adaptive
decision itself is returned. Prescribed-clock instability raises an error.
Local derivatives include all ten explicit substeps, shared mean
interface discharge, signed momentum, bed force and coupling to the
pressure solve. Band membership stays fixed for differentiation.
Tiled trajectories remain forward only. See the signed-grid section
below for refined explicit and pressure trajectories.

The small regression `test_gravity_trajectory_transpose_across_method_changes`
checks a reflected wave, multiple gauges, one retained checkpoint, a
central difference and the transpose identity. On Lavapipe the 96-step
trajectory included six projected steps. Maximum directional error was
3.24e-10, transpose discrepancy 1.17e-12 and maximum interval balance
error 1.28e-13 m³. Warp's own hydraulic derivative path rejects implicit
gravity, so that comparison uses the forward solver and analytic identities.


With local switching the same test uses a 39 × 97 pressure pulse.
It samples the band, both interfaces and the surrounding water.
The ten accepted steps include one local projection. On Lavapipe the
transpose difference was 3.5e-18. Directional differences at perturbations
1e-5, 1e-6 and 3e-7 were 3.55e-5, 8.91e-8 and 4.32e-9 respectively.
Perturbations that change the limiter are unsuitable for a central
difference check on the original trajectory.

On the physical GTX 1050 the same pulse took 16.51 ms in forward
intervals, including one rejected trial and 32 pressure sweeps. The
maximum water imbalance was 9.10e-13 m³. The transpose discrepancy
was 3.47e-18 and directional error at 3e-7 was 4.63e-9.

### Elevation trials

For a dense Vulkan trajectory prepared with `linearize=True`, use
`track.replay(controls={"bed": z})` with a finite signed array of
shape (ny, nx). This holds the starting depth and momentum fixed.
It restores the original elevations on success or failure. The wet
mask, boundary types, stage elevations and knot times are unchanged.
For derivatives use `track.jvp({"bed": dz})` and
`track.vjp(weights, fields=["bed"])`. The adjoint returns a flat
array in cell order. An observation offset remains a constant. For
variable-bed observations use [the stage gauge](#water-level-with-a-fitted-terrain).
It includes the bed term in both derivative directions automatically.

The local pressure pulse on Lavapipe uploaded 30,456 bytes for one
3,783-cell bed direction including two replay intervals. It yielded
a transpose error of 2.22e-16 and maximum central difference error
1.18e-8 at step 1e-7. At step 3e-7 this direction gave 1.83e-6.
Check the active branch and perturbation scale before using these
actions for calibration.

### Sparse gauge histories

The Vulkan trajectory groups observations between saved checkpoints.
`reverse_intervals` counts worker reverse requests and
`reverse_replay_steps` counts reconstructed timesteps including
prefixes. The scratch limit comes from the installed worker. Multiple
gauge rows, duplicate cells and groups split inside a checkpoint
interval all retain their original time and weight. Dense observations
can still use the single-time seed interface.

A software Vulkan work-count check on a 7 × 31 mesh used 48 observation
times, eight samples per time and two saved checkpoints. At 48 accepted
steps the reverse pass reconstructed 64 steps, down from 825 with
individual requests. Uploads fell from 20,080 to 7,040 bytes and
downloads from 58,312 to 8,680 bytes. Manning, rain and initial-state
gradients were identical. The pressure variant used 214 accepted steps
including 26 pressure steps, with a transpose discrepancy of 1.35e-12.
These checks measure repeated work and transfer counts. They do not
measure physical GPU speed.

### Native stage and free-face options

The installed direct Vulkan and Rust workers support dense hydraulic
actions for `stage_boundary_momentum="discharge_extrapolation"` and
`"characteristic"` as well as the default velocity extrapolation. The
characteristic law differentiates the outgoing invariant and the active
sonic or imposed-stage branch. A supercritical outlet ignores the imposed
stage. Supercritical inflow and wetting a dry cell by stage alone require
additional information and raise an error. Use explicit Hancock for
`flux_scheme="low_froude_hll"` or `free_boundary_reconstruction="constant"`.
The pressure path retains one-sided reconstruction and contact HLL.

`test_native_face_options_derivatives` probes initial state, terrain and
both exterior x-face stages against central differences and a transpose
identity on the accepted clock. Branch changes at a dry threshold, a
sonic limit or a flow reversal are outside that linearisation.

The direct uniform worker also implements the routed contact option
described above, including the derivative of unmet demand with respect
to first uptake. Dry hyetograph knots are retained for timing and
subsequent parameter updates. Keep forcing times fixed during replay.

### Reusing accepted states

On workers reporting `surface_retained_tape`, run the VJP immediately
after forward recording to reuse accepted inputs. On a 7 × 11 software
Vulkan check, the four-step and 16-step cases needed zero forward
replays, while the corresponding VJPs following a tangent required
four and 16. With the earlier 16-state limit, 48 steps with two roots
needed 40 replays and 214 steps with four roots needed 418. Both now
fit the default history on this small grid and used zero replays.
Gradients agreed with forced recomputation. With a deliberate 19-state
limit the 43-step two-root case needed 26 replays, with a transpose
difference of 2.8e-17. These are work counts. The reverse kernels still
reconstruct fluxes, assess the pressure residual and apply the transpose.

The tape belongs to its original checkpoint and accepted clock. Replacing
the control fields and accepting the same dt sequence does not make an
old tape valid. The worker replays missing blocks using the shared
binomial checkpoint scheduler. The default tape budget is 64 MiB with
a minimum of one state. For large cases, reserve more only when there
is headroom for state, workspaces and checkpoints. Before preparation
set `DW_VK_SURFACE_TAPE_MIB` and check the actual `surface_tape_steps`
reported by the installed worker. A reverse command still processes at
most 16 states. The default history holds up to 4,096 steps. Set
`DW_VK_SURFACE_TAPE_STEPS` to a lower limit to exercise bounded replay.
GPU Execution 4874bf0582010a259a1504b583f7c0c31a251da3 also accepts
a larger limit within the MiB budget. Each clock transfer remains at
most 4,096 steps. The worker can reuse an exact suffix across transfers
and reconstruct missing inputs in bounded windows. The [six-week
channel](benchmarks/weekly_gtx1050.md#multi-day-adjoint-and-memory-qualification)
compares one week of device history with all 60,480 states retained.

### Fitting through a pressure solve

Run the [pressure calibration](benchmarks/pressure_calibration.py) from
the FloodWarp checkout with the same optional Model Optimizers module
as the [Orton Bradley inverse problem](examples/orton_bradley/README.md).
Use GPU Execution 87665bcbd235c3ca4af2883acc8c50797a1483bb or later.

```python
from benchmarks.pressure_calibration import fit_pool
result = fit_pool("vulkan:0", iterations=30)
```

The target is a smooth circulating pool with 1,152 cells. All 12 accepted
steps project gravity. A change to the clock or pressure count fails the
experiment. Fit 15 log Manning and 15 log infiltration multipliers to
three conservative components at 40 locations at 1.56 and 3.12 s. The
24 other locations at 4.68 s have zero objective weight. A factor of
10⁶ scales training residuals in their respective SI units. The target
fields are continuous functions independent of the control mesh.

Four-thread Rust CPU and software Vulkan reached a training sum of
squares of 39.953 from 6,185.935 after 30 updates and 33 evaluations.
Held depth RMS fell from 2.09 to 0.215 µm. RMS errors in the two log
fields fell from 0.100 and 0.177 to 0.026 and 0.030 respectively. The
largest water residual was 1.14e-12 m³. The four-thread fit took 4.52 s
with median forward and reverse calls of 11.9 and 128.4 ms. One saved
root required 78 reconstructed steps per CPU gradient and zero with
the 16-state Vulkan tape. Both optimisations reached the iteration
limit. Synthetic recovery on this short fixed trajectory leaves
identifiability under field conditions open.

[GTX 1050 measurements](benchmarks/pressure_calibration_gtx1050.json)
on FloodWarp 2caebd22 with the coherent pressure direction fix in
GPU-execution reproduce the same objective, held errors and iteration
limit. Median rebind, forward, reverse and projection times were 1.75,
20.55, 19.90 and 0.29 ms. All 33 evaluations together spent 1.535 s
in these operations. Elapsed optimisation was 141.6 s including
deliberate cooling between evaluations. This result demonstrates
tape reuse and gradient cost on a small problem. It cannot establish
sustained optimisation throughput.

### Gradients at replacement controls

Use an accepted reference trajectory when multiple optimisation evaluations need
the same observation times and timesteps. Supply physical values in the units
of the model setters. Directions and adjoints use the same conventions as the
reference trajectory.

```python
with solver.record_trajectory(rows, checkpoint_budget=2, linearize=True) as reference:
    with reference.linearized_trial({"manning": trial_n}) as trial:
        residual = trial.predictions - measured
        gradient = trial.vjp(weights**2 * residual, fields=["manning"])
        prediction_direction = trial.jvp({"manning": direction})
```

The inner context owns fresh checkpoints at the replacement fields. It restores
the live hydraulic state on exit, including exceptions. The original trajectory
and its saved states remain available. Budget for both sets of checkpoints
and the live state while a trial is open. A recent direct Vulkan worker also
retains the trial's accepted states on the bounded reverse tape. Run the first
VJP before other replays to reuse those states.

Each trial recomputes the hydraulic branches for its own controls. It holds the
accepted clock fixed. An unstable proposal fails the trial. For forward-only
experiments, `reference.replay(controls=values, adaptive_on_rejection=True)`
can instead recover adaptively. Record a new reference before differentiating
on a changed clock.

### Water level with a fitted terrain

For a native structured trajectory use `Observation(time, ids, "stage")`
for water level at cell centres. A gauge with scale *a* and offset *b*
returns *a* (depth + bed) + *b*. At zero depth this returns the scaled
bed elevation. Exclude dry observations if the instrument has no valid
reading there. The observation does not select wet nodes dynamically.

The worker gathers the bed from the same checkpoint as the depth. The
tangent uses both the simulated depth response and the direct elevation
direction. The transpose sends the scaled seed to both planes, including
when several instruments share a cell. For example, a uniform datum shift
on a closed flat pool leaves depth invariant and raises the stage by that
shift. Using a constant observation offset for the original elevation
would omit that contribution. The original fixed-offset recipe is still
appropriate for a known, fixed terrain.

The smooth pressure fit in `benchmarks.pressure_calibration.fit_pool`
accepts `fixed_clock=True`. It records the clock once at unit multipliers
and computes every objective and gradient on that schedule. `clock_setup_s`
is separate from synthetic target generation. The evaluation timings
split control replacement, hydraulic forward and reverse, parameter
projection and restoration of the prior. The adaptive mode remains
available for comparison.

## Signed-grid Vulkan derivatives

For single-rate Hancock on a local mesh, create the solver with
`create_local_solver(grid, device="vulkan:0")`. Add `implicit_gravity=True`
and optionally a boolean `pressure_mask` to project the channel. Set the initial
water and momentum, source rates and boundary conditions as usual.
The direct release worker accepts the same physical controls and
observation rows as the [Rust CPU implementation](docs/rust_cpu.md).
Here `cells` and `faces` are integer arrays and `dn` is a perturbation
in Manning n in leaf order.

```python
from floodwarp.hydraulic_adjoint import Observation

rows = [Observation(0.5, cells, "stage"), Observation(1., faces, "volume")]
with solver.record_trajectory(rows, checkpoint_budget=4) as op:
    print(op.diagnostics["adapter"])
    change = op.jvp({"manning": dn})
    gradient = op.vjp(op.predictions - observed, fields=("manning",))
    with op.linearized_trial({"manning": trial_n}) as trial:
        trial_predictions = trial.predictions.copy()
```

Use `q` for an n by 3 initial state, `bed`, `manning`, `rain` and
`infil` for leaf fields and `boundary` for physical exterior controls
in `op.boundary` order. Stage is in metres, inlet discharge in m³/s per
face and normal-depth slope dimensionless. A rating also changes with
Manning n. Rain, infiltration, boundary inflow and outflow observations
are cumulative cell volumes. Face volume is signed from left to right
and accumulates across observation windows. Duplicate gauges add their
reverse weights. Trial values replace absolute controls.

Observation times and the accepted clock stay fixed. Wet/dry decisions,
positivity branches and limiter selection use each trial's primal
state. Gradients are local to those choices. A trial that violates CFL
raises an error. Start a fresh adaptive trajectory outside the derivative
call if a new clock is needed. The live model remains unchanged.
The budget includes the root. A smaller budget increases recomputation.
Use a realistic `max_steps` to limit clock allocation.

Both `pressure_preconditioner="packed"` and `"diagonal"` use the
converged pressure equation. Tangents include changes in conductance and
provisional face discharge. The reverse uses the same symmetric operator,
including area scaling on unequal leaves. The active pressure faces and
viscosity branches are fixed at the current trial. Inspect
`pressure_solves`, `pressure_iterations` and `pressure_max_residual_ratio`
in the trajectory and each action's diagnostics. Action totals include
any primal replay. Signed-grid subcycling and automatic switching currently
support forward execution only.

Run `benchmarks.rust_local_actions.measure("vulkan:0")` on a physical
adapter to check the prepared 304,552-leaf river. Use `"rust:cpu"`
for the four-thread reference. The two devices must use the same
outputs and forcing. The short check covers initial baseflow.

For regional Manning calibration use `trial.vjp(seed, fields=["manning"])`.
Current direct workers download only the requested planes and any
boundary gradients needed by the normal-depth chain rule. Older workers
send the full result. The transpose calculation and derivative
conventions are the same. On the 304,552-leaf projected river, Manning
and boundary values used 2.45 MB per action versus 17.07 MB for the
full result. Five alternating calls returned identical Manning gradients.
See the [transfer receipt](https://github.com/pdurney93/Gpu-execution/blob/058fd3e02f1a07a7233e54ae7feb2bedde6a4ba2/platform/results/surface-gtx1050/leaf-gradient-selection.json)
and the [spatial inverse problems](benchmarks/leaf_gtx1050.md#regional-pressure-derivatives-and-fit).

### Refined river history and cost

The [physical GTX 1050 run](benchmarks/leaf_adjoint_gtx1050.json)
covers eight accepted steps, 12,400 outputs and no rejections. Both
builds gave the same tangent norm of 1.457555 and directional
derivative 1.002204, matching the [four-thread CPU reference](benchmarks/rust_local_actions.json).
The CPU reference ran on a different host. The maximum transpose
difference across the GPU runs was 3.11e-15.

| Elapsed time in ms | Checkpoint replay | Retained history |
|---|---:|---:|
| Record, worker | 73.4 | 69.3 |
| Fixed replay, worker | 55.3 | 55.9 |
| Tangent, public call | 159.6 | 128.4 |
| Reverse, worker | 269.1 | 236.6 |
| Reverse, public call | 284.2 | 265.3 |

The new plan used 3.91 s of preparation, 3.62 s in pipelines.
Device allocation for reverse rose from 485 to 522 MB. The default
64 MiB ring held nine states, enough to consume all eight in one
reverse submission. The previous worker needed ten extra forward
steps. Numerical comparison and work counts provide stronger evidence
than small elapsed differences on this thermally constrained GPU.

The direct worker shares the structured settings
`DW_VK_SURFACE_TAPE_MIB` and `DW_VK_SURFACE_TAPE_STEPS`. The ring is
bounded independently of the checkpoint count and always reserves one
state. The reverse diagnostics include `tape_steps`, `retained_steps`,
`additional_forward_steps` and `hydraulic_batches`. A batch counts
hydraulic work, excluding sparse readbacks, checkpoint copies and
control uploads. Changing a control invalidates the previous history.
A fresh trial or tangent can supply the history at the new controls.


The signed worker can also save the first cuts of the checkpoint
schedule during `linearized_trial`. Request `trial.vjp` directly after
recording to use them. Only exact matching controls and the same
checkpoint budget can use those cuts. The next forward, tangent or
failed action discards them. See [the 32-step projected fit](benchmarks/leaf_gtx1050.md#longer-pressure-trials).
