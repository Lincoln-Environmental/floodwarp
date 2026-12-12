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
and cumulative face volumes, scalar schedule data per step and requested
outputs. A binomial subdivision replays prefixes. B=1 incurs quadratic work.
No step matrix is constructed. The previous CFL predictor, rejection counters
and transient scheduling metadata do not enter the hydraulic update once
the accepted times are given. The schedule uses exact start times, durations
and forcing intervals. This is a derivative replay, not a general simulation
restart. Do not change forcings or topology on a retained solver.

The public forward path can use sparse, dynamic or tiled scheduling. The
replay uses the regular per-face limiter, static active index lists where
available and regular full-grid dispatch for FV1 and tiled work. It has no
active-tile speedup. CUDA uses the same Warp kernels but has not been timed
or verified here. Accepted-step replay batches request CUDA graph capture by default after
warm-up. Set `use_cuda_graph=False` to disable it. Graph execution needs
hardware validation. The full reverse schedule remains host controlled.
Host synchronisation remains per forward step. No structure, transport,
sediment, enhanced geometry, local-inertial, Green–Ampt or research-flux
derivative is provided. The full-SWE exponential law is supported. Mixed
Manning arithmetic follows the differentiable real-arithmetic approximation
to the casts. Mixed flux and predictor options are rejected.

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

