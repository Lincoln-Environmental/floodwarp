# Coarse local-inertial routing derivatives

Use a dedicated FP64 `LocalInertialSolver`. The public adaptive run advances
the solver, records the accepted time grid and evaluates the observations.
Keep forcing arrays, masks, properties and options immutable afterwards.

```python
from floodwarp.local_inertial_adjoint import LocalInertialLinearization, Observation

rows = [Observation(30., [31, 43]), Observation(65., [32], "qx", scale=float(solver.dy))]
path = LocalInertialLinearization(solver, rows, checkpoint_budget=6)
change = path.jvp({"manning_n": direction})
loss, gradient = path.objective_gradient(targets, weights, fields=["manning_n"])
```

Node IDs are flat row-major indices in the **native** cell, x-face or
y-face raster. Controls retain their native array shapes. Set `offset` to
bed elevation for stage on a fixed bed and multiply depth by cell area
for volume. Multiply normal face discharge per width by the transverse
spacing for total discharge. Repeated observations accumulate in reverse.
Use `sample` for serial extraction of other rows at recorded output times.

|Role|Native fields|
|---|---|
|Initial state and outputs|`water_depth`, `qx`, `qy`, `cumulative_infiltration`, `infiltration_cap_remaining_m`|
|Opt-in volume outputs|`cumulative_net_qx_volume_m3`, `cumulative_net_qy_volume_m3`, and corresponding `abs` fields where enabled|
|Last accepted uptake|`applied_infil` with per-step accounting|
|Fixed-time forcing and properties|`bed_elevation`, `manning_n`, `boundary_stage_qx`, `boundary_stage_qy`, `rainfall_rate`, `other_source_rate`, `additional_source_rate`|
|Series controls|`rain_rates`, `rainfall_spatial_multiplier`, `levels_x`, `levels_y`|
|Constant, exponential or Green–Ampt|`infiltration_capacity`, or `infiltration_f0`, `infiltration_fd`, `infiltration_k`, or `green_ampt_ks`, `green_ampt_psi`, `green_ampt_delta_theta`|

Pass `device_loop=True` for an interval advanced by the public device loop.
The optional `rainfall_hyetograph`, `stage_series_qx` and `stage_series_qy`
arguments also select this path. Rain replaces the fixed rate and uses the
solver's multiplier. Prescribed stages use midpoint interpolation, retaining
the solver's separate FREE-face values. The recording run synchronises
once per accepted step for exact schedule capture.

## Host-step hydraulic links

Use `device_loop=False` and fixed forcing arrays for a solver with native
structures. The production local-inertial device loop does not implement
these transfers. Signed `structure_volume` is the accepted transfer in
the last step, after sharing available storage among all outgoing links.
`structure_requested_discharge` is the signed pre-limit rate reported by
the solver. Link observations and controls use input order.

Prefix each continuous control with `structure_`. Use `width` for a
circular diameter and `invert_a` for a bridge's shared opening level.
Other applicable fields are `height`, `invert_b`, `length`, `manning`,
`entrance`, `exit_loss`, `crest`, `crest_length`, `weir_factor` and
`capacity`. The weir factor includes the gravity-dependent multiplier.
Use zero directions for inapplicable record fields. Endpoint indices,
opening type and one-way constraints are fixed. Under a binding donor
limit the available volume and all outgoing requests affect the transfer.
The reverse sweep preserves the routed depth and pre-clamp depth for the
same roundoff correction as the accepted solver.

## Discrete derivative

Replay reuses the installed momentum functions, outflow factors, staggered
donor kernels, source law and continuity update. The template transformation
specialises directional and reverse operations on those installed kernels.
The donor factors use one reusable raster and separate face updates. This
preserves the pre-limit values required for the transpose. The Green–Ampt
path uses the converged implicit source derivative described in
[GREEN_AMPT_ADJOINT.md](GREEN_AMPT_ADJOINT.md), accumulating the source
and momentum contributions to the entry state. Sources can precede or
follow momentum. Committed fluxes feed the after-momentum water cap.

Checkpoint slots retain the prognostic fields. Only the first slot needs
the initial cumulative face volumes because the ledgers are additive.
The reverse sweep reuses the full-SWE binomial scheduler. Prefix replay
copies primal values without copying or discarding the incoming adjoint.
Storage is proportional to the checkpoint budget times raster size, plus
one workspace, the scalar schedule, interpolation intervals and outputs.

Products condition on accepted time steps, interpolation segments, masks
and active branches. Time-step selection, controller state and topology are
fixed. Check both sides of near ties in face elevation, flow sign, free
outflow and storage availability. No physical acceptance check is relaxed.
This path excludes subgrid geometry, local time stepping,
non-FP64 arithmetic and custom closures. CUDA is unverified.

## Verification

Run `python -m pytest -q tests/test_local_inertial_adjoint.py tests/test_green_ampt_adjoint.py`
and `python benchmarks/local_inertial_adjoint.py`. Warp 1.17 CPU passed
13 tests, with two CUDA skips. Cases include a masked domain, strongly
draining faces, stage boundaries, multi-interval volume observations and
four infiltration laws. A pipe and weir sharing a donor plus a reverse-flow
bridge gave 1.14e-10 maximum relative directional error across two perturbations
and limited/unlimited cases. Replay was exact. Repeated reverse sweeps remained
identical after a shorter view refreshed shared checkpoints.

A variable rain and boundary-stage case took 35 steps with the default
profile and 34 with the ACC profile. At perturbation 1e-4 the directional
errors against independently perturbed public fixed-step runs were 2.11e-10
and 2.51e-10. Letting the stage-variation controller reselect the steps
changed the derivatives by 7.16% and 9.70% relative to the adaptive
differences. This is material for calibration. In the no-infiltration
case a near tie gave 2.89e-7 error at 1e-4 and 8.51e-11 at 3e-5.

Warm single-run CPU measurements on a two-second channel with dry banks,
a stage inlet, rainfall and Green–Ampt. Each cell has one adjustable
Manning value. Both cases used 50 accepted steps, six checkpoints, 67
additional prefix replays and 800 bytes for the time schedule.

|Cells|Build s|Forward s|JVP s|VJP s|Forward, recording and VJP s|Checkpoint MB|Peak RSS MiB|Relative FD error|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|4,096|.0208|.1399|.1672|.3756|.5078|.991|210.5|7.86e-9|
|16,384|.0795|.4758|.6682|1.6615|2.1656|3.948|230.3|5.63e-9|

Peak RSS includes Warp and earlier cases. These short CPU runs establish
the observed costs on this channel only.
