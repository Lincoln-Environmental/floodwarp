# Native transient transport products

Import `TransportStep` from `floodwarp.transport_adjoint`. The entry point accepts
an initialised FP64 Warp `TransientTransportSolver` and one water interval.
The trial uses the production forward backend and leaves its accepted fields
and clock unchanged. Use a dedicated solver and immutable forcing for the
duration of the calculation. The implicit step shares the backend Krylov
workspace, so concurrent products on the same solver are unsupported.

```python
import numpy as np
from floodwarp.transport_adjoint import TransportStep

step = TransportStep.from_interval(solver, interval)
direction = {"mass": np.ones(step.n)}
d_concentration = step.jvp(direction)["concentration"].numpy().copy()
mask = np.zeros(step.n)
mask[well_cell] = 1.0
gradient = step.vjp({"concentration": mask})
d_well_d_mass = gradient["mass"].numpy().copy()
objective, gradient = step.objective_gradient(
    {"concentration": np.full(step.n, measured)}, {"concentration": mask}
)
```

`values` contains the trial endpoint. Products return borrowed Warp arrays.
Copy any result needed after the next product of the same kind. Inputs may
be same-device FP64 arrays or matching NumPy fields in native flattened
order. Unknown names raise an error. Omitted directions and observation
weights are zero. The objective is half the sum of squared weighted errors,
with weight fields supplied for each selected output. Finite targets are
required even where the supplied weight is zero.

## Independent variables

- `mass` is entering cell inventory, including any dry stock. `water` and
  `candidate_water` are entering and ending physical water volumes. Given
  entering wet concentration C and water W, supply dM = W dC + C dW.
- Stage controls are `source` (injected mass per time plus loading),
  `extraction` (water removed per time), `water_flow` (signed volumetric
  face rate), `inflow` (boundary concentration), `coefficients` and `offset`
  (the prepared dispersive flux stencil and affine term). Prefix each key
  with `start_` or `end_`. Use `step.inputs` for shapes and available keys.
  A constant source in SSPRK2 enters both stages. Sum those two VJP fields
  for the corresponding rate gradient. Face ordering is x, then y, then z.
- Backward Euler uses only ending stage rates. A wet/dry event selects the
  production implicit upwind step even when SSPRK2 is configured. The
  reported concentration is zero in dry cells. The conservative inventory
  can remain nonzero.

## Numerical contract

SSPRK2 differentiates both Euler stages, upwind or MUSCL reconstruction,
the selected monotonised central slope, the nonnegative trace bound,
outgoing-mass donor factors and the final inventory blend. Warp transposes
linear direction kernels. The implementation uses no coloured probing.
Backward Euler solves A dc = db - (dA)c at the converged auxiliary state.
The reverse solve uses transposes of the native face flux and transient
action kernels. The CPU tangent uses a frozen copy of the packed levels.
The adjoint transposes each level, including the donor links. Both directions
retain diagonal scaling when it was selected for the forward solve. Both use
the production restarted FGMRES. Inspect `step.metrics` and, for implicit
products, `step.implicit.info` for iteration counts and true residuals.
Failure to converge raises an exception.

Derivatives hold grid geometry, active mask, dry/retained rows, dispersion
sparsity, duration and branch choices fixed. At zero flow the left donor is
selected. A flat or sign-changing reconstruction has zero slope derivative.
Ties are branch derivatives and can differ from a two-sided perturbation.
A required substep or unsupported precision fails explicitly.

The generic interval interface takes already assembled coefficients. Changes
to dispersion and water content must include the derivative of face
conductance. For example, the test independently differentiates the harmonic
mean on an isotropic grid. There is no automatic conversion from hydraulic
model controls to receipt derivatives in this interface. Tests in
`tests/test_transport_adjoint.py` compare against independent accepted
native runs with two perturbation sizes, both advection schemes, backward
Euler, an active donor limiter and dry inventory events. These were verified
on Warp CPU with FP64. CUDA was unavailable.

## FloodWarp receipt and sediment products

`SedimentStep.from_interval(sediment, interval, bed_shear_stress=tau)`
uses the supplied shear and differentiates both finite-bed exchange
half-steps around the transport operator. Additional independent variables
are `bed_mass` (cell mass), `settling_volume_rate` (settling velocity times
near-bed factor times cell area), `bed_shear`, `critical_shear_stress` and
`erosion_coefficient`. Ending bed mass, gross erosion and deposition are
available. The derivative of bed exhaustion follows the implicit stock-hit
condition. Settling uses the continuous one-sided limit at zero rate.
Dry cells deposit all suspended mass, and the erosion derivative vanishes
below or at the threshold.

For FV1, Hancock or FV2 with a matching tracer, the following interface
also differentiates the native water update, accepted volume transfers,
rainfall, infiltration, endpoint-average Manning shear and filtration.

```python
from floodwarp.transport_adjoint import SurfaceTransportStep, SurfaceTransportTrajectory

one = SurfaceTransportStep(hydraulics, tracer, remaining_time=0.01)
window = SurfaceTransportTrajectory(
    hydraulics, tracer, end_time=hydraulics.time + 0.15, checkpoint_budget=3
)
direction = {"manning": np.full(window.n, 1.e-4)}
terminal = window.jvp(direction)
roughness_gradient = window.vjp({"concentration": mask})["manning"]
print(window.diagnostics)
```

The single-step input is entering `concentration` unless `mass_input=True`.
The trajectory always uses entering `mass` to propagate dry stock. State
fields `q` and `soil` are the native conservative water state and cumulative
infiltration. Hydraulic forcings and tracer control fields are shared
throughout the window. Infiltration transmission accepts a scalar or
spatial field. Sum its cell derivatives for the scalar gradient. The terminal outputs
are mass, concentration and, for sediment, bed mass.

For mixed observations, use the hydraulic `Observation` interface.
Supply `mass`, `concentration` and, for sediment, `bed_mass` alongside the
hydraulic keys `q`, `soil`, `volume_x`, `volume_y`, `flux_x` and `flux_y`.
Each distinct time ends an actual forward interval. Predictions, tangents
and reverse weights use the supplied row order, including duplicate rows.

```python
from floodwarp.transport_adjoint import Observation

rows = [Observation(0.012, [1, 4], "concentration"),
        Observation(0.065, [5], "q"), Observation(0.065, [2], "volume_x")]
op = SurfaceTransportTrajectory(hydraulics, tracer, end_time=0.065, observations=rows)
gradient = op.vjp([1., 0., 0., 0.])
grid = op.sample([Observation(0.012, np.arange(op.n), "q")])
depth_response = grid.jvp(direction)
```

Sample views reuse the same schedule and checkpoints serially at registered
times. They gather only the requested cells. Integrated face volumes are
accumulated separately from the per-step transfers into the tracer equation.
A CPU regression checks mixed water and tracer rows against independent
solute and sediment runs at two perturbation sizes.

The trajectory stores the accepted duration and remaining-time cap for each
step, plus at most the specified number of joint water/transport checkpoint
pairs. A binomial schedule restores entry states and verifies recomputed
durations. One native hydraulic step workspace serves the full clock, including
serial observation views. The trajectory also reuses a dedicated native
rollback slot. `hydraulic_schedule_bytes` and `hydraulic_workspace_bytes`
report the resident device schedule and the step's work arrays separately.
The tracer linearisation holds one trial at a time. `replay()`
repeats the native transactions. `prefix_replays` counts additional public
transactions during reverse propagation, separate from one linearisation
per accepted step. `checkpoint_device_bytes` covers owned checkpoint arrays,
excluding solver workspaces and host metadata. Only the accepted sequence
is differentiated. CFL choices, rollback decisions and acceptance switches
are fixed. The caller must keep the dedicated solvers and their inputs
unchanged between products. Calls restore both entry states.

For nonzero horizontal dispersion, pass the physical scalar or tensor
to `dispersion`. The products expose cell fields `dispersion_xx`,
`dispersion_yy` and symmetric `dispersion_xy`. An isotropic direction
supplies the same perturbation to both diagonals. Face derivatives include
water volume in the effective tensor, harmonic normal resistance and
transverse gradient corrections. Closed faces and zero normal conductivity
select the inactive branch. Check perturbations that switch these branches.

The trajectory records accepted tracer clocks within water steps. When a
receipt subdivides, its rates stay fixed and each tracer stage interpolates
water volume from the two hydraulic endpoints. The reverse sweep distributes
both stage water cotangents to the endpoints. It replays substeps with the
same checkpoint limit for temporary tracer-only states, independently of
the retained paired states. Inspect `transport_steps`, `transport_prefix_replays`,
`transport_checkpoints` and `transport_checkpoint_device_bytes` for those
counts and peak additional checkpoint storage. Use the trajectory for
subcycling. The standalone step requires one accepted tracer update.

For time-dependent prescribed stages on FV1, supply `stage_series={"x":
(times, levels)}` to the trajectory. The axis can be `x`, `y` or both.
FV1 interpolates at each step start and stops at each knot. On Hancock and
FV2, call the hydraulic solver's `set_stage_series` before creating the
trajectory. Those methods sample the midpoint or the Runge–Kutta stages.
Use `levels_x` and `levels_y` for knot directions. Static stage fields are
`stages_x` and `stages_y`. Pass `inflow_concentrations` by physical side.
The `inflow` direction and adjoint use flattened face order. For example,

```python
direction = np.zeros(window.face_count)
direction[window.side_face_indices["xmin"]] = 1.
response = window.jvp({"inflow": direction})
```

Only specify `inflow` when side concentrations were supplied. The trajectory
replays FV2 stage-reversal retries and verifies the accepted branch. Supply
a dedicated solver without hydraulic structures or prescribed dispersive
concentration boundaries. The older `FV1TransportStep` and
`FV1TransportTrajectory` names are aliases. This path supports one solute
or sediment consumer. Soil feedback, sediment-driven bed changes and
particle or random-walk derivatives are outside this chain. This is a
one-way native water-to-tracer derivative. The generic interval interface
above remains available for prescribed dispersion stencils.

## CPU verification

The forced open-channel test compares independent full-forward concentration
differences and tangent–adjoint products for sparse FV1, sparse and hybrid
Hancock and dynamic FV2. It perturbs both stage levels and the incoming
constituent concentration, plus the hydraulic and tracer controls.

Run the three transport test files and the benchmark with the package installed.

```sh
python -m pytest -q tests/test_transport_adjoint.py tests/test_sediment_adjoint.py tests/test_fv1_transport_adjoint.py
python benchmarks/transport_adjoint.py
python benchmarks/transport_adjoint.py --sediment
python benchmarks/transport_adjoint.py --implicit
python benchmarks/transport_adjoint.py --sediment --nx 32 --ny 16 --repeats 2 --end-time 0.15 --checkpoint-budget 3
```

The CPU run used Warp 1.17.0, a wet sloping bed, sparse FV1 hydraulics,
rainfall and infiltration. The directional comparison perturbs Manning
roughness and entering concentration independently in fresh full forward
transactions. The first three rows have 4,608 cells and 9,216 adjustable
values. The last has 512 cells, 1,024 adjustable values and eight steps.
All times are milliseconds. The prepared forward excludes construction and
first-use geometry setup. Cached VJP excludes linearisation. Full gradient
includes linearisation, forward, weighted residual and reverse application.

| Consumer | Construction | First forward | Prepared forward | JVP | VJP | Full gradient | Relative directional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSPRK2 solute | 68.0 | 589.6 | 21.51 | 8.72 | 13.60 | 53.99 | 1.54e-9 |
| SSPRK2 sediment | 46.4 | 506.2 | 23.00 | 7.38 | 14.02 | 68.46 | 1.98e-9 |
| Backward Euler solute | 91.0 | 562.1 | 27.79 | 17.32 | 19.91 | 65.01 | 1.84e-9 |
| Eight-step sediment | 7.9 | 101.6 | 51.60 | 140.13 | 182.83 | 213.89 | 8.47e-9 |

The eight-step reverse pass used three checkpoints (508,344 bytes), 128
schedule bytes and 11 extra prefix transactions. Peak process RSS was
248,516 KiB on Linux, including the runtime and independent forward
comparisons. These FV1 timings predate hydraulic workspace reuse.
Preparing a local transport linearisation still incurs allocation overhead. These short CPU runs establish correctness and
illustrate costs. They do not establish long-horizon or GPU throughput.


### Hydraulic workspace reuse and tracer subcycling

The following CPU commands use the same wet slope, horizontal dispersion
0.002 m²/s, 512 cells, 1,024 adjustable values and three paired checkpoints.

```sh
python benchmarks/transport_adjoint.py --hydraulics hancock --mode hybrid --sediment --nx 32 --ny 16 --repeats 2 --end-time .15 --checkpoint-budget 3 --dispersion .002
python benchmarks/transport_adjoint.py --hydraulics fv2 --mode dynamic --nx 32 --ny 16 --repeats 3 --end-time .075 --checkpoint-budget 3 --dispersion .002 --tracer-dt .007
```

| Case | Water / tracer steps | Prepared forward (ms) | JVP (ms) | VJP (ms) | Full gradient (ms) | Directional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid Hancock sediment, before reuse | 8 / 8 | 84.7 | 243.4 | 367.1 | 416.6 | 8.10e-9 |
| Hybrid Hancock sediment, reused | 8 / 8 | 83.9 | 254.6 | 323.1 | 442.8 | 8.10e-9 |
| Dynamic FV2 solute, reused | 4 / 12 | 91.2 | 250.5 | 280.9 | 362.7 | 5.97e-9 |

The hybrid case previously built eight hydraulic workspaces per product.
It now shares one 488,224-byte workspace across products. These short runs
show a lower median VJP time and a higher total gradient time. They provide
no evidence of an overall speedup. The reverse pass replayed 11 extra
paired steps and retained 508,560 checkpoint bytes. Linux process peak RSS
was 255,084 KiB. The FV2 reverse pass replayed one extra paired step and
11 transport steps in total, including the three in that paired step.
It used 447,000 paired checkpoint bytes and up to 36,864 additional tracer
checkpoint bytes. Peak RSS was 306,844 KiB.
