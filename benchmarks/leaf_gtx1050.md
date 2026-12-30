# Refined river and floodplain on GTX 1050

The 304,552 leaves and 611,738 faces are the prepared six-week case at
5, 10 and 20 m. This diagnostic runs **60 simulated seconds**. Starting
from the original initial condition, apply the base record for 25 s,
the peak rainfall record for 15 s and the base record for 20 s. Read the
state and budget at each knot. Use the same FP64 inputs on all backends.

| Integration | Outer + inner steps | PCG iterations | CUDA s | Direct Vulkan s | Rust CPU s |
|---|---:|---:|---:|---:|---:|
| Explicit dense | 163 | 0 | 2.651 | 2.967 | — |
| Explicit compact when dry | 163 | 0 | 2.514 | 2.865 | 12.954 |
| Single-rate packed pressure | 118 | 691 | 4.086 | 4.291 | — |
| Two-rate packed pressure | 9 + 121 | 690 | 1.431 | 1.661 | — |
| Auto compact then two-rate | 46 + 105 | 580 | 1.346 | 1.628 | 5.663 |

Auto used 41 compact steps then five outer pressure intervals, with 105
accepted substeps. Vulkan recorded 100 rejected substeps and zero rejected
outer steps. Its worker loop took 1.414 s. Including interval work this
is 36.85 simulated s/s against CUDA's 44.58 and four-thread Rust's 10.59.
Single-rate pressure failed to repay PCG costs. The main benefit came
from subcycling. Auto's small lead over fixed two-rate on this trace
does not establish a universal crossover. Compare within each method.
Auto maximum depth difference from CUDA across three samples was
1.12e-15 m or less. All methods closed cumulative water to 1.74e-8 m³
or better. This short trace does not establish temporal convergence.

[Receipts](leaf_gtx1050.json) contain per-interval wall, read, state,
budget and transfer data where exposed. Wall covers run_device_loop
including list construction, native host mirrors and synchronisation.
It excludes case read, solver creation, forcing setters, a one-second
base warm-up followed by full restore, and subsequent state extraction.
First-use costs beyond that warm-up remain charged. Device-wide sampled free
memory includes other processes. Missing counters are unmeasured.
CUDA graphs where supported, Warp 1.17, release native workers, i7-8750H
CPU with four cores allowed. These are development measurements during
FloodWarp 1e0a7649 through 7f4cab82 and GPU-execution c8ff4b8 through
6d2f173. Earlier explicit measurements precede alignment of the outlet
power constant, two-rate trials precede narrowing the donor reserve
check to interface donors. See the longer common-clock test for revisions
after these edits.

Run from FloodWarp with the installed worker and example inputs.
Use separate RAM directories per device and adequate thermal headroom.

```sh
python -m benchmarks.floodplain_switching --diagnostic --device cuda:0 \
  --methods auto --reference auto --output /dev/shm/cuda
python -m benchmarks.floodplain_switching --diagnostic --device vulkan:0 \
  --methods auto --reference auto --reference-dir /dev/shm/cuda --output /dev/shm/vk
```

Replace both occurrences of auto per command for other methods.
Explicit uses compact outside rain unless given --dense-explicit.
For the compressed hour, replace --diagnostic by --output-seconds 20 on
both commands. This adds a common 20 s output clock and preserves all
forcing knots. Use --resume with unchanged options after interruption.
The last published checkpoint includes the hydraulic fields, clock and
cumulative accounting. Two generations protect against partial writes.

## Inner timestep prediction

[Paired trials](leaf_predictor_gtx1050.json) on GPU-execution c6035cc5
with the FloodWarp predictor binding applied to d0dde786 use the same
60 s diagnostic. Pass `subcycle_predictor="face"` when constructing
a Warp, Rust CPU or direct Vulkan local solver with a subcycle mask. This remembers the last
accepted face bound only within an output interval. If the cell proposal
exceeds the saved limit, try 95% of that limit, preserving all CFL checks.
The standard proposal remains `"cell"`.

| Proposal | Accepted inner | Rejected inner | Rain + return worker s | All intervals wall s |
|---|---:|---:|---:|---:|
| Cell | 105 | 100 | 1.608 | 1.912 |
| Face | 107 | 16 | 1.115 | 1.458 |

One run each, same release build, cooling waits outside measured
intervals. Clock variation affects the timings, especially the short
base interval. A changed substep sequence moved the largest sampled
depth by 6.62 mm, spatial RMS by up to 0.031 mm versus standard CUDA.
All three samples retained the same 1 mm inundation classification.
Maximum absolute cumulative residual stayed below 1.74e-8 m³.

A separate 3 s advancing-front check in test_leaf_front_face_prediction
on a split mesh used maximum_dt=0.005 s on Warp CPU as a temporal
reference. Depth RMSE was 2.553 mm with cell prediction and 2.269 mm
with face prediction. The 0.010 s cap differed from the 0.005 s cap by
0.310 mm RMS. This evidence covers one moving front and one short event.

## Cost-aware switching

For a local Vulkan solver with `implicit_gravity=True, auto_switch=True`
pass `switch_policy="measured"` to try the available methods on real
accepted steps. The six-week benchmark accepts `--methods auto
--switch-policy measured` on Vulkan and Rust CPU. Add
`--subcycle-predictor face` to use face feedback. The default hydraulic
policy uses occupancy and hysteresis and preserves the original clock
selection. The measured option uses wall time per simulated second.
A candidate must improve cost by 12% to displace the incumbent. Each
survey consumes simulated time. No hydraulic state is reset between
methods. At short output intervals a survey can consume the whole
window, so inspect the returned `method_samples` on Vulkan. A measured
trajectory depends on device timing. Use fixed methods for deterministic
manual replay and derivative qualification.

### Smooth wave and pool release

[Recorded costs and deviations](leaf_selection_gtx1050.json) on 128 by
32 one-metre cells with 1 m base depth, Manning 0.02 and a 1 s cap.
Call `benchmarks.leaf_selection.compare(device)` on each device separately,
with `refine=True` for `rust:cpu` and a four-core affinity. The test
restores all fields after a 0.5 s warmup and runs for 10 s. Each entry
below is one wall time in milliseconds, including native state return
or CUDA graph synchronisation. Treat the ordering of close times as
unresolved.

| Case | Method | GTX Vulkan | GTX CUDA | Rust 4 | Steps | Rust depth RMSE mm |
|---|---|---:|---:|---:|---:|---:|
| Smooth | Explicit | 66.4 | 29.5 | 76.1 | 88 | 0.043 |
| Smooth | Pressure | 59.0 | 51.8 | 98.3 | 28 | 0.133 |
| Smooth | Measured | 55.5 | — | 72.9 | 29 | 0.131 |
| Pool | Explicit | 63.6 | 35.8 | 91.9 | 106 | 1.381 |
| Pool | Pressure | 95.7 | 65.7 | 130.3 | 36 | 11.126 |
| Pool | Measured | 55.5 | — | 146.8 | 104 | 1.274 |

The initial sinusoid has 10 mm amplitude. The pool starts 300 mm higher
to the left of x = 40 m. The two measured policies followed the same
switch steps on both machines. Both tried two pressure steps and two
explicit steps, then used pressure for the smooth wave and explicit for
the pool. The CPU survey did poorly on cost. CUDA's hydraulic occupancy
rule selected pressure throughout (51.0 and 79.0 ms). Keep measured
selection opt-in. An occupancy threshold alone cannot distinguish the two
fully inundated problems.

The temporal reference is Rust explicit with a 12.5 ms cap. The 25 ms
cap differed by 0.006 and 0.259 mm RMS. CUDA and Rust fixed-method
endpoints differed by less than 2e-15 in h, hu and hv. Vulkan and Rust
matched in step counts and in maximum and RMS deviations from their own
explicit controls within 1e-13. Only aggregate deviations were saved for
Vulkan. The RMSE column uses the saved Rust states.

## One simulated hour at the common output clock

[Phase results](leaf_hour_gtx1050.json) use the compressed forcing above
with the default hydraulic switch, cell predictor and full state every
20 s. All 180 CUDA windows used graphs. This is an hour of hydraulics
on the six-week mesh, with shortened event durations.

| Phase | Simulated s | CUDA s | Vulkan s | Vulkan worker s |
|---|---:|---:|---:|---:|
| Base flow | 900 | 1.585 | 4.712 | 2.420 |
| Crest | 120 | 3.729 | 4.874 | 4.502 |
| High river | 240 | 3.833 | 5.100 | 4.397 |
| Recession | 360 | 4.688 | 6.734 | 5.629 |
| After flood | 900 | 3.355 | 7.774 | 4.924 |
| Shower | 60 | 0.614 | 0.961 | 0.761 |
| Draining | 120 | 0.796 | 1.398 | 1.067 |
| After shower | 900 | 3.163 | 7.639 | 5.063 |
| Total | 3600 | 21.761 | 39.192 | 28.763 |

CUDA led at 165.43 simulated s/s to Vulkan's 91.86. The three
channel-dominated periods account for 12.02 s of the 17.43 s gap.
The Vulkan worker excludes host mirroring, setup and IPC. Across all
windows the direct plan used 234 MB, uploaded 29.34 MB in 0.062 s,
downloaded 3.070 GB in 1.124 s and recorded 744 synchronisations.
Interval setup took 2.157 s. Forcing and accounting outside the table
took 1.064 and 0.938 s on CUDA, 0.343 and 0.789 s on Vulkan.

Both accepted 5,616 outer and 1,016 inner steps, with 969 pressure
solves and 6,785 iterations. Vulkan rejected 395 inner trials and no
outer steps. The maximum pressure residual ratio was 0.985. Maximum
sampled depth disagreement was 1.53e-13 m or less, with no difference
in sampled extent. Peak sampled depth reached 1.904 m, with 38,325 m²
of floodplain above 5 cm. The largest accumulated water budget error
was below 2.4e-7 m³ on Vulkan. These comparisons measure implementation
agreement at the output clock, without a timestep convergence claim.

FloodWarp CUDA started at 7f4cab82, resumed between windows with the
same local hydraulic kernels and the checkpoint driver subsequently
published at d0dde786. Vulkan used 49d0621f and GPU-execution fb6718f8.
First read, construction and warmup were 8.60, 2.02 and 0.47 s for CUDA
and 6.10, 0.86 and 0.53 s for Vulkan. Separate Vulkan preparation took
2.09 s including 1.74 s pipelines. Laptop cooling and checkpoint I/O
were outside the measurements. Multiple CUDA processes preclude a
continuous application wall comparison. Do not extrapolate these
throughputs to an unattended run under thermal limits.

### Output cost on the persistent channel

Run `benchmarks.leaf_gauges.channel(case, table)` with the same inputs
for 120 s of base flow and six equal output windows. Compare full fields
against depth and x-momentum at 64 cells followed by a full final state.
The [output trials](leaf_gauges_gtx1050.json) used the new host copy
routine in both runs. The first direct worker used interleaved fields
(bfdbbfa8), the second negotiated contiguous state and totals
(87665bcb plus the split reply change). Each accepted 194 steps with
no retries, identical samples, final fields and volume accounting.
Sparse output reduced downloads from 102.33 to 17.06 MB.

| Host reply | Full wall / worker s | Sparse wall / worker s |
|---|---:|---:|
| Interleaved | 0.692 / 0.285 | 0.362 / 0.270 |
| Separate | 0.534 / 0.329 | 0.505 / 0.441 |

Full output time outside the worker fell from 407 to 205 ms. Isolated
mirror copying fell from 12.7 to 3.3 ms per reply. Worker times varied
with the thermal state and device clock. These measurements support
contiguous replies and sparse sampling where the output contract allows
it. They do not establish an improvement in hydraulic kernel time.

### Cost survey on the 60 s production diagnostic

The [measured policy with face prediction](leaf_measured_gtx1050.json)
used 41 compact base steps, packed pressure during rainfall and the
first 16 s after it, then sampled explicit subcycling for the last 4 s.
Pass `--switch-policy measured --subcycle-predictor face` with the auto
diagnostic to reproduce the policy. The wall sum was 1.444 s with 1.292 s
inside the worker. This interval was too short to complete the timing
survey. A 14 ms difference from the hydraulic face trial cannot establish
a speed benefit on this laptop.

Depth and momentum matched the hydraulic face trial exactly at the
first two outputs. Switching in the final window changed the largest
local depth by 26.76 mm with 0.167 mm RMS across all leaves. Against
CUDA with the standard predictor the corresponding final differences
were 27.39 mm and 0.166 mm. The 1 mm classification matched at all
three samples. Maximum cumulative imbalance was 1.74e-8 m³ or less.
Keep the hydraulic selector as default. A timing survey changes the
simulated trajectory even when it finds no faster method.

## Replaying the crest and recession from common states

The [eight-second comparisons](leaf_pressure_gtx1050.json) use the CUDA
hour at 920 s (peak rain, 120 m³/s inflow) and 1260 s (switch to no
rain and 7.317 m³/s). Restore all conservative fields and start new
ledgers. Each measurement follows a one-second warmup and restore.
Two 4 s windows include full state exchange. Deliberate cooling pauses,
setup and budget extraction are separate. All GPU runs used the same
GTX 1050 serially in FP64, with graphs on CUDA.

| Method | Crest CUDA / Vulkan s | Recession CUDA / Vulkan s |
|---|---:|---:|
| Three levels, cell predictor | 0.339 / 0.578 | 0.260 / 0.431 |
| Three levels, face predictor | 0.290 / 0.373 | 0.221 / 0.399 |
| Diagonal, cell predictor | 0.298 / 0.385 | 0.233 / 0.298 |
| Diagonal, face predictor | 0.235 / 0.319 | 0.207 / 0.276 |

The diagonal rows use the combined Vulkan reduction. The four earlier
diagonal trials took 1.496 s in total versus 1.278 s with fusion.
The recession face trial alone was slightly slower (0.266 to 0.276 s).
The face predictor cut rejected substeps from 20 to 5 at the crest and
11 to 2 in recession. Matched CUDA and Vulkan depths agreed within
2e-15 m at both outputs. The largest absolute water imbalance was
9.61e-9 m³ or less. CUDA remained faster on these windows. Do not
assume the cheaper diagonal treatment will win on stiffer systems.

| Final depth difference vs 50 ms explicit, maximum / RMS mm | Crest | Recession |
|---|---:|---:|
| 100 ms explicit | 4.42 / 0.025 | 3.81 / 0.042 |
| Explicit, single rate or local subcycling | 15.94 / 0.103 | 18.17 / 0.190 |
| Packed pressure, single rate or local subcycling | 44.72 / 0.313 | 64.87 / 0.569 |
| Packed pressure, 500 ms outer cap | 29.39 / 0.230 | 62.91 / 0.550 |
| Packed pressure, face predictor | 45.32 / 0.317 | 65.90 / 0.566 |

The four-thread Rust reference is a refinement check with residual
temporal error. All variants agree at 5 cm, with up to three leaf
disagreements at 1 mm. Local peak discrepancies at these output times
depend on the split and hydraulic clock. They persist with single-rate
pressure and are much larger than device differences. For depth-sensitive
work compare with refined explicit integration before choosing pressure.
The cap changes the outer partition and can reduce the substep count.

Retain the hourly output files (including the saved states) from the
20 s CUDA command above. Substitute recession for crest for the second test.

```sh
python -m benchmarks.floodplain_switching --device vulkan:0 \
  --pressure-window crest --hydrograph-dir CUDAHOUR --methods packed \
  --reference packed --output BASE
python -m benchmarks.floodplain_switching --device cuda:0 \
  --pressure-window crest --hydrograph-dir CUDAHOUR --methods diagonal \
  --reference packed --reference-dir BASE --subcycle-predictor face --output CUDA
python -m benchmarks.floodplain_switching --device rust:cpu \
  --pressure-window crest --hydrograph-dir CUDAHOUR --methods explicit \
  --dense-explicit --maximum-dt 0.05 --reference packed --reference-dir BASE --output REF
```

### Fixed-clock uniform pressure calibration

[Three updates](pressure_fixed_gtx1050.json) with
`benchmarks.pressure_calibration.fit_pool("vulkan:0", iterations=3, fixed_clock=True)`
reduced the objective from 6185.935 to 664.352229. The last objective
differed by 8.63e-8 from the corresponding adaptive evaluation. Median
forward and reverse times were 26.03 and 22.39 ms over five calls.
There were no extra reverse replay steps and the largest budget error
was 9.10e-13 m³ or less. Final held-out depth RMS was 1.372 µm. This
short synthetic test checks clock reuse. Field identifiability remains open.

### Regional channel inversion on the fixed clock

[GTX 1050 receipt](leaf_river_fit_gtx1050.json) and
[four-thread reference](rust_river_fit.json). Run
`python -m benchmarks.rust_river_fit --device vulkan:0` with
[Model Optimizers](../examples/orton_bradley/README.md) installed.
Use `--device rust:cpu --optimizer scipy` for the reference driver.
Both minimise half the weighted squared error plus half the quadratic
prior. The Model Optimizers history reports both undivided terms.

This is a synthetic inverse problem on the prepared river network.
Use 51 longitudinal log Manning coefficients at 200 m spacing on
13,822 initially wet leaves. The remaining leaves retain their roughness.
Fit depth and x momentum at 512 sites, reserve 256 sites, and sample
every 0.5 s over four seconds. The initial state and inlet are known.
Explicit Hancock accepts eight steps. This experiment does not exercise
pressure, switching or floodplain inundation.

The objective fell from 10,932.59 to 0.05494 in 12 updates and 14
evaluations. The optimiser reached its iteration limit. Withheld depth
RMSE fell from 0.221 mm to 0.000093 mm and withheld momentum RMSE
from 0.001147 to 0.00000301 m²/s. The RMS log parameter error fell
from 0.0926 to 0.000557. Every fitted coefficient agreed with the
reference within 2.3e-14. This tests implementation and short-record
recoverability under identical, noiseless physics. It provides no
evidence for parameter identifiability under unknown forcing.

The Vulkan plan retained all eight states. Mean call costs were 1.04 ms
for parameter mapping, 79.65 ms for forward evaluation, 206.58 ms for the
reverse and 0.37 ms for the gradient projection. The optimiser used
4.04 s of active time and 408.12 s of thermal waits. Wall time through
optimisation was 460.69 s including construction, recording, target
generation, the dot check and waits. The final restore check was separate.
The EPYC reference ran on a different host and retained fewer states.
Use it to check the fit, without inferring a same-machine speed ratio.

### Regional pressure derivatives and fit

[Four action runs](leaf_pressure_actions_gtx1050.json) and
[pressure calibration](leaf_pressure_fit_gtx1050.json). Run
`python -m benchmarks.rust_local_actions --device vulkan:0 --integration single-diagonal --short-clock`
and repeat with `single-packed` and `rust:cpu`. The usual 0.5 s cadence
does not activate pressure at baseflow. All four runs use four 0.62 s
steps, 26,516 pressure rows, 24 primal PCG iterations, four checkpoints
and 6,200 depth, momentum and signed face-volume samples. All residual
checks passed. No trial was rejected. Timings are in milliseconds.

| Release worker on the same laptop | Recorded loop | Fixed replay loop | Public tangent | Public reverse | Absolute transpose error |
|---|---:|---:|---:|---:|---:|
| Vulkan single-packed | 77.71 | 48.73 | 112.54 | 154.04 | 6.62e-13 |
| Rust 4 threads single-packed | 153.47 | 176.35 | 589.58 | 614.25 | 6.59e-13 |
| Vulkan single-diagonal | 40.20 | 32.65 | 88.37 | 130.76 | 5.45e-14 |
| Rust 4 threads single-diagonal | 147.27 | 160.07 | 510.98 | 504.31 | 5.48e-14 |

GPU timestamps identified 12.04 ms of restriction in the three-level
tangent alone. Diagonal PCG used the same number of iterations and
avoided this work. The largest diagonal reverse kernels were predictor
and face transposes at 13.41 and 12.57 ms. The GPU retained all four
steps. The CPU recomputed three. CPU measurements use a shared machine
and predate CPU pressure packing optimisations. The receipt includes
worker preparation, transfers, iteration counts and individual timings.

**Conditional derivatives.** All four predictions agree within 1.81e-12
in native units. The mixed Manning and inlet tangent agrees to 2.40e-13
at step one, then differs by up to 1.28e-4. The last column tests each
method against its own transpose. It cannot detect a change of limiter
branch across methods. Applying the same small perturbation to the three
initial conserved variables at wet sites reduces the largest tangent
difference to 4.33e-13. This is consistent with tied branches. Use a
single solver configuration throughout an inversion. The perturbation
was a diagnostic only and was excluded from both fits.

For the projection fit, run
`python -m benchmarks.rust_river_fit --device vulkan:0 --integration single-packed`.
Use the same synthetic parameters, split and prior as above. The clock
covers only 2.48 s, so the two fits do not establish a speed ratio.
Half the combined objective fell from 2,425.59 to 0.0160 and log
parameter RMS error from 0.0926 to 0.000439. Withheld depth RMSE fell
from 0.1384 to 0.000085 mm and x momentum RMSE from 7.55e-4 to
1.71e-6 m²/s. The 12-update limit stopped the run after 14 evaluations.
Mean costs were 1.05 ms binding, 53.76 ms forward, 148.56 ms reverse
and 0.50 ms projection. Active optimisation took 2.87 s, deliberate
cooling during optimisation 116.05 s and wall time through the fit
135.94 s. All four steps were retained. The last reverse needed eight
pressure solves and 48 iterations with zero extra steps.

### Sustained baseflow with compact pressure

[Matched 60 s comparison](leaf_baseflow_gtx1050.json) on the original
304,552-leaf mesh. Keep the initial forcing for one minute and request
the complete conservative state every 20 seconds. Use
`case.solver(device, integration="single-diagonal")` for pressure or
`integration="explicit"` otherwise. Apply the first forcing record.
Warm up for 0.62 s and restore the initial state before starting the
clock. Pass `sparse=True` on both native workers and on Warp explicit.
Warp pressure uses the full hydraulic domain with the same pressure
mask. CUDA graphs were active in every interval.

| Public advance plus output, ms | Explicit | Single-rate pressure |
|---|---:|---:|
| Warp CUDA | 88.8 | 316.3 |
| Vulkan | 197.3 | 232.1 |
| Rust CPU, four threads | 380.1 | 437.5 |

Vulkan hydraulic loops took 114.4 and 120.1 ms. Each schedule read
17.05 MB per interval and uploaded only 40 bytes. Vulkan undo of the
warmup took 4.12 and 3.57 ms respectively, outside these times.
Both native workers recorded 98 explicit steps without retries, or
33 pressure steps, five retries and 454 PCG iterations. CUDA matched
the step and iteration counts. Maximum difference across all three
outputs was below 1.6e-15 for h, hu and hv. Mass residuals stayed below
3e-9 m³. The receipt includes setup, transfer and sampling costs.
The four-thread timings include contention on the shared laptop.

Against a separate 600-step explicit CUDA control capped at 0.1 s,
final depth RMS errors were 0.158 mm explicit and 0.163 mm pressure.
Maximum errors were 4.49 and 5.16 mm. At 5 cm the explicit wet set
matched the reference and pressure changed four classifications.
Prefer compact explicit for this baseflow. Pressure can reduce the
number of accepted steps without reducing time per simulated second.

### Longer pressure trials

The [matched checkpoint comparison](https://github.com/pdurney93/Gpu-execution/blob/11e473294e9dc17ad7e2749b071401afc507ecee/platform/results/surface-gtx1050/leaf-forward-checkpoints.json)
used 32 steps, 768 sites and a four-checkpoint budget. The default
64 MiB tape holds nine input states on this mesh. Reusing two
intermediate device checkpoints reduced extra hydraulic steps from
41 to 23, and reverse pressure iterations from 630 to 522. Combined
trial and reverse time fell from 1.040 to 0.951 s with diagonal pressure
and from 0.879 to 0.777 s with explicit Hancock. All predictions and
all 304,552 physical gradients matched.

The [19.84 s inverse problem](leaf_32_fit_gtx1050.json) uses the same
sites and unknowns as the four-step pressure fit above. There are 32
output times at 0.62 s spacing and 49,152 observations before withholding.
Set `DW_VK_SURFACE_TAPE_MIB=256` before solver construction on a device
with enough memory. With Model Optimizers available, run the following
on hardware with sustained cooling.

```python
from benchmarks.rust_river_fit import recover
result = recover(device="vulkan:0", integration="single-diagonal",
                 checkpoint_budget=4, repeats=8)
```

All 32 accepted steps projected with no rejected trials. The original
record needed 192 pressure iterations. The reverse retained the entire
trajectory and used 64 pressure solves in 384 iterations. Its worker
allocation reached 757.93 MB. The two weighted derivative products
agreed to 5.6e-14 relative.

The objective fell from 1,255,496 to 0.248 in 14 evaluations. Withheld
depth RMS fell from 0.534 to 0.000300 mm. RMS error in log Manning
factors fell from 0.09256 to 0.000063. The optimiser reached its
12-update limit. The final gradient infinity norm was 251.4.

Mean binding, forward, reverse and projection took 1.19, 267.29,
560.35 and 0.44 ms respectively. The active fit took 11.63 s.
Cooling added 288.09 s during the fit. Wall time from construction
through optimiser return was 318.06 s. These short synthetic baseflow
windows do not establish recovery through a wetting storm.

### Matching the 64-step river inversion

[Direct Vulkan](leaf_64_fit_gtx1050.json) and the first
[hosted Rust CPU case](rust_longitudinal.json) use the same 304,552
leaves, 51 log multipliers, 512 training and 256 withheld sites, 64
projection steps of 0.62 s and nine checkpoints. Observations are
depth and x momentum. Both use the same SciPy L-BFGS-B routine and
native reverse callback. Run from the FloodWarp repository with the
published river inputs and an installed direct release worker.

```sh
DW_VK_SURFACE_TAPE_MIB=512 python -m benchmarks.rust_river_fit \
    --device vulkan:0 --integration single-diagonal --optimizer scipy \
    --repeats 16 --checkpoints 9 --iterations 12
```

| Seconds | GTX 1050 | Hosted Xeon 6975P-C, four vCPUs |
|---|---:|---:|
| Mean forward | 0.511 | 0.358 |
| Mean reverse | 0.956 | 1.897 |
| Active optimisation | 22.39 | 33.89 |
| Wall through optimiser return | 684.15 | 42.50 |

These machines and storage budgets differ. This is a reproducibility
check, unsuitable for ranking hardware. The laptop held all 64 accepted
inputs on a 512 MiB tape. The action allocation reached 1,035 MB.
Minimum sampled free device memory was 2,605 MiB. The recorded
projection used 384 iterations without a retry. Reversing the retained
trial needed 768 iterations and no extra forward steps. The CPU
reverse required 129 hydraulic steps including 65 extra, with 1,158
pressure iterations. The largest difference in fitted log multipliers
was 5.03e-15 or less.

The Vulkan case spent 7.80 s in construction, 1.02 s recording, 0.46 s
generating targets and 2.26 s checking the weighted transpose. The two
products agreed to 2.8e-13 relative. Waiting for cooling took 16.01 s
before the fit and 634.21 s within it. The wall column includes those
waits. Re-evaluating the optimiser's solution and restoring the initial
controls and observations came afterwards. The peak sampled GPU
temperature was 83 °C.

Both runs reached the 12-update limit in 15 evaluations. The loss
fell from 3,492,640 to 0.14292. Withheld depth RMS decreased from
0.72955 to 0.000438 mm and log factor RMS error from 0.09256 to
0.0000323. The study spans 39.68 s of channel baseflow with synthetic
targets. It does not establish convergence or wet-season recovery.

### Refining the fast clock independently

The [four-thread CPU control](river_inner_cpu.json) ran the 120 s crest
after 900 s of baseflow on the hosted Linux runner. Each subcycled
trial used the same 15 outer steps. Depth comparisons use the 2,400-step
50 ms explicit reference. Each case closed water within 1.5e-7 m³.

| Inner cap | Method | Advance s | Inner steps / retries | Pressure solves | Maximum / RMS depth difference mm |
|---|---|---:|---:|---:|---:|
| 312.5 ms | Explicit | 5.94 | 439 / 4 | 0 | 10.91 / 0.068 |
| 312.5 ms | Diagonal pressure | 6.53 | 394 / 39 | 376 | 15.97 / 0.096 |
| 250 ms | Explicit | 6.44 | 480 / 0 | 0 | 9.52 / 0.061 |
| 250 ms | Diagonal pressure | 7.39 | 480 / 0 | 473 | 5.86 / 0.057 |
| 125 ms | Explicit | 12.02 | 960 / 0 | 0 | 3.21 / 0.022 |
| 125 ms | Diagonal pressure | 12.53 | 960 / 0 | 0 | 3.21 / 0.022 |

For a 1 cm local depth target the 250 ms explicit case is the fastest
tested option here. At that cap projection reduced the largest depth
difference but raised the maximum signed face volume difference from
1.86 to 10.24 m³. Pressure assembly took 1.48 s versus 0.45 s for
1,680 PCG iterations and 0.048 s for correction. At 125 ms all faces
remained explicit. In the separate 32-step pressure inversion on the
same runner, retaining 32 checkpoints instead of four cut mean reverse
time from 1.27 to 0.99 s and fit time from 20.82 to 16.86 s at identical
final loss 0.1327. These server timings should only be compared within
the hosted job.

The [GTX 1050 comparison](leaf_channel_cap_gtx1050.json) uses the
earlier pair of eight-second windows from the CUDA hour. Use
`--methods diagonal --maximum-substep .25 --dense-explicit` with
the crest and recession commands above. Only the 62,620 fast cells
receive the cap. The two outer steps still land at 4 and 8 s.
Both backends accepted 32 inner steps per window with zero retries.
The 50 ms Rust explicit states are the existing reference.

| Window | Graph CUDA advance ms | Vulkan advance / worker ms | PCG iterations | Max depth error uncapped → capped mm | Capped RMS mm |
|---|---:|---:|---:|---:|---:|
| Crest | 276 | 324 / 221 | 138 | 44.72 → 14.90 | 0.106 |
| Recession | 258 | 358 / 251 | 4 | 64.87 → 13.53 | 0.148 |

At the two endpoints the 50 mm masks agreed with the reference.
The maximum absolute water imbalance was 9.26e-9 m³. The maximum
CUDA and Vulkan depth difference over all four samples was below
1.6e-15 m. Compare the public advances including synchronisation.
The smaller Vulkan worker figure excludes some host work. At crest,
the two full output mirrors transferred 34.11 MB in 16.7 ms. The
worker used four host state synchronisations. Pipeline creation,
warm-up and thermal holds are outside the advances. The sampled
peak was 81 °C with at least 3,055 MiB free. The cap improves
accuracy on these windows. It still leaves local differences above
1 cm, and CUDA was faster in both.
