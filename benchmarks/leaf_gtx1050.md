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
the Vulkan local solver with a subcycle mask. This remembers the last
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
