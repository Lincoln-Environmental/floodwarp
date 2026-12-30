# Continuous uniform channel on GTX 1050

Run `benchmarks.hancock_month.weekly_forward("vulkan:0")` and then
`weekly_forward("cuda:0")`. Compare the three arrays returned after the
timing record. This uses the reduced 16 × 12 lowland channel, 1 km cells,
FP64 explicit Hancock, 60 s cap, persistent inflow and daily storms.
It measures long accepted clocks, not the multiresolution six-week floodplain.

The release worker at GPU Execution 9922fac24240d4f7eb9b4ca5891cb560c0a92825
and FloodWarp c4ce97d21eb12fcf3b13f6897aa222981a67ea04 with the device
argument added to this fixture ran serially. Each completed six weeks in
60,480 steps without a rejected trial. Seconds exclude cooling pauses,
sample-file writes and peak extraction. Setup and input binding for CUDA
are part of construction. The CUDA graph was enabled every week.

| Scope | Direct Vulkan | Warp CUDA |
|---|---:|---:|
| Construction | 0.1461 | 0.0673 |
| Worker setup including pipelines | 1.0727 | — |
| Pipeline creation or CUDA module load | 1.0252 | 0.0684 |
| CUDA graph capture | — | 0.0182 |
| Hydraulic loop | 6.4650 | 6.9364 |
| Simulated seconds per loop second | 561297 | 523154 |
| Reported progress synchronisations | 3780 | 6 |
| Weekly state, X volumes and budget reads | 0.00379 | 0.00496 |

The largest weekly absolute differences were 7.78e-16 across conservative
state components and 1.79e-7 m³ for cumulative X-face volume. Maximum
depth differed by 3.34e-16 m. Maximum cumulative budget residual was
2.67e-6 m³ with final storage 32,525,029.41 m³. Setup exceeds the small
loop advantage on a single cold run. Do not infer regional throughput.

## Multi-day adjoint and memory qualification

[Measurements and exact revisions](channel_history_gtx1050.json).
Use the same 16 × 12 control as above with daily rainfall, infiltration,
stage-driven inflow and a free outlet. The four-day check samples depth
at sites 82, 90 and 58 after one hour, during the first storm at 44,100 s
and at the final time. The reverse seed increases linearly from 0.5 to
1.5 across those nine samples. The fields contain 192 Manning values.

From a FloodWarp checkout with the respective workers installed, warm
the modules first. Run devices serially. For a short smoke check use
one day. To reproduce the four-day Vulkan memory comparison, set
`DW_VK_SURFACE_TAPE_STEPS` to 4096 and then 5760 before plan creation.

```python
from benchmarks.hancock_month import history

data, gradient = history("vulkan:0", verify=True)
cuda, cuda_gradient = history("cuda:0")
cpu, cpu_gradient = history("rust:cpu")
```

| Four days, 5,760 accepted steps | Recording s | Reverse s | Tangent s | Recomputed forward steps |
|---|---:|---:|---:|---:|
| Vulkan, earlier 4,096-state limit | 0.653 | 2.044 | 1.037 | 6,689 |
| Vulkan, 4,096 states | 0.618 | 1.560 | 1.029 | 1,664 |
| Vulkan, 5,760 states | 0.622 | 1.298 | 1.047 | 0 |
| Warp CUDA, all checkpoints | 5.905 | 3.616 | 1.845 | 0 |
| Rust CPU, four threads | 0.219 | 2.334 | 0.594 | 47,972 |

These are differentiable trajectory costs. CUDA uses the existing
accepted-step host callback for recording and graphs for the derivative
actions. The ordinary CUDA forward graph avoids that callback. Module
compilation and construction are separate. The CPU worker used a
one-state tape and binomial replay. The Vulkan repeated trial took
0.570 s to record and 1.237 s to reverse with all states retained.
After invalidating the tape, recomputing all inputs during reverse took
1.773 s. Both returned exactly the original gradient.

The symmetric input exposes a limitation of spatial differentiation.
Depth agreed with CUDA to 2.23e-16 m. For uniform scaling of roughness
the tangent agreed within 9.72e-17 and the Vulkan centred difference
had relative error 1.05e-8. Yet the three workers made different local
derivative choices. The relative norm of the full difference from
Vulkan was 0.00378 on CUDA and 0.00146 on Rust. A single uniform
direction can hide this. With `asymmetric=True`, apply a reproducible
spatial perturbation to roughness and initial momentum and use a
spatial tangent direction. All 192 gradient entries then agreed within
1.87e-14 across comparisons to Vulkan. The Vulkan dot error was 4.22e-15.
Spatial centred differences at 1e-5 and 1e-7 gave relative errors
1.54e-5 and 1.13e-5. This is consistent with branch sensitivity at
ties. No derivative of discrete branch choices is claimed.

For the six-week check, use `history("vulkan:0", days=42, weekly=True, budget=6)`.
This samples three gauges each week. Set the step and MiB limits before
creating the solver. The reported allocation includes the worker and
checkpoints. The forward includes clock and sparse observation capture.

| Step limit / MiB limit | Allocated MB | Recording s | Reverse s | Recomputed steps |
|---|---:|---:|---:|---:|
| 10,080 / 64 | 70.82 | 6.600 | 19.106 | 50,400 |
| 60,480 / 384 | 380.47 | 6.570 | 13.677 | 0 |

The full history saved 5.43 s per reverse at a cost of 310 MB.
Gradients were identical. With one week retained, tangent time was
11.426 s and the transpose mismatch was 2.43e-14. Both trajectories
accepted 60,480 steps with no retries. The final residual was
−2.15e-6 m³ against storage of 32.53 million m³. This is evidence
for long clocks on a small mesh. Large regional fields require
checkpointing even for considerably shorter histories.
