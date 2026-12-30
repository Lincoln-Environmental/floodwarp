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
