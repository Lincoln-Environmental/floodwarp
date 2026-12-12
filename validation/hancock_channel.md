# Perennial channel and intermittent floodplain rainfall

This standalone FloodWarp experiment compares three ways of scheduling the
same adaptive MUSCL-Hancock calculation. It tests whether active channels
can retain a full momentum solve while most of the floodplain alternates
between dry ground, thin films and deeper runoff.

## Reproduce

Run `python -m validation.hancock_channel` from the repository root with
FloodWarp installed. The [driver](hancock_channel.py) selects CUDA when
available and otherwise uses Warp CPU. To choose the device explicitly or
change the interval between storms, call the driver from Python.

```python
from validation.hancock_channel import compare

compare(nx=512, ny=256, period_s=900.0, device="cuda:0", use_cuda_graph=True)
```

Add `timestep_predictor="geometric"` to compare all schedules with the
experimental Hancock timestep proposal. The driver checks field hashes
between schedules using the same predictor. The original results below use
the default `"legacy"` predictor.

Use `device="cpu", use_cuda_graph=False` for the CPU control. The clock
sums the synchronised device loops. Model construction, JIT compilation,
graph capture, warmup, state restoration, output hashing and diagnostics
are outside that clock. Each schedule starts from the same hydraulic
fields. Seven reporting intervals share the same storm knots and end times.

## Experiment

The 512 × 256 domain uses 10 m cells. A 40 m wide rectangular channel
falls east at 0.0004 m/m. The initial channel depth is 0.45 m and the
initial velocity follows Manning's wide-channel relation with n = 0.035.
The western reservoir holds a water level 0.50 m above the inlet bed.
The solver computes inflow through the four inlet faces. The eastern
channel end is free draining. Other exterior faces are closed.

The banks stand about 1 m above the channel bed. The initially dry
floodplain slopes towards the channel at 0.0003 m/m. Its Manning n is
0.06 and infiltration capacity is 36 mm/h. Channel infiltration is zero.
Rain covers the whole grid, including the river. Each 30 s pulse rises
linearly for 5 s, holds for 20 s and falls linearly for 5 s.

| Pulse ends at | Rainfall peak | Maximum floodplain depth at pulse end | Hybrid schedule at pulse end |
|---:|---:|---:|---|
| 900 s | 48 mm/h | 0.05324 mm | Full sources, separate film and channel work |
| 1,800 s | 90 mm/h | 0.36739 mm | Dense fallback |
| 2,700 s | 48 mm/h | 0.05324 mm | Full sources, separate film and channel work |

The floodplain dries between pulses. These synthetic intensities and
durations deliberately exercise both sides of the 0.1 mm momentum
threshold. The example tests direct rainfall and drainage. It does
not include bank overtopping or groundwater exchange.

## Recorded single-core result

One warmed run per schedule on an Intel Xeon Platinum 8573C, Python 3.12,
Warp 1.17.0. Times are solver wall times in seconds. The phase totals
are rounded independently.

| Simulated interval | Dense | Tiles | Hybrid |
|---|---:|---:|---:|
| Initial 870 s of channel flow | 10.8174 | 2.0649 | 2.1165 |
| Two lighter rain pulses combined | 2.7404 | 3.1760 | 2.1862 |
| Heavy rain pulse | 1.8944 | 2.1326 | 1.8796 |
| Three recessions including dry periods | 34.3904 | 8.9886 | 8.6631 |
| **Complete hour** | **49.8427** | **16.3622** | **14.8454** |

The largest gain over dense execution came from skipping dry tiles.
During the initial channel flow, ordinary tiles were slightly quicker
than hybrid. The hybrid path saved most against ordinary tiles during
the two film pulses. At their ends, 2,560 cells used full reconstruction
and 128,512 used the film or zero-depth calculation. Between storms only
4,096 cells remained scheduled. These are last-trial counts.

The three schedules accepted 4,882 steps and rejected one CFL trial.
At each reporting time all 30 field hashes matched, including control,
fallback flags, cumulative exchange, momentum, face fluxes and pressure.
The final rain volume was 16,930.1333 m³, infiltration 16,662.3086 m³,
boundary inflow 26,216.9470 m³ and boundary outflow 21,799.3596 m³.
Storage rose from 92,160 m³ to 96,845.4122 m³.
The water-balance residual was −5.82 × 10⁻¹¹ m³.

The 0.65 crossover is an initial scheduling choice. CUDA kernels compiled
offline for SM 75, 86 and 89. GPU execution, graph replay and timing still
require a CUDA device. The synthetic straight channel is aligned with
the horizontal work runs. Channel orientation, disconnected wet patches
and the distribution of hillslope seepage can all change the speedup.
