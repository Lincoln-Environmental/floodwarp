# Local explicit steps inside the full pressure solver

This report covers the initial implementation. See the
[current implicit default](IMPLICIT_DEFAULT.md) for updated timings,
workspace sizes, and pressure solver checks.

**Local switching ran 2.32–2.81× faster than default explicit Hancock on
three connected, fully wet grids.** Each contained a front or an opening
that forced the [previous whole-grid switch](FULL_SWE.md) to take explicit
steps everywhere. On the small wet dam, strong shocks, moving shoreline
and retained outlet, the local option took 13–23% longer than default.
All measurements here are on CPU. GPU speed remains unknown.

Use this option when a small feature limits a large wet domain. Keep
default Hancock for fast outlets and extensive wetting or drying.

```python
from floodwarp import create_overland_solver

solver = create_overland_solver(
    **grid_inputs, implicit_gravity=True, local_switching=True
)
solver.set_water_depth(depth=initial_depth)
stats = solver.run_device_loop(duration=duration)
print(stats["steps"], stats["pressure_steps"], stats["local_steps"])
print(stats["local_peak_cells"], stats["local_substeps"])
```

Omit both switches on a fresh model for the default explicit control.
Use `implicit_gravity=True, local_switching=False` for whole-grid switching
on current dev. All three
configurations retain the two momentum equations, advective terms,
source splitting and accepted water ledgers. Checkpoints distinguish
the three integrators. See [input restrictions](../../docs/INPUTS.md#experimental-hancock-scheduling-and-timestep-controls).

## End-to-end CPU time

Times are median seconds. Each speedup divides the named control's
median by the local option's median. The step counts compare default
Hancock with the local option. The last column counts how many of the
latter used explicit substeps in a band.

| Case | Original explicit | Current default | Whole grid | Local | vs default | vs whole grid | Steps | With band |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pulse with rain and infiltration | 2.113 | 2.066 | 2.288 | 0.806 | 2.56× | 2.84× | 147 → 15 | 15 |
| Wet-bed front | 1.248 | 1.341 | 1.471 | 0.578 | 2.32× | 2.55× | 140 → 14 | 14 |
| Free opening | 1.388 | 1.351 | 1.589 | 0.481 | 2.81× | 3.30× | 137 → 14 | 14 |
| Small wet dam | 0.100 | 0.098 | 0.107 | 0.110 | 0.88× | 0.97× | 175 → 130 | 6 |
| Stoker shock | 0.704 | 0.604 | 0.683 | 0.738 | 0.82× | 0.93× | 385 → 378 | 1 |
| Ritter dry front | 1.021 | 0.974 | 1.144 | 1.200 | 0.81× | 0.95× | 552 → 552 | 0 |
| Thacker shoreline | 0.476 | 0.457 | 0.486 | 0.543 | 0.84× | 0.89× | 339 → 339 | 0 |
| Retained outlet | 0.424 | 0.470 | 0.469 | 0.548 | 0.86× | 0.86× | 97 → 97 | 0 |
| Rainfall basin | 4.470 | 4.548 | 2.453 | 2.134 | 2.13× | 1.15× | 590 → 170 | 0 |

The rainfall basin used ordinary pressure steps throughout. The two
pressure configurations gave identical final states and step counts.
The timing gap there reflects run variability. The Ritter, Thacker
and outlet cases used ordinary explicit steps throughout and reproduced
the default depth and momentum arrays exactly.

The first three cases use 256 × 128 cells, 2 m spacing and 16 simulated
seconds. The pulse adds 8 cm over a central 9 × 9 block in the smooth
wave basin. Rain adds 30 μm/s and infiltration removes 10 μm/s. The
wet dam separates water depths of 1.08 m and 1 m on a flat bed. The
opening has a smooth current up to 0.1 m/s directed towards a free
boundary along the middle half of the east side. The explicit band
averaged 7.15%, 11.91% and 1.35% of the cells, respectively. The
remaining cases reuse the [previous full solver inputs](../warp_default.py),
including the separate 128 × 5 wet dam and the retained 100 × 100 outlet.

### Timing protocol

The original control used the source at
[`cc184a67`](https://github.com/Lincoln-Environmental/floodwarp/commit/cc184a676a05cd1ed27eaaa7dd1e086e8076a715).
The other three configurations used the solver in
[`e40dfa80`](https://github.com/Lincoln-Environmental/floodwarp/commit/e40dfa8036f779b8a3da66957812fe8377d6483c).
Both explicit controls omit `solver_method` and both pressure options.
They matched in step counts, rejections, final field digests and water
balances across all nine cases. The factory selects adaptive
`fv1_hancock` with contact-HLL. The alias `solver_method="explicit"`
would select a different, local-inertial model.

Two Python processes shared one logical CPU on an AMD EPYC 9V74.
After one untimed run per case and configuration, four methods rotated
first position over eight groups for each new case and four groups for
each existing case. Independent validation ran on other cores for part
of the batch. Wall time includes input generation, model construction,
initialization, the full hydraulic loop with retries, depth and both
momentum readbacks, and cumulative water accounting. It excludes initial
JIT compilation, process startup, reference calculations and writing files.
Runs used the default loop options. [Raw wall and loop times, field
digests, errors, steps and compiler data](local_switching.json) include
the individual repetitions.

## Accuracy and water balance

The table reports final depth RMS error in millimetres. For the pulse
and opening the reference is original explicit Hancock at four times
the resolution per axis, averaged back over coarse cells. The other
references are analytic cell averages. The last column measures the
maximum *difference between the two coarse runs*.

| Case | Reference | Default RMS | Local RMS | Max difference |
|---|---|---:|---:|---:|
| Pulse | 1024 × 512 explicit | 0.68425 | 0.68524 | 0.16977 |
| Wet-bed front | Stoker | 1.45184 | 1.45188 | 0.03970 |
| Free opening | 1024 × 512 explicit | 0.00212 | 0.00302 | 0.08035 |
| Small wet dam | Stoker | 2.04874 | 2.04985 | 0.00972 |
| Stoker shock | Stoker | 6.46797 | 6.43430 | 0.51805 |

The largest absolute water residual in the nine local-option runs was
7.28 × 10⁻¹¹ m³. No pressure step failed its true linear residual check.
The [regression tests](../../tests/test_hancock_local.py) check both
momentum components against ten native Hancock steps, cell-by-cell
water receipts across both interface orientations, still water over
a high bed datum, masked walls, forcing, CFL retries and restarts.

A separate check continued the first three cases to 96 s in six
16 s intervals with CPU graph replay. The pulse spread to the area
limit. Of 185 accepted steps, 112 subcycled and 73 used whole-grid
explicit integration. There were 33 rejected trials. Final depth RMS
differences from default were 0.548 mm for the pulse, 0.125 mm for the
front and 0.0175 mm at the opening. Both the front and opening kept a
local band on all 84 steps. These longer checks show why the speedup
depends on how far a disturbance spreads during the run.

## How the switch works

1. The existing screen first tries a pressure step. If an exposed face
   or unresolved surface curvature blocks that step, the new option marks
   those cells and adds a five-cell buffer. Two device passes expand the
   mask and pack the cells into a bounded list. Each trial rebuilds the
   band, so cells automatically return to the pressure solve as the
   front moves or smooths out.
2. The band can cover at most a quarter of active cells. A speed
   `abs(u) + abs(v) > 0.5 sqrt(g h)` anywhere, a prescribed stage within
   the band, or a near-dry active cell in the band or directly adjacent
   to it keeps the whole step explicit. The original timestep gain
   requirement still applies. The buffer and coverage limit are
   experimental choices.
3. Each selected cell takes ten equal hydrodynamic Hancock substeps
   using native adaptive reconstruction and contact-HLL. Exterior
   centres stay at the initial state for slopes, and exterior face
   traces use the predicted large-step midpoint. The pressure solve
   excludes all links touching the band. Each shared face has one owner.
   Its mean mass flux drives the adjacent pressure row. The same
   integrated mass, momentum, pressure references and bed force advance
   the conservative state.
4. Each short step checks predictor and face CFL bounds. A failed
   bound, inadmissible depth, excessive speed or exhausted donor
   budget shortens the trial. The accepted update posts water transfers
   once. Rain, infiltration, drag, structures, maximum depth and transport
   receipts retain the large-step schedule. Rapid changes within a step
   can require a smaller maximum timestep.

The initial implementation added approximately 75 bytes per cell on a fully active
grid, in addition to the pressure hierarchy. In a captured CUDA graph
the band selection and inner loop stay on device. Warp 1.17 and CUDA
12.9 compiled all 19 forward kernels in the local and pressure modules
for SM 80 and SM 89. The assembler reported zero spill loads and stores.
The highest register counts were 120 and 122 per thread. This machine
lacked a CUDA device, so hardware execution, occupancy and speed remain
unverified.

## Reproduce

Run the [comparison](../warp_local_switching.py) from the checkout
with the development package installed. It rotates the three current
configurations and checks each final field for repeatability.

```sh
python -m validation.warp_local_switching --device cpu --case pulse --case front --case opening --repeats 6
python -m validation.warp_local_switching --device cpu --case pulse --case opening --repeats 3 --refine 4
python -m validation.warp_local_switching --device cpu --case weak --case ritter --case stoker --case thacker --case outlet --case rain
python -m pytest -q tests/test_hancock_local.py tests/test_hancock_pressure.py
```

For the historical control, point `PYTHONPATH` at the original revision's
`src` while retaining the current validation scripts, and add
`--default-only`. On a CUDA machine, repeat the three-way comparison
with `--device cuda:0`. The graph test also compares CUDA replay with an
uncaptured run and CPU when conditional graphs are available.
