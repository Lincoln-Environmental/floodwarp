# Gravity and local time stepping on the 100 km² quadtree

## Scope of the comparison

This is a short crest-forcing experiment on the complete [six-week mesh](../../docs/six_week_flood.md).
The benchmark starts with an hour of baseflow from the supplied initial
fields. It jumps to the first 15-minute interval of maximum mean rainfall,
then runs the existing explicit solver for those 900 s. The next 900 s
use the same 120 m³/s inflow and 9.895833 mm/h rain. All methods start
from identical values of depth and both momenta on 304,552 cells. This
shortcut omits the preceding storms and rising limb, so it cannot predict
the actual depth on day 18 or the runtime of the entire 42 days.

The wet domain includes 5 m, 10 m and 20 m cells. Manning drag, wetting,
drying, finite-supply infiltration, prescribed river discharge and the
normal-depth outlet remain enabled. All methods use full shallow-water
MUSCL–Hancock. The reference is the optimised explicit local solver with
cell-ordered faces. Uniform rainfall requires all cells, which is why the
production driver bypasses dry work-list construction during the storm.

## Full-solver results

The packed V-cycle with two-rate stepping took **97.0 s** for **900 s**
of simulated flooding. It was **5.34×** faster than the existing explicit
solver and **1.51×** faster than the new two-rate explicit solver.
Using the pressure solve alone on one common timestep gave **2.56×**.

For this case on Warp CPU, use `--integration diagonal` for the fastest
measured run, or `--integration subcycled` for the closest depth match
among the accelerated methods. Explicit Hancock remains the general
default. For a local solver created with `implicit_gravity=True`, the
default pressure preconditioner is `packed`.

The [GPU projection](LEAF_GPU.md) combines these step and iteration
counts with earlier CUDA timings. It also covers the dry periods in
which the default explicit solver can skip most of the mesh.

| Integration option | Wall s | vs explicit | Common steps | Short steps | PCG iterations |
|---|---:|---:|---:|---:|---:|
| `explicit` | 517.61 | 1.00× | 3,203 | — | — |
| `single-packed` | 202.31 | 2.56× | 1,072 | — | 7,519 |
| `subcycled` | 146.06 | 3.54× | 191 | 3,293 | — |
| `wide-packed` | 131.71 | 3.93× | 191 | 1,114 | 7,745 |
| `packed` | 96.99 | 5.34× | 191 | 1,164 | 8,282 |
| `diagonal` | 89.27 | 5.80× | 191 | 1,164 | 12,965 |

The two-rate runs substep 62,620 leaves and synchronise with 241,932
coarser leaves. The focused pressure solve uses 26,516 rows. The packed
and diagonal runs each performed 1,146 pressure solves. The remaining
short steps needed no PCG iterations. The packed V-cycle cut the iteration
count by 36%, but its extra restriction, prolongation and smoothing cost
more than the saved iterations here. Treat the smaller 7.7 s difference
between preconditioners as a result for this single trial on this host.

### CPU contention

The [interval logs](leaf_crest.json) are from serial runs of Warp 1.17.0
on Python 3.14.10, AMD EPYC 9V74, with one logical CPU pinned per run.
The cgroup quota was four CPU equivalents. Other tests and compilation
were kept out of the timed trials. Each method ran once. The table sums
the three intervals per method. Speedups use unadjusted elapsed time.

| Method | Process CPU s | Thread run-queue wait s | Pinned CPU steal s | Steal / wall | Throttles |
|---|---:|---:|---:|---:|---:|
| `explicit` | 516.89 | 0.725 | 47.80 | 9.23% | 0 |
| `single-packed` | 202.14 | 0.169 | 18.16 | 8.98% | 0 |
| `subcycled` | 145.94 | 0.117 | 14.36 | 9.83% | 0 |
| `wide-packed` | 131.57 | 0.143 | 14.18 | 10.77% | 0 |
| `packed` | 96.91 | 0.084 | 9.13 | 9.41% | 0 |
| `diagonal` | 89.14 | 0.130 | 10.47 | 11.73% | 0 |

Run-queue time measures the calling thread waiting for scheduling inside
the guest. Steal measures time the hypervisor withheld the logical CPU.
Guest process clocks can overlap steal. Adding those counters or
subtracting them from elapsed time would double count some delays.
The logs also include per-core busy time, cgroup usage and other process
CPU time across the cgroup. The [timing helper](../../benchmarks/_cpu_timing.py)
omits Linux counters that the host does not expose.

### Hydraulic agreement

Differences below are for the 900 s endpoint against the original explicit
field. Channel and flooded plain columns are area-weighted mean absolute
depth differences in millimetres. The channel includes the sloping banks.
The flooded plain uses the reference overbank cells deeper than 5 cm.
Maximum depth difference is taken over all cells.

| Method | Channel mm | Flooded plain mm | Maximum mm | Plain > 5 cm, m² | Changed wet classification, m² |
|---|---:|---:|---:|---:|---:|
| `explicit` | 0 | 0 | 0 | 382,850 | 0 |
| `single-packed` | 0.755 | 0.781 | 12.05 | 383,075 | 1,675 |
| `subcycled` | 0.019 | 0.153 | 1.77 | 383,650 | 800 |
| `wide-packed` | 0.749 | 0.779 | 12.88 | 383,600 | 1,950 |
| `packed` | 0.703 | 0.758 | 14.26 | 383,600 | 1,950 |
| `diagonal` | 0.703 | 0.758 | 14.26 | 383,600 | 1,950 |

The focused implicit runs increased inundated area by 750 m² (0.20%).
Cells crossing the threshold in either direction totalled 1,950 m².
The largest depth difference among the three sampled times was 14.44 mm
at 300 s. At the endpoint the area-weighted relative L1 differences were
0.74% in depth, 0.77% in streamwise momentum and **8.33% in transverse
momentum**. The corresponding two-rate explicit differences were 0.67%,
0.30% and 6.91%. Cross-channel velocities warrant separate checks before
using the accelerated methods for shear or transport. These comparisons
measure agreement with the reference discretisation. The synthetic case
has no field calibration.

Each trial received 108,000 m³ of river inflow and 247,395.83 m³ of
rain. The absolute cumulative budget residual stayed below 10⁻⁶ m³
at all three output times for all methods. The focused packed outlet
passed 7,145.90 m³ compared with 7,143.99 m³ in the reference.

### Verification and limits

* [Leaf tests](../../tests/local/test_pressure.py) independently assemble
  the fine matrix, check the Galerkin operators after changing the face
  weights, exercise split-face receipts, dry fronts, rollback and a lake at
  rest, and compare conditional graph replay against host-driven stepping.
  A [simple-wave check](../../tests/local/test_flow.py) tests convergence
  as a moving wave crosses the refinement.
* In a separate check from the shared flood restart, after one second of
  `wide-packed` integration, each of four successive CFL-limited receipts
  used positive implicit links on 72 of the 4,288 split 5 m to 10 m faces.
  The maximum absolute cell balance defect was 2.31 × 10⁻¹⁴ m³.
* The Warp kernels were compiled to PTX and assembled for SM80 and SM89.
  All 66 forward kernels checked per target had zero reported register
  spills. Conditional graph replay on CPU matched all three conservative
  fields and the water accounts exactly through changing forcing. No GPU
  was available to check CUDA execution or performance.

## Reproduction

From the checkout with the grid dependencies installed, select any
available logical CPU. The reported runs used CPU 2.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 2 \
  python -m benchmarks.floodplain_crest --device cpu \
  --methods explicit subcycled packed diagonal wide-packed single-packed
```

The [driver](../../benchmarks/floodplain_crest.py) saves the shared starting
state and explicit comparisons under `outputs/floodplain_crest`. Once
the explicit run has finished, any of the other methods can be run alone
in the same directory. Each trial warms its kernels, restores the starting
state and times three complete `run_device_loop` calls, for 120 s, 180 s
and 600 s of simulated time. Output times and source rates are identical.
The clock includes interval backups, timestep control, accepted steps,
retries, pressure iterations and device synchronisation. Mesh construction,
solver setup, compilation, warm-up, reading the output fields, validation
and checkpoint I/O are outside the clock.

## Pressure operator

Every cell keeps its original state and incident face ordering. A separate
map selects pressure rows. For each subface between eligible wet cells,
let `d` be the distance between centres in the normal direction, `L` the
shared span and `H` the hydrostatically cut depth. With `tau = dt/2` the
link has weight `tau² g H L / d`. The matrix is the diagonal of cell
areas plus the weighted graph Laplacian. The right-hand side is the net
predicted volume change. A hanging face uses a transverse free-surface
correction, and each fine neighbour contributes its own link. Both
endpoints use the same corrected water flux.

Piecewise constant prolongation and transpose restriction give a coarse
operator by summing child areas and parallel links. Topology and storage
are reused. Each pressure trial refreshes the link sums and diagonals on
the solver device. The packed preconditioner uses two damped Jacobi
sweeps around the coarse correction, with a diagonal solve on the last
level. The diagonal control keeps only the finest level. Both solve with
FP64 PCG and recompute the true leaf residual. The tolerance is the
larger of 10⁻⁹ times the RHS norm and 10⁻¹² times the square root of the
row count times the smaller of one and the minimum selected area in m².

In the focused tests pressure rows cover the channel out to 33 m from
its centreline. The wide control packs the entire 5 m and 10 m refinement
including the 2:1 interface. Contact-HLL handles steep jumps, supercritical
flow, fronts and sufficiently small local wave Courant numbers. The
[local time-step algorithm](../../docs/grid_refinement.md#local-pressure-and-time-steps)
can be applied independently of the pressure solve. It exchanges the
time-integrated accepted flux across the 10 m to 20 m transition.

## Related solvers

RichardsWarp's local Richards solver uses a face operator and can apply
a packed preconditioner in BiCGSTAB. DarcyWarp has a packed structured
groundwater path. Its local groundwater Krylov solver uses Jacobi scaling.
The CPU transport preconditioner examined in both projects uses a serial
sweep. The FloodWarp pressure cycle uses independent parallel
gathers for the two transfers and symmetric smoothing, with no serial
device sweep or host-side sparse solve in the time loop.
