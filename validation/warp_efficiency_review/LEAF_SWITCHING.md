# Automatic Hancock stepping on the 100 km² floodplain

This is the original switching trial at `d5cea321`. See the
[compact explicit update](LEAF_COMPACT.md) for the subsequent two-hour
baseflow comparison, storm replay and revised GPU projection.

**Automatic switching took 153.04 s for one simulated hour** on Warp CPU.
The default explicit solver took 460.78 s and fixed two-rate packed
pressure took 196.39 s. Automatic stepping was **3.01× faster than
default explicit** and **1.28× faster than fixed packed**.
Timings include work-list decisions, replays, retries, pressure iterations
and all changes between schedules.

The [six-week case](../../docs/six_week_flood.md) accepts `--integration auto`.
Explicit remains the general default. This comparison compresses the
flood and a minor shower into one hour to exercise both directions twice.
It does not simulate the six weeks or establish a six-week speedup.

## What switched

The [driver](../../benchmarks/floodplain_switching.py) runs the full
shallow-water equations on the same 304,552 leaves as the prepared case.
The two-rate schedule substeps 62,620 cells at 5 m and 10 m. Its packed
V-cycle covers 26,516 channel rows. The 241,932 cells on the 20 m
plain take the longer step. The model retains both momenta, Manning drag,
wetting and drying, 2 mm/h finite-supply infiltration on the plain,
prescribed river discharge and the normal-depth outflow.

Each run starts from the supplied fields. Depth, momenta, simulation
time and per-cell accounts persist through the entire hour. There are
no state resets between the eight timed intervals. The benchmark
records two samples on each recession under unchanged forcing. Changes
in the solver follow the [active cell count](../../docs/grid_refinement.md#automatic-switching-on-local-meshes).
The driver never commands a switch.

| Elapsed min | River m³/s | Rain mm/h | Automatic mode | Cells in starting list | Pressure solves |
|---|---:|---:|---|---:|---:|
| 0–15 | 7.317 | 0 | Compact explicit | 21,860 | 0 |
| 15–17 | 120 | 9.896 | Packed | 304,552 | 270 |
| 17–21 | 120 | 0 | Packed | 304,552 | 284 |
| 21–27 | 7.317 | 0 | Packed | 304,552 | 344 |
| 27–42 | 7.317 | 0 | Compact explicit | 37,743 | 0 |
| 42–43 | 7.317 | 3.667 | Packed | 304,552 | 38 |
| 43–45 | 7.317 | 0 | Packed | 304,552 | 75 |
| 45–60 | 7.317 | 0 | Compact explicit | 26,467 | 0 |

Cell counts include two neighbour rings. Uniform rain needs all cells,
so the solver bypasses packing in those intervals. It stays on packed
pressure through the wet part of each recession. The first dry interval
after the flood starts close to the 38,069-cell entry threshold. Two
extra work-list builds reduce the list to 26,787 and the face count
from 65,676 to 47,800. In a separate run without trimming, this interval
took 33.05 s compared with 26.03 s with trimming. The step counts,
water budgets and recorded field differences agreed at every sample.

## Full-solver timing and contention

The detailed comparison below uses the updated explicit solver with
the same list-building improvements as automatic mode. Its starting
fields and forcing match all the other runs. It uses the default
six-week policy of compaction on rain-free intervals and dense explicit
stepping in uniform rain. The original explicit baseline used the solver
at `8853ac13` and took 458.29 s (2.99× the automatic runtime). The two
explicit runs produced bitwise identical depth and momenta at all eight
times. Their wall times differed by 0.54%.

| Interval | Simulated s | Explicit s | Fixed packed s | Automatic s | Explicit / automatic |
|---|---:|---:|---:|---:|---:|
| Baseflow | 900 | 13.63 | 30.38 | 14.60 | 0.93× |
| Peak and rain | 120 | 74.14 | 27.84 | 27.15 | 2.73× |
| High river | 240 | 140.76 | 22.99 | 23.55 | 5.98× |
| Recession | 360 | 131.42 | 28.72 | 27.93 | 4.70× |
| After flood | 900 | 28.60 | 37.45 | 26.03 | 1.10× |
| Shower | 60 | 20.70 | 4.20 | 3.67 | 5.64× |
| Drainage | 120 | 26.38 | 6.31 | 5.91 | 4.46× |
| After shower | 900 | 25.16 | 38.52 | 24.18 | 1.04× |
| **Total** | **3,600** | **460.78** | **196.39** | **153.04** | **3.01×** |

The three intervals that use compact stepping in automatic mode took
64.82 s in total compared with 67.39 s for default explicit and 106.35 s
for fixed packed. On initial baseflow alone, explicit was 0.97 s faster.
The peak, high river and first recession took 78.64 s compared with 79.54 s
for fixed packed. The main benefit over fixed pressure is avoiding
subcycling and PCG between storms.

All trials used one pinned logical CPU (2) on an AMD EPYC 9V74,
Python 3.14.10, Warp 1.17.0 and FP64. The cgroup quota was four CPU
equivalents. Timed solves ran serially, one trial per row. All speedups
use unadjusted elapsed time. Scheduler wait and virtual CPU steal can
overlap guest clocks. Neither is subtracted. No cgroup throttles occurred.

| Run in measurement order | Wall s | Process CPU s | Run-queue wait s | Pinned CPU steal s | Steal / wall |
|---|---:|---:|---:|---:|---:|
| Original explicit | 458.29 | 457.57 | 0.711 | 48.26 | 10.53% |
| Automatic before trimming | 158.92 | 158.60 | 0.321 | 16.01 | 10.07% |
| Fixed packed | 196.39 | 196.04 | 0.357 | 21.86 | 11.13% |
| Automatic | 153.04 | 152.81 | 0.221 | 15.96 | 10.43% |
| Updated explicit | 460.78 | 460.26 | 0.524 | 50.86 | 11.04% |

[Raw measurements](leaf_switching.json) include thread and process CPU
time, cgroup and pinned-core counters, mode transitions, pressure and
substep counts, instantaneous field comparisons and water budgets.
Treat small timing differences as specific to these runs.

## Hydraulic agreement

The initial compact interval matched explicit in all three state fields.
The largest depth discrepancy among eight samples was **65.21 mm**
two minutes after the abrupt increase in river flow. Fixed
packed also differed by 58.85 mm there. The river jumps from 7.317 to
120 m³/s in this stress test. The six-week inputs have a 12-hour rise.
The comparison uses a numerical reference on a synthetic mesh.
There are no field observations for this case.

| Sample | Channel mean absolute depth difference, mm | Maximum depth difference, mm | Relative L1 depth | Streamwise momentum | Transverse momentum |
|---|---:|---:|---:|---:|---:|
| 17 min | 0.222 | 65.21 | 0.087% | 0.300% | 3.564% |
| 21 min | 0.414 | 21.66 | 0.258% | 0.643% | 10.104% |
| 27 min | 0.607 | 7.40 | 0.127% | 0.717% | 9.516% |
| 42 min | 0.203 | 2.78 | 0.042% | 0.080% | 0.254% |
| 60 min | 0.202 | 1.35 | 0.040% | 0.068% | 0.303% |

Relative L1 differences use cell areas and the corresponding explicit
field norm. The 10.10% transverse momentum difference warrants checking
cross-channel velocities before using these runs for shear or transport.
At the greatest sampled inundation the plain deeper than 5 cm covered
27,700 m² in automatic mode and 27,675 m² in explicit. Cells changing
classification in either direction covered 75 m².

Each method received 66,907.32 m³ of river inflow and 39,097.22 m³
of rainfall. Automatic outflow was 26,978.88 m³ compared with 27,000.73 m³
for explicit. Storage at one hour differed by 22.76 m³. The absolute
cumulative water balance residual stayed below 1.3 × 10⁻⁷ m³ at all
eight samples. A closed budget does not imply identical flow fields.

## Does the solver return without another forcing update?

Yes. In both independent drainage checks the solver switched during
a single call with constant inlet flow and zero rain. The starting lists
covered all 304,552 cells. The largest absolute water balance residual
in these checks was 3.5 × 10⁻¹⁰ m³.

| Starting snapshot | Simulated duration | Switch after | Accepted common steps to switch | List at switch |
|---|---:|---:|---:|---:|
| End of high river flow | 1,260 s | 512 s | 64 | 26,572 |
| End of minor shower | 1,020 s | 256 s | 32 | 26,442 |

These times depend on the check interval and the amount of water left
on the floodplain. Once the list contracts to 10% of the grid or less,
the next check occurs within 32 common steps, or 256 s at the 8 s
step cap in this case.

The probes start from the explicit high-river and shower snapshots.
Each runs at baseflow with no rain or other forcing updates. Each
probe uses a new solver, so only the fields at its start are shared
with the comparison. These probes are excluded from the speedup table.
To inspect the schedule after running the benchmark, use

```python
from pathlib import Path
import numpy as np
from benchmarks.floodplain_crest import CASE, _forcing, _set_state
from benchmarks.floodplain_six_weeks import read_case

case, table = read_case(CASE)
folder = Path("outputs/floodplain_switching")
for phase, duration in (("high_river", 1260), ("shower", 1020)):
    model = case.solver("cpu", integration="auto")
    with np.load(folder / f"explicit_{phase}.npz") as f:
        _set_state(model, f["q"])
    _forcing(model, case, table[0])
    print(model.run_device_loop(duration=duration)["schedules"])
```

## Separate sustained peak check

A separate replay of the [15-minute crest comparison](LEAF_PRESSURE.md)
used the archived flooded starting state, 120 m³/s inflow and 9.896 mm/h
of rain. Automatic mode stayed packed and took **100.02 s**, against
517.61 s for the [earlier explicit measurement](leaf_crest.json) from the
same state, a 5.17× ratio. The automatic trial recorded 0.138 s of
thread wait, 10.89 s of pinned-core steal and zero cgroup throttles.
This comparison uses a historical baseline. It is separate from the
continuous hour above.

Automatic mode reproduced the fixed packed trial's 191 common steps,
1,164 short steps, 8,282 PCG iterations, water budgets and recorded
field differences. The largest sampled depth difference from explicit
was 14.44 mm. At the end it was 14.26 mm, with mean absolute channel
error of 0.70 mm and relative L1 transverse momentum error of 8.33%.
The largest sampled transverse momentum difference was 12.84% at 300 s.
The absolute water balance residual stayed below 8 × 10⁻⁷ m³.
Use `python -m benchmarks.floodplain_crest --methods explicit auto`
for a fresh pair of trials on another machine.

## Reproduction

From a checkout with grid dependencies installed, select an available
CPU. Omit `taskset` where CPU pinning is unavailable.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 2 \
  python -m benchmarks.floodplain_switching --device cpu --methods explicit auto packed
```

The command writes a JSON file per method and eight explicit field
snapshots into `outputs/floodplain_switching`. Use a fresh directory
with `--output` to compare a different device. An existing explicit
reference must have matching input, initial-state and hydrograph hashes.
The timed calls include device synchronisation. Construction, warm-up,
forcing assignment, field extraction, budget verification and file I/O
are outside the solver clock. Each solver warmed for eight simulated
seconds with each of the first two forcings and restored its original
state and accounts before timing.

On an NVIDIA host with conditional graph support use `--device cuda:0`.
The CUDA compiler and assembler checked 71 forward kernels for SM80
and SM89 with no reported register spills. The
[tests](../../tests/local/test_auto_switch.py) exercise advancing fronts,
drying, rollback across a change and graph replay on new work lists.
A [restart test](../../tests/test_six_week_flood.py) compares the complete
checkpoint against continuous integration through a wet-to-dry change.
No CUDA driver was available here to check hardware execution or time.
