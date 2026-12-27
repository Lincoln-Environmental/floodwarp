# Accepted water receipts for transport

The optional public receipt API exposes one actual accepted native hydraulic
step at a time. It is versioned as `TRANSPORT_RECEIPT_API = 1`, against source
revision `5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f`. It supports the coarse
uniform FV1 solver in dense or sparse execution and the experimental FV2
MUSCL/SSPRK2 solver. Hancock, MUSCL/Euler, local inertia, enhanced geometry and
structure links are excluded from this initial receipt contract.

```python
import numpy as np
from floodwarp.full_swe_solver import FullSWESolver

hydraulics = FullSWESolver(
    nx=1, ny=1, dx=1.0, dy=1.0,
    bed_elevation=0.0, manning_n=0.0,
    active_mask=np.ones((1, 1), dtype=bool),
    device="cpu", maximum_dt=0.1,
)
hydraulics.set_water_depth(depth=0.2)
hydraulics.set_source_rates(rain=0.002, infil=0.001)
checkpoint = hydraulics.capture_state()
receipt = hydraulics.step_with_receipt(fixed_dt=0.1)
# A downstream consumer may fail; restore its own state and this hydraulic state.
# hydraulics.restore_state(state=checkpoint)
```

`step_with_receipt` retains native CFL selection, source clipping, hydraulic
fluxes, donor limiting, dry-depth semantics and accepted-step histories. Its
requested duration is a cap. Failed native stepping or receipt construction
restores the complete hydraulic checkpoint. The ordinary `step` and device-loop
entry points retain their existing execution paths. Recording does not modify
the stored hydraulic configuration or require a new checkpoint format.

## Fields and units

`transport_geometry()` returns public `nx`, `ny`, `dx`, `dy`, the active mask,
method, row order, source revision and receipt API version. Rows run south to
north. X-face arrays have shape `(ny, nx + 1)` and y-face arrays `(ny + 1, nx)`;
positive volumes point east and north respectively.

Each `AcceptedHydraulicStep` contains:

- Accepted start/end times, native step number and actual endpoint water depths.
- `qx_volume` and `qy_volume`: integrated, limited water transfers in **m³**.
  These already include transverse face width. They are never native discharge
  in m²/s or a reconstruction from cell momentum.
- `injection_depth` and `extraction_depth`: actual applied source and
  availability-limited infiltration in **metres**. Multiply by `dx * dy` for m³.
  The source kernels record these increments directly; long cumulative ledgers
  are not subtracted to recover a small new increment.
- Ordered immutable flux `stages` and split `sources`, plus the number of native
  FV2 CFL trials discarded before the accepted state.
- `absolute_face_volumes`: the sum of absolute accepted stage contributions,
  retained independently of their signed net volume.

FV1 source receipts precede its flux update. FV2 records both half-source
updates and both limited Euler flux evaluations with weight one half. An FV2
stage includes its native provisional input/output depth and evaluation time.
**These Runge–Kutta states are not consecutive physical time intervals.**
Consumers must preserve the quadrature information. `has_stage_reversal()`
reports a face with opposite signed accepted stage contributions. A consumer
restricted to constant-direction intervals must restore and retry a shorter
native step or reject that coupling attempt; silently using the net flow loses
transport. Accepted steps across a longer flow reversal must remain chronological.

Positive water below the native momentum dry threshold remains physical water.
The receipt does not delete it. A dry-throughout endpoint pair can still contain
rain and infiltration: a downstream interval consumer must resolve that source
chronology explicitly rather than discard the water or solute transfer.

## Execution and limitations

This is an explicit host receipt boundary. It currently uses the native public
checkpoint and downloads endpoint, face and source arrays. Native state and
solvers remain Warp based; the receipt path makes no claim of GPU throughput or
field-free coupling. Enabling its optional scratch invalidates captured graph
pointers outside capture. The ordinary graph execution path is not used by
`step_with_receipt`.

The extension introduces no dependency on a particular transport package. A
consumer can capture its own state, capture the native hydraulic state, obtain
one receipt, validate signs/units/water balance, advance solute, and restore both
if any part fails. Separate culvert and surface/subsurface exchanges need one
shared accepted link receipt; do not count that water again as an external sink.

Focused checks are `python -m pytest -q tests/test_transport_receipts.py`. They
compare ordinary and recorded native fields/histories exactly, verify source
availability limits and water balance, retain an actual FV2 reversal, and check
transactional restore. Validation during this integration used Python 3.12.16,
NumPy 2.5.5 and Warp 1.20.0 on **CPU** through an isolated source checkout. This
does not replace qualification in FloodWarp's pinned Python 3.14/Warp 1.17
environment, and no CUDA execution or performance result is claimed.
