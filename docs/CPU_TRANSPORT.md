# Packed CPU transport

## Selecting the solver

`linear_preconditioner="auto"` selects a packed multigrid V-cycle for
implicit CPU transport. Supply `"diagonal"` to compare with Jacobi scaling.
An explicit `"packed"` request requires a CPU. A diagonal system with no
intercell transfers needs only diagonal scaling. CUDA keeps diagonal scaling
by default. For stationary single-layer diffusion, see the separate
[parallel Warp cycle](NATIVE_TRANSPORT.md#parallel-diffusion-cycle).

`TransportSolver` and `TransientTransportSolver` retain the SSPRK2/MUSCL
time integration default. Select `method="backward_euler", advection="upwind"`
to run an implicit solve. `CoupledTransportSolver` includes the directed
transfers between domains in the same hierarchy. Particle walks, explicit
stages and time-step controls are unchanged.

`SedimentTransportSolver` uses the same choice for the suspended load.
Settling, entrainment and bed mass are accounted for separately. Surface
hydraulics remain explicit. Stationary diffusion on a fully active FP64
layer with a diagonal tensor and zero discharge uses a specialized packed
stencil. Other implicit systems use the general packed hierarchy.

Local grids apply the cycle inside BiCGSTAB for dispersive transfers.
The positive upwind mixture solver first tries four ordinary sweeps. If
more work is needed it tries a packed correction using the same donor and
counterflow volumes. A correction must improve the scaled fixed-point
residual and preserve nonnegative tracer values. Ordinary sweeps check
convergence and the original iteration cap still applies.

## Numerical checks

The hierarchy stores a positive diagonal and directed donor and dispersion
links. Structured levels aggregate pairs along each axis. General graphs
use bandwidth ordering and groups of up to four. Restriction sums residuals
and prolongation applies a constant correction. On a monotone operator the
coarse equation is `P.T @ A @ P`. The preconditioner limits outgoing weights
when necessary and uses only primary face terms for general tensors. The
full operator still supplies the Krylov residual, including cross terms and
boundary fluxes. Mass, positivity and retry checks retain their tolerances.

Changing hydraulic receipts, retry durations and flow reversals refresh the
coefficients. Backward Euler derivatives freeze the tangent levels and use
the transposed hierarchy for the adjoint. The rectangular, axis-aligned
setup constructs the same harmonic face coefficients in arrays and sums the
six physical faces in the original order. Full tensors and sloping terrain
retain the general stencil assembly where supported.

Run `python -m pytest -q tests/test_packed_transport_cpu.py`. The checks cover
a 3D discrete cosine solution on an odd grid, a shortened last step,
reversed flow, exchange mass, coarse matrices and transpose dot products.

## One-step CPU measurements

The closed grid has 384 × 256 unit cells, water volume 0.3 per cell,
settling velocity 0.03 and initial bed inventory 0.1. These timings include
solver creation, reset, interval preparation, hierarchy setup, settling and
one accepted step. The implicit column includes hierarchy setup. Values
are medians of five warm runs per method with alternating order and garbage
collection before timing. Each trial checks the combined suspended and bed
budget. Both paths use the vectorized face assembly.

| Dispersion | Iterations, diagonal / packed | Total diagonal | Total packed | Implicit diagonal / packed |
|---:|---:|---:|---:|---:|
| 0.05 | 9 / 4 | 487 ms | 442 ms | 174 / 145 ms |
| 8 | 77 / 11 | 2,332 ms | 636 ms | 2,020 / 326 ms |

With the previous scalar setup, total packed time was 3,607 ms at 0.05
and 3,787 ms at 8. The weak case was close to diagonal with that setup.
Most of the reduction in the weak case comes from preparing the faces
and rates faster.

Each run used a single pinned CPU thread, FP64, a one-second step, upwind
advection, a relative tolerance of 1e-10 and restart 30. The first compilation
is excluded. The setup cost can dominate on small grids and easy steps.
The measurements describe these cases on a shared CPU.

### Reproduce the comparison

Run this example in the package environment on one CPU core. The loop
reports total milliseconds and the last iteration count.

```python
from statistics import median
from time import perf_counter
import numpy as np
import gc
from floodwarp.sediment import SedimentTransportSolver
from floodwarp.transport import FlowInterval, StructuredGrid3D

nx, ny, nz = 384, 256, 1
grid = StructuredGrid3D(nx, ny, nz, x_faces=np.arange(nx + 1),
                        y_faces=np.arange(ny + 1), z_faces=np.arange(nz + 1))
initial = np.random.default_rng(815).uniform(.25, 1.25, grid.shape)
options = dict(backend="warp", method="backward_euler", advection="upwind",
               maximum_time_step=1., linear_relative_tolerance=1.e-10,
               linear_maximum_iterations=1200)
for d in (.05, 8.):
    times = {"diagonal": [], "auto": []}
    iterations = {}
    packet = FlowInterval(0., 1., .3, .3, 0., 0., 0., dispersion=d)
    for trial in range(6):
        for choice in list(times)[::1 if trial % 2 == 0 else -1]:
            gc.collect()
            start = perf_counter()
            solver = SedimentTransportSolver(grid, settling_velocity=.03,
                                             linear_preconditioner=choice, **options)
            solver.reset(initial, water_volume=.3, bed_inventory=.1)
            report = solver.advance(packet)
            elapsed = perf_counter() - start
            assert solver.accepted_steps == 1 and solver.rejected_steps == 0
            assert abs(report.budget.mass_error) < 1.e-7
            iterations[choice] = solver.linear_iterations
            del solver
            if trial:
                times[choice].append(1000 * elapsed)
    for choice in times:
        print(d, choice, median(times[choice]), iterations[choice])
```
