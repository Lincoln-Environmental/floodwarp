# Resident Rust CPU hydraulics

Use stable Rust and a system linker to build the CPU wheel. Use the same
Python 3.14 environment for both packages. A prebuilt CPU wheel needs
neither Rust nor a GPU driver at runtime.

```sh
GPU_EXECUTION_NATIVE_WHEEL=cpu python -m pip install ../Gpu-execution
python -m pip install '.[test]'
FLOODWARP_RUST_CPU=1 python -m pytest tests/test_rust_hancock.py
```

```python
from floodwarp.model import advance, create_model, diagnostics

model = create_model(terrain=terrain, device="rust:cpu", threads=4,
                     execution_mode="auto", timestep_predictor="damped",
                     rainfall=1.e-5, explicit_maximum_dt=1.)
with model.solver as solver:
    print(solver.prepare())
    print(advance(model=model, end_time=60.))
    print(diagnostics(model=model), solver.execution_diagnostics())
```

The same device works with `create_overland_solver`. Select one thread for
qualification. The default is four per worker. Close workers promptly when
using several models. The CPU wheel and direct Vulkan wheel are different
builds of the same package. Use separate environments for these wheels or
point SURFACE_CPU_BIN at a locked release build in a source installation.

Structured explicit Hancock uses FP64 state, contact HLL, adaptive, MC or
minmod slopes, one-sided free outflow, velocity-extrapolated stage curves,
spatial Manning, rainfall, exponential losses and the standard donor and
CFL gates. Uniform and graded spacing are supported. Use dense or compact
to pin the schedule. Auto chooses between these schedules at trial boundaries.
The work counters include rejected trials. Use capture_device_state and
restore_device_state for a resident checkpoint or save_checkpoint and
load_checkpoint for an external restart. Restore after an interval error.
Accepted-clock replay, gauges and control rebinding use the shared resident
trajectory interface. Local meshes, structures, pressure projection and
native derivatives are outside this release.

Run the matched peak window with the [verified release inputs](../examples/orton_bradley/README.md)
and rasterio. Each duration starts from the original dry terrain.

```sh
python -m examples.orton_bradley.rust_cpu orton_bradley_v0.1.0 cpu-results
```
