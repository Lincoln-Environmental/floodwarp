# FloodWarp

Model rainfall-driven surface flooding on a grid. Run a storm on CPU or
NVIDIA CUDA, inspect the water balance, and export depth maps. Use Python
for direct array inputs and batch runs, or the local browser interface for
terrain selection, model review and saved results.

[![CPU and package checks](https://github.com/Lincoln-Environmental/floodwarp/actions/workflows/cpu-smoke.yml/badge.svg?branch=main)](https://github.com/Lincoln-Environmental/floodwarp/actions/workflows/cpu-smoke.yml?query=branch%3Amain)
[Install](docs/quickstart.md) · [Manual](docs/) · [Examples](docs/examples/) · [Validation](https://github.com/Lincoln-Environmental/floodwarp/blob/main/validation/README.md) · [Changelog](CHANGELOG.md)

## Install and check

Use **CPython 3.14** in a fresh environment. Linux x86-64 is the tested
platform. You can run the first example without a GPU or any external data.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'floodwarp @ git+https://github.com/Lincoln-Environmental/floodwarp.git@main'
python -m pip check
floodwarp check
```

If you have the source checkout, install with `python -m pip install .`
from the project root. To skip the large research archives, install the
wheel from the **floodwarp-distributions** artifact of a successful
[main build](https://github.com/Lincoln-Environmental/floodwarp/actions/workflows/cpu-smoke.yml?query=branch%3Amain)
using the [wheel instructions](docs/quickstart.md).

The check rains on a closed, flat basin for 100 seconds. Expect **1 mm of
water in every cell**, **2 m³ of storage** and a residual near zero. Warp
compiles kernels on the first run. On CPU-only machines it may report that
the CUDA driver is unavailable. You can also run `python -m floodwarp check`.

## Run a storm in Python

This example applies 36 mm/h to an initially dry grid. Direct inputs use
metres and seconds. The model has closed walls unless you supply other
boundary faces.

```python
import numpy as np
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, diagnostics

terrain = terrain_from_array(
    elevation=np.zeros((8, 10)), dx=5.0, dy=5.0,
    row_order="south_to_north", vertical_datum="local",
)
model = create_model(terrain=terrain, rainfall=36.0 / 3_600_000, device="cpu")
advance(model=model, end_time=100.0)
print(diagnostics(model=model)["storage_m3"])
```

Try [storm.py](docs/examples/storm.py) to route water down a slope with
an open outlet, then [restart.py](docs/examples/restart.py) to continue
from a checkpoint. See the [input guide](docs/INPUTS.md) for rainfall
series, spatial roughness, infiltration, stages and solver settings.

## Run a model in the browser

Install the `ui` extra in the same environment. From a checkout use
`python -m pip install '.[ui]'`. From GitHub, run

```bash
python -m pip install 'floodwarp[ui] @ git+https://github.com/Lincoln-Environmental/floodwarp.git@main'
floodwarp ui
```

Open <http://127.0.0.1:8765> on the same computer. Choose **Load small
synthetic example**, select an existing output parent and click
**Validate & review**. After checking the inputs, click **Launch reviewed
model**. The example simulates 72 seconds of rainfall and 48 seconds of
drainage. Ctrl+C stops the local server and its active workers.

The run directory contains `water_balance.csv`, `boundary_flow.csv`,
`checkpoint.npz` and `run_config.json`. Open `final_depth.tif` for water
present at the end of the run. Each cell in `maximum_depth.tif` records
its own peak, which may occur at a different time from its neighbours.

![Orton Bradley terrain and selected coastal stage faces on OpenStreetMap](docs/ui-orton-map.png)

- [UI guide](docs/UI.md) covers terrain selection, controls and saved runs.
- [Spatial inputs](docs/UI_SPATIAL.md) covers aligned rasters, boundary
  faces and the separate 72-hour Orton Bradley preset shown above.
- [run_raster.py](docs/examples/run_raster.py) runs the small example
  headlessly after `python -m floodwarp.ui_example` copies the inputs.
- NZ Quick Model requires a separately authorized FloodFM Data build and
  national datasets. The core, UI and examples run without them.

## Model formulations, resolution and limitations

Adaptive MUSCL–Hancock (`fv1_hancock`) is the default. Use
`solver_method="fv1"` for corrected first-order finite volume or
`solver_method="li"` for local inertia in Python. FV2, subgrid and
static-grid research methods have separate limitations. For CUDA, select
a supported device such as `device="cuda:0"` with a compatible NVIDIA
driver. See the [release notes](docs/RELEASE_NOTES_v0.3.0.md) for
precision and checkpoint compatibility.

Review the [Orton Bradley maps and hydrographs](https://github.com/Lincoln-Environmental/floodwarp/blob/main/BENCHMARKS.md),
[formulations and resolution study](https://github.com/Lincoln-Environmental/floodwarp/blob/main/BENCHMARKS.md#model-formulations-resolution-and-limitations)
and [validation records](https://github.com/Lincoln-Environmental/floodwarp/blob/main/validation/README.md) before interpreting results.
A small water-balance residual checks conservation. Site-specific flood
predictions also need appropriate terrain, boundary conditions, calibration
and independent validation against observations.

## Documentation and development

From the repository root, build the searchable Sphinx manual and run
the regression suite.

```bash
python -m pip install -e '.[docs,test,ui]'
python -m sphinx -n -W --keep-going -b html docs docs/_build/html
python -m pytest -q
```

Open `docs/_build/html/index.html`. The same manual is available in the
**floodwarp-manual** build artifact. See [Contributing](CONTRIBUTING.md)
for the development workflow.

Developed by Patrick Durney. Copyright Lincoln Agritech Ltd.
[AGPL-3.0-only](LICENSE) · [Scientific and data attribution](THIRD_PARTY_NOTICES.md)
· [Responsible use](DISCLAIMER.md) · [Citation](CITATION.cff).
Attributed elevation data retain their CC BY 4.0 licence.
