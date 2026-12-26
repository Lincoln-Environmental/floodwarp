# Install and check FloodWarp

Use **CPython 3.14**. Linux x86-64 is the tested platform. Start with a
fresh environment, even if another project already uses Warp.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Choose an installation

The numerical core works with NumPy arrays on CPU. Add `ui` for the local
browser interface, bundled terrain workflow and map exports. Choose one
source below. A standalone wheel avoids downloading the repository's
research and validation archives.

**From a wheel** in the current directory, use the filename you downloaded.

```bash
python -m pip install './floodwarp-0.3.0-py3-none-any.whl[ui]'
```

For a core-only installation omit `[ui]`. The wheel contains FloodWarp's
Python code and example inputs. Pip also downloads the required dependencies.

**From GitHub** with Git installed, use the current main branch.

```bash
python -m pip install 'floodwarp[ui] @ git+https://github.com/Lincoln-Environmental/floodwarp.git@main'
```

Replace `main` with the full commit ID to repeat the installation later.
For a **local checkout or extracted source distribution**, run the following
in the directory containing `pyproject.toml`.

```bash
python -m pip install '.[ui]'
```

Use `python -m pip install .` for just the core. The optional `raster` extra
adds GeoTIFF I/O alone. The `plot` extra adds Matplotlib. Use `ui` for the
complete raster runner. The separate `nz` extra requires authorized access
to a verified FloodFM Data build and the national datasets. Regular models
and the bundled examples work without it.

## Verify the CPU solver

```bash
python -m pip check
floodwarp --version
floodwarp check
```

The first run compiles Warp kernels. A CUDA driver warning is expected on
CPU-only systems. The check starts dry on 80 closed, level cells, each
5 m by 5 m. Rain at 36 mm/h for 100 seconds adds exactly 1 mm. Across
2,000 m² that is **2 m³**. Look for `CPU check passed` and a residual close
to zero. A failed check exits with a nonzero code. No model files are written.

If the shell cannot find `floodwarp`, run `python -m floodwarp check`.
Use `python -m pip show floodwarp` to verify which installation the
interpreter sees. If pip cannot find a matching dependency, check
`python --version` and the platform before changing numerical pins.

## Run the local interface

1. Run `floodwarp ui` from a working directory where you can save results.
   Open <http://127.0.0.1:8765> on that computer.
2. Choose **Load small synthetic example**. Use an existing, writable
   **Output parent directory**. Select CPU for a first run.
3. Select **Validate & review**. Inspect the terrain, rainfall and boundaries,
   then choose **Launch reviewed model**.
4. Let the model reach 120 seconds. Open the new `floodwarp-…` directory
   and inspect `water_balance.csv` and `maximum_depth.tif`.

Keep the terminal open while working. Ctrl+C stops the server and its
active workers. Closing the browser alone leaves them running. The
[UI guide](UI.md) covers custom inputs, saving frames and reopening results.

## CPU and CUDA

Python models default to `device="cpu"`. With a compatible NVIDIA driver,
try `device="cuda:0"` for the first GPU. The UI's automatic setting prefers
an available CUDA device. The pinned Warp wheel includes its CUDA runtime
support. No separate CUDA toolkit is required for these examples.
Compare a small CPU run with the target device before scaling up.
