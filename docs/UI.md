# Local FloodWarp interface

For spatial coefficients, explicit stage faces and the retained Orton Bradley
workflow, see [the spatial UI guide](UI_SPATIAL.md).

Install on Python 3.14 with `python -m pip install 'floodwarp[ui]'`, or use
`python -m pip install '.[ui]'` from this source checkout. Launch with
`python -m floodwarp.ui` and open **http://127.0.0.1:8765**. The server binds
only to loopback. Use the printed IP address; other Host headers are rejected.
The optional extra adds raster/vector IO and plotting; the browser server uses
Python's standard library. Core solver imports do not load these dependencies.
Ctrl+C shuts down the server and stops its active hydraulic and NZ preparation workers. Closing or refreshing a browser tab leaves the server running.

This is a single-user local tool. It reads paths on the computer running
Python. Browse selects a path without uploading/copying rasters. It has one
active run per server and no accounts, cloud execution, GIS editing, automatic
restart or scheduling. Polling and refreshing the page do not restart a run.
After restarting the server, open a completed run by its output directory. Interrupted runs retain their logs and the last complete checkpoint. Port 8765 must be free.

## Small included example

Click **Load small synthetic example**, select an existing output parent,
then **Validate & preview** and **Run**. The 12×16, 5 m synthetic DEM, mask,
dimensionless scaling raster, declared-CRS GeoJSON and rainfall CSV ship in
both distributions. The example lasts 120 s, including 48 s of zero rainfall
after its 72 s event. It is an installation control, not real terrain.
`python -m floodwarp.ui_example` copies the installed input set to a new
`floodwarp-example` directory for editing. It refuses to overwrite that directory.

## Terrain, domain and rainfall

### Choose a model area on the map

Under **Terrain & domain**, open **Choose model area on map**. Browse to a
local GeoTIFF or georeferenced NetCDF DEM, open it on the map, and select the
elevation variable when several are available. Turn on **OpenStreetMap** for
map context. The DEM coverage outline and drawing tools also work offline.
Choose **Draw area**, click at least three corners, then choose **Use selected
area**. Set rainfall and the remaining model inputs before validating and
launching through the shared review.

The map picker reads the selected window. Projected metre grids keep their
native spacing. For longitude/latitude DEMs, enter a projected metre CRS and
cell size. The picker uses nearest-neighbour elevation samples and records
that choice. Enter the source vertical datum when the DEM does not record it.
The review shows any NoData cells or selections that extend outside the DEM.

With the optional NZ dependencies installed, this picker also
opens a tiled national NetCDF directly from a local folder or mounted drive.
Use **NZ Quick Model** for automated catchment delineation, HIRDS rainfall
and national land-use and soil inputs. Quick Model accepts the national
terrain file or its dataset directory and uses the other sources in that
directory.

For direct DEM entry, supply a single-band, north-up, unrotated GeoTIFF with a
projected metre CRS.
Elevation values and resolution are preserved. State its vertical datum;
`local` explicitly means an unrecorded local datum, not a datum transformation.
Metadata conflicts are rejected. Row orientation uses `floodwarp.inputs`:
rasters are north-first, solver arrays south-first, and output rows are restored.

Choose all valid DEM cells, an exactly aligned binary GeoTIFF, or polygons in
one GeoPackage layer / a GeoJSON FeatureCollection. Polygon features must be
valid Polygon or MultiPolygon geometries with a declared CRS. GeoJSON must
include a named `crs` member, such as
`"crs":{"type":"name","properties":{"name":"EPSG:2193"}}`;
use GeoPackage for GIS interchange that preserves CRS without this older
GeoJSON convention. Missing/invalid CRS is rejected, never guessed.
Pyogrio reads geometry, Pyproj validates CRS, and Rasterio transforms geometry
into the DEM CRS and rasterises directly on its grid. The inclusion rule is
Rasterio `all_touched=False`: cell centres inside the polygon, with its standard
Bresenham edge treatment ([Rasterio features](https://rasterio.readthedocs.io/en/stable/topics/features.html)).
The resulting domain intersects valid DEM cells. Empty intersections fail.
Mask raster values must be 0/1 or NoData; NoData is inactive. Enclosed holes
remain inactive. No terrain resampling, filling, breaching or conditioning occurs.

All raster fields require the same shape, CRS, transform and cell spacing as
the DEM. A mismatch means exporting the field onto that exact grid in GIS
before running. Scaling maps must cover every active cell with finite,
non-negative values. Zero is valid. NoData within the active domain fails.
There is no normalisation: **local rainfall = hyetograph × multiplier**.
The preview reports the active multiplier range. A multiplier is dimensionless,
not an absolute rainfall-rate raster.

The downloadable example uses exactly `time_h,rainfall_mm_h`. Times start at
zero, are finite and strictly increasing, and have at least two nodes.
Intensities are finite, non-negative mm/h. Linear interpolation follows the
existing FV1 forcing integration. Convert hours ×3600 to seconds and mm/h
÷3,600,000 to m/s. Supply an explicit final zero-intensity node to define the
end of the event; a zero node is appended at the requested simulation end
for recession. Nonzero event endings are rejected, so the final intensity is
never extended through recession. Simulation duration must cover the full
rainfall CSV. Discharge in m³/s is not supported as rainfall.

## Settings and boundaries

### Review and launch

Use **Validate & review** to inspect the exact active hydraulic domain, terrain,
Manning roughness, rainfall multiplier and hyetograph, infiltration and boundary
faces that the worker will use. The review lists the resolved solver and
numerical settings. A supplied contributing catchment is shown as a dashed
outline. Time-varying stage boundaries show the complete water-level series,
affected faces, datum and forcing source alongside the rainfall review.
Select **Launch reviewed model** once the inputs are ready. Editing inputs
invalidates an in-progress or completed review. The worker checks the reviewed
file identities and prepared fields before running.

Select **Stop run** in the progress panel to stop the active simulation.
The run is marked **Stopped** and its last completed checkpoint and written
diagnostics remain in its output directory.

### Explore completed runs

Enter a saved run directory or select **Find runs** under a results parent.
Click a mapped footprint to choose among runs covering the location. Older
runs can be opened directly from their depth rasters even when they predate
`map.json`. The result view shows maximum and final depth, exported boundary
flow, water balance and runtime as available. The inundation area counts
native active cells at or above the chosen maximum-depth threshold. Opening
saved results after restarting the local server reads the saved files.

### 3D saved results

Opening a saved run with recorded frames loads its animation in the results
browser. **Open 3D animation** opens the same viewer in its own tab. The viewer
uses WebGL2 and works with the standard UI installation. Rotate, pan, zoom or
switch to plan view. Play, scrub or step through actual saved output times.
The rainfall and discharge charts track the selected time. The depth colour
scale starts at 0.01 m, includes a 0.05 m reference and uses its lowest colour
for shallower saved wet cells. Enter a **Minimum displayed depth (m)** to hide
shallower water and recalculate the visible wet area. Clear the field to
restore all recorded wet cells. Use opacity to see the terrain beneath the
water. Older runs with final depth and compatible terrain show a labelled
final snapshot.
Saved results distinguish checksum-verified terrain from archived terrain that
matches the grid and active mask but lacks proof of elevation identity. Both
views label that historical uncertainty. An external DEM requires a matching
recorded file hash. Missing or incompatible terrain leaves saved depth and
diagnostics available. The viewer draws each wet cell at its saved bed elevation
plus depth over its native footprint. Vertical terrain faces join adjacent
active cell tops while preserving the stored elevations and wet mask.
New runs save the terrain with their result rasters. Check **Record depth
frames for the 3D viewer** before review and enter a 3D depth frame
interval. The two setup panels share this recording choice. Leave the frame
interval blank to use the diagnostic interval. Review shows whether
recording is on and the resolved interval. With recording on, FloodWarp
also saves the initial and final states. Diagnostics store rainfall, flow
and water balance at their own cadence. Frame capture adds depth transfers and encoding.
An independent cadence also adds solver stops at the requested sample times.

Hillshade works offline. OpenStreetMap textures load only when selected.
For optional local NZ aerial imagery, set `FLOODWARP_NZ_AERIAL_DIRECTORY`
to the local imagery cache. The viewer
can then request those tiles and display their attribution and coverage.

### NZ Quick Model

The link appears in the top navigation of the FloodWarp local UI. In PyCharm,
run `src/floodwarp/ui.py` using the FloodWarp project interpreter. That
interpreter uses the preparation code shipped with FloodWarp.

Creating a new NZ preparation requires the optional GIS dependencies and
access to the pinned private `floodfm-data` 0.2.0 build. Install from the
FloodWarp checkout using the approved local wheel for that dependency:

```sh
python -m pip install -e '.[ui,nz]' /path/to/floodfm_data-0.2.0-py3-none-any.whl
```

The authorized wheel must contain the private source at revision
`2232c79019fe71353c3f091ca7fa2aaa3bc1d5ea` with the reviewed hydraulic solver
factory patch (stable patch ID `d648397b2ee18b9e0964ad2c03702eeb8ac01a03`).
Request the wheel from the FloodFM Data maintainer. The 0.3.0 release includes
the adapter and checks the installed provider source digest. It does not grant
access to that provider or national assets. Opening manual models, existing
preparations and saved results uses the ordinary UI installation.

New NZ preparations bind exported physical settings and input files to the
preparation manifest. An edited export requires a new preparation. Legacy
archives show an unverified historical identity and a fresh field signature
for the current review and worker.


The pinned build uses FloodFM Data revision
`2232c79019fe71353c3f091ca7fa2aaa3bc1d5ea` with its hydraulic diagnostic factory
interface. Dataset assets stay local. Portable datasets contain a checksummed
`manifest.json`. National sources include the local LiDAR and routing NetCDFs,
LINZ coastline, HIRDS archives, LUCAS land use and FSL soil mapping. Select the
national directory or one of its named DEM files. The **Choose model area on
map** workflow handles a standalone local GeoTIFF or georeferenced NetCDF.
Existing NZ preparations can be reviewed with the standard UI installation.

Open the offline map, confirm an outlet or draw a polygon, delineate the
catchment, and choose a source-backed storm. **Prepare & review** and **Review
prepared model** open the shared review. Quick Model performs source discovery
and the terrain, rainfall, land-use and soil coverage checks. The default hydraulic grid is 10 m where available. Choose 5 m where
the local source supports it. Portable datasets use their prepared grid.
The routing DEM has its own resolution. Select adaptive MUSCL–Hancock (the
default) or corrected FV1. Choose a source-backed rainfall duration and set the
dry recession separately. Set recession to zero to stop at the end of rainfall.
Set diagnostic and checkpoint intervals and, when recording frames, the
animation interval. A checkpoint interval of zero saves at every diagnostic.
Time-varying prescribed stage requires Hancock and coverage through the end of
recession. Review shows a conservative memory estimate for the selected solver
and grid. Runtime is unmeasured for these configurations.

FloodWarp uses the ordinary local input path to execute the reviewed model.
`preparation.json` records the selected settings, preparation coverage,
boundary assumptions, source manifest and input identities.

Under **Assessment**, choose **Lake tributary or drawn downstream boundary**
for an inland outlet. Confirm the stream upstream of the outlet, then choose
**Draw downstream boundary**. Click across the stream, finish the line, and
delineate. You can also use the confirmed point as the outlet. In **Preparation
options**, select FREE outflow or enter a constant absolute water level in
NZVD2016. Review shows the actual hydraulic faces.

For a coastal stream, choose the floodplain, drainage watershed only, or full
receiving-bay watershed in **Hydraulic scope**. The full-bay option uses a line
drawn across the bay mouth and the local LINZ shoreline dataset. National map
tools offer local elevation, optional DEM hillshade and the LINZ shoreline.
Optional channel Manning values apply to confirmed channel cells. Surveyed
circular culverts use corrected FV1 and the supplied invert elevations.

The NZ preparation code was ported from `floodwarp-nz-demo/dev`
`80a40670db58939c712480fe821e124e560de80b` onto FloodWarp `dev`
`2190a6af`.

The interface starts adaptive Hancock on an initially dry, uniform grid. It
shows FP64 state storage separately from the FP32 Manning depth-power
arithmetic. An explicit ordinary FV1 selection uses limited-linear bed
reconstruction, dry-fan trace CFL revision 2, FP64 arithmetic and sparse
execution. Saved requests without a solver method resolve to FV1 with
constant-bed reconstruction and the original doubled-depth CFL bound. The matched
Orton Bradley profile uses its archived constant-bed settings. Ordinary runs
use contact HLL, velocity-extrapolated stages, CFL 0.4, dry depth 1e-4 m and
factory timestep bounds 0.001–60 s. The preview reports CUDA graph support,
and the run configuration and metrics record the resolved settings.

Manning n defaults to 0.03 s/m^(1/3). Uniform constant infiltration capacity
defaults to 0 mm/h, explicitly converted to m/s. Automatic device selection
chooses the first available CUDA device, otherwise CPU; CPU and individual
available CUDA devices can be selected. The visible run summary reports the
resolved device, solver, boundary, roughness and infiltration even when settings
are collapsed.

**Closed** reflects at every domain interface. **FREE/outflow** opens active
raster edges and interfaces adjoining inactive cells connected to the outside
through four-neighbour inactive cells. Enclosed inactive/NoData holes remain
closed. Thus polygon/mask exterior boundaries can drain; the preset does not
open every masked interface. The summary reports the number of FREE faces.
No coastal stage is inferred from elevation. For selective outlets and stages, supply explicit boundary faces as described in the spatial UI guide. These are existing closures, not new boundary
laws. Preview the selected domain before choosing the boundary preset.

## Execution, outputs and replay

Run validates configuration before spawning a separate Python worker. Inputs
are checksum-checked again in that worker; changing inputs after validation
fails explicitly. Large arrays are loaded for preparation, then released by
the server; progress requests read only small status files. The worker loads
its run once. Progress advances at the chosen diagnostic interval (default
60 simulated seconds) and can stay at zero while kernels compile. Shorter
intervals give more frequent progress. Checkpoint and animation times can be
set independently. Every output cadence includes the exact final time once.

Each run creates a distinct `floodwarp-<UTC timestamp>-<unique suffix>` directory:

| File | Meaning |
|---|---|
| `maximum_depth.tif` | Cellwise event maximum water depth, metres |
| `final_depth.tif` | Simultaneous depth at the requested final time, metres |
| `water_balance.csv`, `diagnostics.json` | Sampled cumulative source/boundary volumes in m³, storage and residual |
| `boundary_flow.csv` | Interval-mean aggregate boundary inflow/outflow in m³/s; not a selected river outlet |
| `checkpoint.npz` | Atomic restart at the last completed checkpoint time |
| `viewer/` | Opt-in instantaneous depths, terrain and animation metadata |
| `run_config.json` | Inputs/checksums, interpretation, domain/grid, resolved numerical settings, device, version/source and actual final time |
| `status.json`, `run.log` | Progress/completion/failure and detailed worker output |

Output GeoTIFFs preserve the complete DEM grid, CRS, transform, active mask
and datum. Inactive cells are NoData. Maximum depth records the peak in each
cell and final depth records a simultaneous state. The default time series
contains scalar diagnostics. The initial checkpoint is followed by checkpoints
at the selected interval. A later failure retains the last complete checkpoint
and flushed diagnostics. The UI shows the error and log link, including
abnormal worker exits.

The reusable `floodwarp.ui_runner` module can prepare and execute the same run
without a browser. For restart, construct `RunConfig` from the saved `config`,
then call `prepare_run`, `create_run_model` and
`floodwarp.model.load_checkpoint(model=model, path=checkpoint_path)`.
Keep input files unchanged and verify their recorded SHA-256 identities.
`create_run_model` binds the spatial multiplier into direct-model checkpoint
identity. Full-SWE checkpoints record the symmetric thin-film flux as revision 2.
Checkpoints without a matching flux revision require the producing version to
resume. Their saved outputs remain available for review. To continue beyond the
original duration, provide an explicitly
extended rainfall series and follow the ordinary API's forcing identity rules;
there is no UI resume operation.

The interface supports rainfall-driven full SWE with spatial roughness,
uniform or spatial infiltration, and explicit FREE and prescribed-stage faces.
The Python API also supports local inertia and experimental SGS.
Completion does not establish calibration, observed-event validation or grid
convergence. The existing scientific evidence applies within its recorded scope.
