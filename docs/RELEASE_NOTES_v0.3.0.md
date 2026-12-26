# FloodWarp v0.3.0

Ordinary models use adaptive MUSCL–Hancock. Select `fv1` for corrected first-order fluxes or `li` for local inertia. Hancock uses FP64 state, faces and predictor, with FP32 Manning depth power. Corrected FV1 uses limited-linear bed reconstruction, source-aware trace CFL and sparse execution. Supported CUDA devices use graphs automatically. Explicit method, precision and execution settings remain available. FV2, reconstruction experiments, static mesh and subgrid methods retain their research status.

The local UI prepares projected GeoTIFF and georeferenced NetCDF areas, reviews the resolved physical fields, launches and stops workers, and opens completed runs by directory or map footprint. Diagnostics, checkpoints and optional instantaneous depth frames have independent intervals. The offline 3D viewer opens recorded animations or historical final states, with a typed minimum displayed depth.

NZ Quick Model is integrated and optional. Authorized users supply the pinned private FloodFM Data build and local datasets. The UI checks its installed Python sources before preparation. The preparation manifest identifies each exported hydraulic input with SHA-256. Reopening changed files fails verification. Historical preparations explicitly identify their provenance limitations and record the fields reviewed for the new execution.

FV1 and Hancock checkpoints using the corrected symmetric thin-film flux record revision 2. To continue an older checkpoint, use its producing release. To run the current formulation, start a new run from the original inputs. Saved depths and hydrographs remain accessible through the results browser.

The historical LISFLOOD-FP oracle, local-inertia implementation, runtime receipts and previous benchmark evidence remain in the repository at their original revisions. The installable archives carry runtime code, bundled viewer assets, licensing and user guides. National datasets and the private preparation provider are distributed separately by their owners.

The tested installation uses Python 3.14 on Linux x86-64, CPU and NVIDIA RTX 4070 Ti SUPER. Use the core package for array inputs, `[raster]` for GeoTIFF IO or `[ui]` for the local interface. NZ preparation additionally requires the authorized provider, its verified Python sources, the `[nz]` dependencies and local data.

The installed empirical advisor retains the frozen research model. Its event-fidelity supplement uses 48 archived matched-recession events and the study's independent terrain-group validation. Relative peak discharge at 10 m has support. Other event-fidelity objectives abstain. The ordinary catchment advisor continues to use a matched pilot when supplied.

Closing the server stops its active workers. Hydraulic results become available after output publication and successful worker exit. Reopen completed runs by directory after restarting the interface.

## Qualification cases

On an RTX 4070 Ti SUPER, the retained 1000 × 1000 cell plain spatial storm reached eight hours in 11.00 s end to end (10.02 s hydraulic, 11,073 accepted steps). This case fixes tiled Hancock and FP64 Manning power in its historical configuration. The peak sampled process allocation was 660 MiB and the water-balance residual was −1.63 × 10⁻⁹ m³. [Case definition](https://github.com/Lincoln-Environmental/floodwarp/blob/main/validation/hancock_long_storm_review/cases.json)

The NZ receiving-bay check used the v0.3.0 default Hancock arithmetic, a 10 m grid, HIRDS rainfall, spatial Manning roughness, FSL-derived exponential infiltration and 81 prescribed coastal stage faces. The six-hour CUDA run on 165,661 active cells closed to 1.72 × 10⁻⁹ m³. Its 13 recorded frames reopened in the browser. [Input and provenance guide](UI.md)
