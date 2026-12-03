# FloodWarp v0.3.0

Ordinary models use adaptive MUSCL–Hancock. Select `fv1` for corrected first-order fluxes or `li` for local inertia. The supported numerical precision and CUDA graph defaults carry forward from the qualified solver configurations. FV2, reconstruction experiments, static mesh and subgrid methods retain their research status.

The local UI prepares projected GeoTIFF and georeferenced NetCDF areas, reviews the resolved physical fields, launches and stops workers, and opens completed runs by directory or map footprint. Diagnostics, checkpoints and optional instantaneous depth frames have independent intervals. The offline 3D viewer opens recorded animations or historical final states, with a typed minimum displayed depth.

NZ Quick Model is integrated and optional. Authorized users supply the pinned private FloodFM Data build and local datasets. The UI checks its installed Python sources before preparation. The preparation manifest identifies each exported hydraulic input with SHA-256. Reopening changed files fails verification. Historical preparations explicitly identify their provenance limitations and record the fields reviewed for the new execution.

FV1 and Hancock checkpoints using the corrected symmetric thin-film flux record revision 2. To continue an older checkpoint, use its producing release. To run the current formulation, start a new run from the original inputs. Saved depths and hydrographs remain accessible through the results browser.

The historical LISFLOOD-FP oracle, local-inertia implementation, runtime receipts and previous benchmark evidence remain in the repository at their original revisions. The installable archives carry runtime code, bundled viewer assets, licensing and user guides. National datasets and the private preparation provider are distributed separately by their owners.
