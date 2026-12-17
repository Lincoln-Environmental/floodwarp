# Attribution and provenance

FloodWarp's hydraulic code is extracted from Lincoln-Environmental/Overlander
at `ba503b8bde51d3f212199e81efc7038d9fffecc8`. Copyright Lincoln Agritech Ltd. Developed by Patrick Durney. The rights holders authorised release under
**AGPL-3.0-only**; see LICENSE and COPYRIGHT. No prior Git history
or archived research branches are copied. Per-module source hashes and
extraction changes are in `docs/extraction.json` and `docs/numerical_integrity.json`.

## Orton Bradley Park terrain (historical dataset identifier: Purau)

Contains data sourced from the LINZ Data Service licensed for reuse under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Follow the [LINZ elevation attribution guidance](https://www.linz.govt.nz/products-services/data/licensing-and-using-data/attributing-elevation-or-aerial-imagery-data).

Credit Environment Canterbury, Christchurch City Council where applicable,
Aerial Surveys, Landpro, AAM NZ, and Toitū Te Whenua Land Information New Zealand.
The local derivative lists multiple source surveys; all their official STAC
collection licences were checked as CC-BY-4.0. Exact catalogue URLs, provider
roles, source hashes and modifications are in `examples/purau/provenance.json`.
The derivative cannot be attributed to a single survey at pixel level.
It had already been hydraulically conditioned. The full-domain release exports
the authoritative existing 5 m elevations unchanged, with the physical active
mask. The small installation example crops and reorients the same model.
Attribution does not imply endorsement.

Horizontal coordinates are NZTM2000 / EPSG:2193; elevations are metres NZVD2016,
as confirmed by the model owner for this release. No datum conversion or
vertical adjustment was applied. Original metadata and internal dataset names
remain preserved as historical provenance. The small crop uses FREE boundaries;
the full matched benchmark uses its established stage-0 coastal contacts.

## Scientific influence and independent numerical references

FloodWarp development was inspired in part by LISFLOOD-FP, which was also
used as a numerical validation benchmark. FloodWarp's local-inertial solver
draws on the formulation described by Bates, Horritt and Fewtrell (2010);
its FV1 solver uses established first-order finite-volume shallow-water
methods, including methods documented for LISFLOOD-FP by Shaw et al. (2021).
The FloodWarp CPU/GPU implementation was developed independently in Python
and NVIDIA Warp. Independent implementation does not mean independent
invention of the numerical methods.

Relevant scientific references:

- Bates, P. D., Horritt, M. S. and Fewtrell, T. J. (2010).
  A simple inertial formulation of the shallow water equations for
  efficient two-dimensional flood inundation modelling.
  Journal of Hydrology, 387, 33-45.
  https://doi.org/10.1016/j.jhydrol.2010.03.027
- Shaw, J., Kesserwani, G., Neal, J., Bates, P. and Sharifian, M. K. (2021).
  LISFLOOD-FP 8.0: the new discontinuous Galerkin shallow-water solver
  for multi-core CPUs and GPUs.
  Geoscientific Model Development, 14, 3577-3602.
  https://doi.org/10.5194/gmd-14-3577-2021

Validation arrays are outputs of separate LISFLOOD-FP ACC/FV1 runs, not
FloodWarp-generated targets. `validation/fixtures/manifest.json` records
their source paths, binary hashes, version, controls and file hashes.
The LISFLOOD-FP executable and source code are not shipped with, linked
into or required by FloodWarp's production package.

LISFLOOD-FP 8.3 distributes its source under GNU GPLv3:
https://github.com/ihaseeburrehman/LISFLOOD-FP-8.3 .
The validation-only `validation/lisflood_fp_free_boundary.py` is a
NumPy re-expression of the LISFLOOD-FP 8.3 FREE1 boundary recurrence in
`source/boundary.cpp`, including operation ordering for FP32/FP64 comparisons.
It is not imported by production hydraulic modules and does not constitute
a runtime dependency on LISFLOOD-FP. The historical hybrid arithmetic
variant in that oracle is explicitly not an exact LISFLOOD-FP operator.

## Dependencies

NumPy, SciPy, Numba, Warp, optional Rasterio and Matplotlib are installed as
separate distributions. Their licences and notices remain in those installed
distributions; their source trees and binaries are not vendored here.

## Leaflet and OpenStreetMap (development local interface)

Leaflet 1.9.4 is vendored in `src/floodwarp/ui_assets/leaflet.js` and
`leaflet.css`. Copyright (c) 2010–2023 Volodymyr Agafonkin and
Copyright (c) 2010–2011 CloudMade. BSD-2-Clause terms are retained verbatim in
`src/floodwarp/ui_assets/leaflet-LICENSE.txt`. Upstream:
https://github.com/Leaflet/Leaflet/tree/v1.9.4 .

The optional online basemap uses OpenStreetMap tiles. © OpenStreetMap
contributors; data are available under the Open Database License. Visible
attribution links to https://www.openstreetmap.org/copyright . Tile service
use follows https://operations.osmfoundation.org/policies/tiles/ . Basemap
images are display context; they do not supply hydraulic terrain or forcing.
The documented map screenshot retains visible OpenStreetMap attribution.

## Three.js (local Orton Bradley 3D viewer)

Three.js 0.187.0 and its OrbitControls are vendored unchanged under
`examples/orton_bradley/viewer/vendor/`. Copyright 2010–2026 Three.js Authors;
MIT terms are retained verbatim in `LICENSE.txt` beside the source. The original
npm archive URL and SHA256 values for the archive and retained files are in
that directory's `provenance.json`. The local UI includes the same distribution
under `src/floodwarp/ui_assets/viewer/vendor/` with its own provenance file,
which records the relative module import used by the local server.
These are browser rendering dependencies;
they introduce no hydraulic operators or solver dependency.

## Orton Bradley aerial colour layer

The local 3D viewer uses Canterbury 0.3m Rural Aerial Photos (2023), published
in LINZ's open NZ Imagery catalogue under CC BY 4.0. Credit Environment
Canterbury (licensor), Landpro (producer), and Toitū Te Whenua Land Information
New Zealand (host/processor). Source URLs, dates and checksums are recorded in
the generated `data/aerial.json`. The imagery is resampled for colour display
on the unchanged 5 m model terrain; it supplies no hydraulic elevations or
forcing. No Google imagery is bundled or requested.


## Experimental FV2

The MUSCL/SSP-RK2 Warp and NumPy implementations were written for FloodWarp.
The numerical report identifies the hydrostatic reconstruction, time integration
and analytical solution literature. The investigation reuses FloodWarp's
contact-HLL flux and existing verification inputs. The Orton Bradley elevation
outputs retain the attribution and data licence in
[the Orton Bradley data notice](examples/orton_bradley/DATA_LICENSE.md).


## Native transport and particle components

The native conservative transport, ordinary particles, random walks and
suspended-sediment implementation lives in `src/floodwarp/_transport_core/`.
It is adapted from the owner's universal transport development repository at
`f24af278a8cb1e77d95db9c2ccedc9e9a6564b65`; that repository is not a runtime or
build dependency. See the packaged `_transport_core/PROVENANCE.md` and
`_transport_core/licenses/` for retained authorship and component grants.

FloodWarp's existing source remains **AGPL-3.0-only**. Adapted Warp operator
components retain their FloodWarp AGPL-3.0-only provenance; adapted FGMRES
components retain their DarcyWarp AGPL-3.0-or-later grant. Their licence texts
are included in wheels and source distributions. Receipt recording uses the
native accepted FV1/FV2 source and face transfers without changing their
physical update. Native receipt compatibility follows API version 1, while
source revisions remain provenance metadata.

## Horizontal grid refinement

`refinement.py` adapts the rectilinear portions of `DARCY_WARP_PACKAGE/grid.py`
and `refinement.py` from [DarcyWarp](https://github.com/Lincoln-Environmental/DarcyWarp/tree/cbb51839089818b061eaab1fc8694ce0e4d60db3)
under AGPL-3.0-or-later. Changes include south-first solver adapters and removal
of groundwater package dependencies.

`local_refinement.py`, `_leaf_faces.py` and additional feature mapping in
`refinement.py` adapt `DARCY_WARP_PACKAGE/local_refinement.py`, `solvers/local_faces.py`,
`grid.py` and `refinement.py` from [DarcyWarp](https://github.com/Lincoln-Environmental/DarcyWarp/tree/adc58dd82b45fd17967123ced26b6735eeab6776)
under AGPL-3.0-or-later. The port retains the balanced leaf ordering and
DISV geometry and specialises the face reconstruction to fully active flat
layers. The diagonal conductivity reconstruction follows USGS MODFLOW 6
XT3D (Techniques and Methods 6-A56).
