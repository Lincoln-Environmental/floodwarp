# Changelog

- Keep live native transport fields resident in Warp: accepted water receipts,
  tensor ADE assembly, ordinary/random-walk particles, sediment exchange,
  coupled-domain CSR assembly and reusable rollback/preparation buffers.
  Preserve an explicit host reference mode; verify parity and transfer guards
  on Warp CPU, including terrain, wet/dry events and deterministic replay.

## 0.2.0.dev0 — development only

- Integrate conservative transient solute, ordinary particles, mass-carrying
  random walks and finite-bed suspended sediment as native FloodWarp APIs.
  FV1 dense/sparse and FV2 accepted source/face receipts preserve native flow
  updates and support joint rollback with shorter trials for opposing FV2
  stage fluxes. Shared exchange packets use explicit versioned data so native
  packages can couple without a common external solver dependency.
  Add analytical, dry/rewet, random-replay and installed-wheel gates; see
  [native transport](docs/NATIVE_TRANSPORT.md).

- New Python and UI full-SWE models use adaptive MUSCL–Hancock, FP64 and contact-HLL. CUDA graphs activate on supported devices. Select `solver_method="fv1"` for first-order hydraulics and culverts. Historical saved UI requests, the matched Orton preset and explicit FV1/FV2 checkpoints retain their solver identity. See the [development qualification and migration notes](validation/hancock_default_review/REPORT.md).

- Clarify LISFLOOD-FP's scientific influence, independent implementation and
  external validation role; cite the foundational ACC and FV1 papers.
  Update the enhanced-solver positional API test for the deliberate removal
  of reference-only arithmetic mode.
- Isolate LISFLOOD-FP 8.3 GPLv3 FREE-boundary numerical behaviour in a
  validation-only NumPy oracle, with explicit float32/FP64 tests.
  Remove production arithmetic compatibility overrides and API modes while
  preserving native FREE hydraulic operators and ACC validation profiles.


- Extend the local FV1 UI with spatial roughness, constant/exponential soil maps,
  explicit face/constant-stage boundary CSVs, the checksum-verified complete
  Orton Bradley setup, independent checkpoint cadence and OpenStreetMap overlays.
- Expose native FV1 finite-support rainfall continuation explicitly; retain the
  ordinary coverage guard and bind the non-default convention to restart identity.
  No hydraulic kernels, numerical defaults or v0.1.2 artifacts change.

- Carry the v0.1.2 ordinary FV1 defaults, local rainfall UI, exact sampling and
  packaging/documentation fixes forward while retaining this development version.

- The full-event-verified modified sparse FV1 default is now promoted on both
  main and dev. Static AMR remains separate on dev; release tags are unchanged.
- Complete matched 72-hour verification of the modified sparse path: 1512.372 s
  hydraulic time versus 1641.957 s released sparse and 1906.106 s dense;
  all hourly fields, accepted steps and final released-sparse checkpoint arrays agree.
  Timing is one new event against retained controls, not interleaved repetitions.
- Larger static controls and curved-terrain reconstruction diagnostics retain
  the original failed small-case evidence. Broad 512×512 controls improve
  accuracy/runtime cost; the protected channel and real-terrain representation
  remain limitations. Affine free-surface screening is diagnostic only.
  Static methods remain experimental and dynamic AMR is not enabled.
- Retain independently measured released-tile scratch clearing and fused
  source/activity detection. Six interleaved saved-state phases preserve all
  fields and accepted steps; wet-phase hydraulic time falls about 7–8% versus
  v0.1.1 sparse execution. Short dry replay is slightly slower. No new full-event
  speedup was claimed at that stage; subsequent full-event verification is recorded above.
  Forced early dense indexing remains rejected.
- Merge v0.1.1 release fixes and formulation-interpretation guidance forward,
  preserving experimental static-mesh evidence and the production sparse FV1
  default. New performance and adaptive-resolution research remains on dev.
- Agent instruction files remain ignored and local; production release tags
  and immutable benchmark datasets are preserved.

## v0.1.3 — local rainfall UI and spatial inputs

Released 2 November 2026 as Latest within the private repository, at `6a67851`.
[Release notes](docs/RELEASE_NOTES_v0.1.3.md) and [assets](https://github.com/Lincoln-Environmental/floodwarp/releases/tag/v0.1.3).
Publication uses the existing prepared artifacts; no new models, tests or builds were run.

- Display and save actual accepted steps, timestep min/mean/max/RMS and separately
  scoped native hydraulic, advance/setup, checkpoint/output and worker wall times.
  Keep historical dense/sparse event measurements labelled by implementation.
- Correct current attribution to copyright Lincoln Agritech Ltd; developed by
  Patrick Durney. Historical datasets/source identities remain unchanged.

- Add aligned spatial Manning roughness, constant-capacity and exponential
  infiltration maps using existing FV1 fields and setters.
- Add explicit Closed/FREE/constant-stage face CSVs with absolute datum checks,
  templates and visible coastal contacts. Reject ambiguous surplus CSV values.
- Load and preview the complete original Orton Bradley setup when available;
  preserve exact FP64 inputs, all 212 coastal contacts and explicit matched
  numerical settings. Never launch its 72-hour simulation automatically.
- Add bundled Leaflet and streamed OpenStreetMap with local terrain, maximum
  and final-depth overlays. Map reprojection is display-only.
- Expose native finite-support rainfall continuation explicitly while preserving
  the default coverage guard, restart identity and all hydraulic operators.
- Separate checkpoint cadence from diagnostics for practical full-domain IO.
  Keep original v0.1.2 artifacts and all historical evidence unchanged.

## v0.1.2 — local publication candidate

- Add an optional localhost rainfall UI (`python -m floodwarp.ui`) with real
  worker-process FV1 execution, domain/rainfall previews, exact final sampling,
  atomic checkpoints, georeferenced outputs and checksummed run provenance.
- Default high-level factories to FV1 deliberately; retain explicit LI/native
  construction, sparse FV1 default and explicit dense execution. SGS selects LI.
- Share exact-final-time sampling in small public examples and the UI runner;
  the downloadable full-domain replay keeps its standalone equivalent.
- Intersect binary domains with valid DEM cells. Add installed synthetic UI
  inputs, optional geospatial dependencies and built-wheel installation CI.
- Transfer historical sparse-performance drivers, snapshots, profiles, memory
  records and publication verification from dev without static-mesh research.
- Promote the full-event-verified modified sparse FV1 default: released-tile
  scratch clearing and fused post-source activity detection. All recorded
  hydraulic fields and accepted steps match dense and prior sparse execution.
  Hydraulic runtime is 1512.372 s, 7.89% below prior sparse and 20.66% below dense.
  Dense override remains available. Existing release tags/assets are unchanged.

## v0.1.1

- Exact-zero 8×8 sparse execution is now the FV1 default, with dense FP64
  storage, the existing uniform-grid numerical formulation and explicit
  `execution_mode='dense'` reference/fallback. Full-domain sources and CFL,
  conservative transport, maxima and restart identity are preserved.
- The complete matched 72-hour event retained 1,570,053 steps and all recorded
  hourly fields. Hydraulic time was 1641.957 s versus 1906.106 s dense on the
  same RTX 4070 Ti SUPER, a 13.9% reduction. This is one candidate event against
  a retained dense run; high-occupancy windows can be slower.
- Research-software disclaimer and responsible-use guidance, accompanying
  geospatial/figure notice and inclusion in built distributions. AGPL-3.0-only
  and separate elevation-data terms are unchanged.
- Standalone replay includes the exact final time for short and non-divisible
  durations, saves the final checkpoint and refuses to overwrite a prior run.
  Checkpoint restoration remains explicit; no automatic-resume claim is made.
- Original v0.1.0 tag, data assets, numerical arrays and source snapshots are
  preserved. Static/dynamic AMR, wavelets and mixed-precision FV1 are excluded.
- Agent instruction files remain local and are excluded from tracked release
  contents and distributions.

## v0.1.0

Research-grade standalone CPU/CUDA LI and FP64 full shallow-water FV1, copyright
Patrick Durney and Lincoln Agritech Ltd, authorised under AGPL-3.0-only.
Traditional and enhanced SGS remain experimental.

- Complete 5 m Orton Bradley Park conditioned DEM, EPSG:2193 / NZVD2016,
  separate from the 200 m installation crop.
- Verified existing 72-hour results; FP64 maximum-depth/difference GeoTIFFs,
  maximum-event extents, boundaries, minute hydrographs and reproduction archive.
- Licence/authorship metadata, CC BY 4.0 credits, CPU CI and clean release tests.
- Numerical operators and frozen references unchanged. Sparse FV1, AMR and
  further optimisation deferred to research.

The owner controls the separate change of repository visibility to public.
