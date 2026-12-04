# Optional surface evaporation qualification

Authoritative dev baseline: `cd0ace3c33fed6624013a89daeedd65c29f7d959`.
Implementation base: graph-reuse commit `db5c1e0`, branch
`feature/fv1-surface-evaporation`. Defaults and frozen references are unchanged.

Full FV1 optionally owns a separate nonnegative evaporation demand and accepted
loss ledger. Supply-limited removal retains horizontal velocity by removing
proportional momentum. The ledger participates in host/disk checkpoints,
configuration identity, exact replay and independent water accounting. A
failed source CFL guard causes no evaporation. The enabled source is qualified
for default contact HLL and velocity-extrapolated stage boundaries only;
alternative source-sensitive boundary/CFL closures are explicitly excluded.
See `docs/SURFACE_EVAPORATION.md` for ordering and numerical limitations.

## Independent analytical and regression checks

Tests cover exact closed-reservoir decline and exhaustion; separate rainfall,
infiltration and evaporation receipts; the exact vector-momentum withdrawal;
inactive cells and CFL rejection; dense/sparse CPU/CUDA replay; identical
zero-demand/default physical trajectories; disk restart; negative demand/loss
rejection; and incompatible checkpoint/closure rejection.

The final complete suite passed **1787 tests**, skipped **26** and retained
**one baseline failure** (117.88 s), including all 26 new analytical, source,
checkpoint and closure-scope checks. Full output is `regressions.log`.
The sole known baseline failure
is `test_enhanced_dispatch_preserves_full_positional_production_constructor`,
the unrelated enhanced local-inertial positional API mismatch reproduced in
`../fv1_replay_review/baseline_failure.log`. It is not hidden by changing that
test or an unrelated solver.

## Complete-solver cost and memory

Three fresh-process repetitions per configuration, RTX 4070 Ti SUPER, Warp
1.17.0, pinned FloodWarp Python 3.14. Each evolves a sealed flat 128x128 domain
with 10 m cells, initial depth .02 m, 10 s duration and .1 s maximum timestep.
Both active source and zero-source variants use the full original FV1 step,
including CFL, fluxes, hydraulics, momentum, sparse execution and CUDA graph.
Timing includes setup/graph capture in the end-to-end column; no kernel-only
speedup is claimed. Source hashes and exact repository revisions are saved
in each `repetition_*/case_*.json` receipt.

| Configuration | Median solve s | Median setup + solve s | Actual CUDA allocator peak bytes | Maximum analytical depth error m | Independent volume defect m3 |
|---|---:|---:|---:|---:|---:|
| Default disabled | .0922620 | .340317 | 4279968 | 0 | 0 |
| Enabled, zero demand | .0926773 | .348378 | 4542112 | 0 | 0 |
| Enabled, .0001 m/s | .0919243 | .339803 | 4542112 | 3.82e-17 | -6.71e-11 |

The active source's exact cumulative loss is 1638.4 m3. Two persistent FP64
cell arrays add exactly 262144 allocator bytes here. These small timing
differences are noise-level capability costs, not evidence of a speedup.
Allocator peaks exclude CUDA context/driver memory. This qualifies the source
and ownership contract; seasonal crop and coupled wet/dry accuracy are separate
SHANZ qualifications. No default promotion is made.
