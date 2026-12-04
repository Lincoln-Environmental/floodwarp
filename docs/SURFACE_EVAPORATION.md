# Optional FV1 surface evaporation

The seasonal SHANZ programme needs FloodWarp to own and account for accepted
surface-water evaporation separately from soil infiltration. Existing FV1
rain/infiltration fields cannot distinguish these losses without mislabelling
the soil ledger. This is the precise gap; Richards retains soil withdrawals.

The opt-in design adds a nonnegative evaporation-demand field and a distinct
accepted-loss ledger to full FV1. Default construction retains its field set,
configuration identity, source kernels and numerical behavior. Opted-in
checkpoints include evaporation demand/loss and a versioned source-order
identity. Evaporation is availability limited and removes proportional
horizontal momentum. There is no atmospheric energy-balance model here.

Source order is explicit: existing rain/infiltration, then surface evaporation,
then conservative hydraulics. Infiltration therefore has priority when both
demands compete for insufficient water within a source step. SHANZ must use
the accepted surface evaporation to partition the remaining atmospheric
evaporation demand to Richards, and must test temporal refinement of this
first-order source composition. No rainfall, groundwater return or soil loss
is counted twice. Surface evaporation changes neither rainfall nor infiltration
ledgers, and combined water accounting includes the separate actual loss.

Dense and sparse FV1 use the same additional source kernel. The CFL forecast
retains the pre-withdrawal depth and therefore remains conservative for this
proportional-momentum removal. Sparse activity may retain harmless extra tiles
after evaporation dries them; it must never miss newly wet cells. Existing
forward CUDA graphs and compatible replay remain supported.

The initial opt-in scope is `contact_hll` with `velocity_extrapolation`, the
authoritative default FV1 combination. Alternative star/characteristic source
forecasts do not yet include evaporation; their coupling with altered boundary
states is unqualified and construction rejects the new option with those
closures. This restriction does not alter any disabled-source configuration.

Initial qualification requires exact constant-demand reservoir decline,
dry-limit accounting, rain/infiltration competition, momentum removal,
dense/sparse and CPU/CUDA agreement, unchanged disabled behavior, and complete
checkpoint replay. Seasonal coupled tests belong to SHANZ, not this solver.
This is independently written bookkeeping/source integration and incorporates
no external solver code. Existing FloodWarp copyright and AGPL notices remain.
