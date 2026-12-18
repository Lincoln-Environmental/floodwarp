# Pump stations

FV1 and MUSCL–Hancock can lift water between cells or pump it out of the
model. Supply station records in `structures` to `create_model` or
`create_overland_solver`. The local rainfall UI accepts the same records
under **Model settings → Pump stations**.

## Input

This example has a 250 L/s fixed pump, a pump with a rated head–flow
curve and an Archimedes screw. The heights, displacements and capacities
are illustrative. Replace them with surveyed levels, manufacturer curves
and measured intake performance.

```json
{
  "vertical_datum": "local",
  "row_order": "south_to_north",
  "structures": [
    {
      "id": "drain", "type": "pump",
      "inlet_row": 0, "inlet_col": 0, "outlet_stage_m": 3.0,
      "on_depth_m": 0.8, "off_depth_m": 0.3,
      "capacity_m3_s": 0.25, "max_head_m": 4.0
    },
    {
      "id": "lift", "type": "pump",
      "inlet_row": 1, "inlet_col": 0, "outlet_row": 1, "outlet_col": 2,
      "on_depth_m": 0.5, "off_depth_m": 0.2,
      "head_flow_curve": [[0.0, 0.375], [3.0, 0.0]]
    },
    {
      "id": "screw", "type": "screw_pump",
      "inlet_row": 2, "inlet_col": 0, "outlet_row": 2, "outlet_col": 2,
      "on_depth_m": 0.5, "off_depth_m": 0.2, "max_head_m": 4.0,
      "displacement_m3_rev": 0.8, "speed_rpm": 30.0,
      "volumetric_efficiency": 0.8, "full_depth_m": 1.0
    }
  ]
}
```

Use zero-based cells from the southwest. Each pump endpoint must be active
and distinct from all pump endpoints, passive link endpoints and withdrawal
cells. IDs must be unique across structures. A station represents the
combined rating of units using those cells. Aggregate units with identical
controls by summing their flows at each head.

* Use `outlet_row` and `outlet_col` for a receiving cell. Alternatively,
  supply `outlet_stage_m` for an external discharge at a fixed absolute
  elevation in the terrain datum. The external stage assumes a receiving
  water body large enough to hold that elevation.
* `on_depth_m` and `off_depth_m` are depths above the inlet bed. A stopped
  pump starts at or above the on level if it can draw water. A running
  pump stops at the off level or at shutoff lift. Require
  `0 ≤ off_depth_m ≤ on_depth_m`. All stations start enabled.
  Use `solver.set_pump_enabled(enabled={"drain": False})` between advances
  to disable one, or pass `True` to enable it. The next accepted step
  evaluates the command and levels.
* Lift is the downstream water elevation minus the upstream water
  elevation. Favourable head uses the zero-lift flow. The pump never
  reverses or provides gravity flow when off.

## Discharge laws

1. **Fixed pump**. Supply a positive `capacity_m3_s` and `max_head_m`.
   The pump holds its rating until either the reserve or lift limit is reached.
2. **Head–flow pump**. Use `head_flow_curve` alone for the rating. Each pair
   is `[head in m, flow in m³/s]`. Start at zero head, increase head strictly
   and keep flow positive and nonincreasing until the final zero-flow point.
   The final head is the shutoff lift. Account for pipe losses in the supplied
   effective station curve.
3. **Screw pump**. Full flow in m³/s equals
   `displacement_m3_rev × speed_rpm × volumetric_efficiency / 60`.
   Use a volumetric efficiency in (0, 1]. Between the off depth and
   `full_depth_m` the filled fraction increases linearly from zero to one.
   Use `max_head_m` for the lift limit. At partial filling the depth approaches
   cutoff exponentially. This simplified law needs site calibration. It
   omits power consumption, screw geometry, variable speed and leakage
   beyond the supplied efficiency.

## Timing and accounting

The kernel runs once per accepted hydraulic step after the surface update.
While transferring volume `V` between cells of area `A` and `B`, lift
increases by `V × (1/A + 1/B)`. For an external outlet the increment is `V/A`.
The kernel integrates each linear rating segment along that path, including
crossings of curve knots. It also integrates full and partial screw filling.
The actual transfer is capped by available storage and lift. Withdrawal
preserves the donor velocity down to the dry threshold. The receiver gains
volume with zero added horizontal momentum. No inlet jet or pipe travel time
is resolved. The next surface step routes the delivered water. Refine the
hydraulic time step around rapid level changes or frequent starts.

`solver.get_structure_diagnostics()` gives per-station records. Inspect
`starts`, `enabled`, `running`, `last_lift_m` before transfer,
`discharge_m3_s` averaged over the last step, `maximum_abs_discharge_m3_s`,
`limited_steps` and cumulative `net_volume_m3`. Internal transfers conserve
domain water. Only external exports appear in `pump_outflow` in m³,
separate from `boundary_outflow`. The local UI writes `pump_diagnostics.json`,
`diagnostics.json` and `water_balance.csv`. Checkpoints bind station definitions,
switches and volume records. Rejected Hancock trials leave those records unchanged.

Use FP64 water-only simulations. Transport receipts and hydraulic derivatives
do not support pump links. For irrigation with source priority, field shares
or application losses, use the [FV1 intake meter](../README.md#fv1-surface-water-intakes).

## Analytical check

Run `python -m examples.pump_stations --method fv1_hancock` or use `--method fv1`.
The [example](../examples/pump_stations.py) runs two pairs of isolated
40 m × 40 m basins for one hour. Each inlet starts at 1 m depth. Each
dry receiving bed starts 1 m above the inlet water level. Initial rates
are 250 L/s for the curve and 320 L/s for the screw.

| Pump | Analytical transfer after 3,600 s | Warp CPU result |
| --- | --- | ---: |
| Head–flow curve | 1,600 × (1 − exp(−3,600 / 6,400)) m³ | 688.347480 m³ |
| Screw | 1,280 × (1 − exp(−3,600 / 4,000)) m³ | 759.590836 m³ |

Both methods agreed with these analytical volumes within 0.001 L for
maximum steps of 5, 1 and 0.5 s. Tests also cover unequal areas, lift
shutoff, reserve levels, restart, external discharge, power switching and
rejected trials. These checks validate the numerical laws in isolated
pools. Assess real stations against measured flows and levels.
