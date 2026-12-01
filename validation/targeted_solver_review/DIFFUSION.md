# FV1 analytical diffusion checks

Four existing analytical cases were replayed on 5 m cells with their
original initial fields, physical coefficients, 12 output intervals and
0.15625 s common timestep cap. Each case uses the same accepted step
count across the three methods. The Hancock comparison uses adaptive
limiting and FP64 Manning. The error support excludes the boundary
signal cone.
[Original exact solutions and definitions](../fv1_diffusion_review/FORMULATION.md)

## Pulse attenuation and spreading

Peak retention compares terminal pulse height with the exact
cell-average peak. Width is measured at half the model or reference
peak after subtracting the background. The width and peak together
measure how the pulse spreads and attenuates.

| Analytical pulse | Exact width | Historical FV1 peak and width | Corrected FV1 peak and width | Adaptive Hancock peak and width |
|---|---:|---:|---:|---:|
| Gravity depth pulse | 28.4 m | 57% · 50.2 m | 66% · 43.0 m | 87% · 33.9 m |
| Transverse shear pulse | 18.0 m | 42% · 43.0 m | 42% · 43.0 m | 73% · 25.7 m |

The corrected gravity depth pulse retains about nine extra percentage
points of peak and narrows by 7.2 m. Its interior depth RMSE falls from
0.945 to 0.708 mm. The exact width remains 14.6 m narrower than the
corrected FV1 pulse. Both FV1 modes spread the shear pulse to about
2.4 times the analytical width. Reconstructing surface and bed changes
depth traces, while the slope of transverse velocity is still zero
inside each FV1 cell.

## Travelling wetting fronts

| Case | Observable | Historical FV1 | Corrected FV1 | Adaptive Hancock |
|---|---|---:|---:|---:|
| 0.1% grade | Interior depth RMSE | 22.20 mm | 7.59 mm | 4.60 mm |
| 0.1% grade | Shoreline RMSE at 1 mm depth | 14.14 m | 7.21 m | 6.35 m |
| 10% grade | Interior depth RMSE | 31.05 mm | 2.82 mm | 2.92 mm |
| 10% grade | Shoreline RMSE at 1 mm depth | 23.53 m | 4.80 m | 4.80 m |

These errors combine spreading, phase, and the balance between bed
acceleration and Manning drag. At 10%, corrected FV1 has a similar
shoreline error to Hancock and a slightly smaller depth error in this
specific control. The correction helps smooth gravity waves and
travelling wetting fronts, while fast or sharply varying velocity
transport still favours Hancock on the tested grid. [Measured fields
and hydrograph errors](fv1_diffusion.json)
