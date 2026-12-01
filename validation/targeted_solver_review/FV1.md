# Limited bed reconstruction for FV1

On the archived 7.329% Manning plane, the 30 mm uniform depth is smaller
than the bed drop across neighbouring cell centres at each grid spacing.
Historical FV1 cuts the downstream Riemann state to the higher bed.
It therefore solves a succession of wet/dry Riemann problems even in
the fully wetted interior. This changes both HLL transport and the
pressure contribution to momentum. At a FREE face, a constant
transmissive ghost uses the terminal cell's reduced momentum. The extra
outlet deficit on the coarse grids is a separate consequence of the
change in the face stencil there.
[Hydrostatic reconstruction limitation](https://archive.numdam.org/articles/10.1016/j.crma.2012.08.004/) ·
[Archived buffered and FREE controls](../../research/floodwarp_methods_paper/fidelity/outlet_results/README.md)

The limited-linear FV1 option estimates directional increments of bed and
water surface from differences between wet neighbours. A FREE face uses the
available wet interior difference. Each trace uses centre velocity, and
both traces revert to cell-centre values if the depth excursion would
reach the dry threshold. Terrain differences are evaluated in FP64 before
adding cell-local increments. At a lake at rest the surface increment
vanishes, the hydrostatically cut face depths agree where water is
connected, and flux and pressure balance. A cell momentum source
`-g h Δ(η) / Δx` accounts for the reconstructed within-cell surface slope.
The shared HLL mass flux, donor limiter and water ledger preserve the
existing conservative treatment.

With constant depth on an affine bed, the reconstructed bed heights agree
at each interior face and the two flux states have the same depth and
velocity. The identical fluxes cancel in the cell divergence, leaving bed
acceleration `a = g S`. For a velocity directed down the slope and drag
coefficient `k = g n² / h^(4/3)`, historical sequential acceleration and
drag gives `u_new = (u + a Δt) / (1 + k Δt (u + a Δt))`. Its fixed
point satisfies `k u (u + a Δt) = a`, so even a corrected spatial operator
with that update would retain a finite-step low bias. The implicit
Manning update in the corrected operator satisfies
`u_new + k Δt u_new² = u + a Δt`. Its fixed point is the exact normal
speed `sqrt(a / k)` for every accepted timestep. The same quadratic is
solved for the vector momentum magnitude in two dimensions.

## Analytical result

Reference discharge is `20 h^(5/3) sqrt(S) / n = 0.448077431346 m³/s`,
with `n = 0.035`. Averaged accepted discharge is measured between 30 and
60 s, 400 m from the closed upstream boundary and beyond its domain of
dependence. A second layout places the FREE face another 400 m downstream.
All rows below use the 0.1 s cap. No roughness or dry-depth setting changed.

| Grid | Historical FREE bias | Historical buffered bias | Corrected FREE and buffered discharge |
|---:|---:|---:|---:|
| 1 m | −36.82% | −36.82% | 0.448077431346 m³/s |
| 5 m | −54.60% | −44.89% | 0.448077431346 m³/s |
| 10 m | −72.50% | −46.84% | 0.448077431346 m³/s |

At the 1,000,000 m datum with the 0.05 s cap, sparse westward flow on
10 m cells agreed within 2.0 × 10⁻⁹ percentage points at both sections.
The additional tests cover southward flow, an irregular masked lake with a
dry shoreline, positivity, conservation, and dense-to-sparse restart.
[Analytical measurements](fv1_sheet.json) ·
[Regression tests](../../tests/test_fv1_linear_bed.py)

New factory FV1 models on `dev` select the correction when using an endpoint
HLL flux. `bed_reconstruction="constant"` replays the historical operator.
The correction is recorded in checkpoint identity, and the existing CFL
coefficient accounts for the largest positive trace depth through the wave
speed bound. The uniform plane isolates the bed-step defect. Additional
checks measure how much unsteady diffusion remains. [Diffusion controls](DIFFUSION.md)
