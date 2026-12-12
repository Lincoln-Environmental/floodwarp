# Green–Ampt source derivatives

`floodwarp.green_ampt_adjoint.GreenAmptSourceLinearization` operates on **one
local-inertial source update** at a fixed duration. It accepts the coarse
FP64 local-inertial solver configured with `infiltration_method="green_ampt"`.
The full-SWE family has separate infiltration physics. This operator does
not differentiate local-inertial momentum, continuity, CFL selection,
subgrid storage or entire routed events. Unsupported solver configurations
and unknown field names raise `ValueError`.

Use a solver at entry to the source update. For updates after the outflow
limiter, pass both accepted arrays with `committed_qx=qx, committed_qy=qy`.
The two arrays are independent inputs at this interface. Omit both for a
source update before momentum.

```python
import numpy as np
from floodwarp.green_ampt_adjoint import GreenAmptSourceLinearization

op = GreenAmptSourceLinearization(solver, dt=0.7)
uptake = op.forward()["applied_infil"]
change = op.jvp({"green_ampt_ks": ks_direction})["applied_infil"]
gradient = op.vjp({"applied_infil": np.ones_like(uptake)})
```

The constructor snapshots inputs and runs the ordinary source kernel on
private state. All fields use solver array shapes. Products accept partial
dictionaries and use zeros for omitted directions or weights. Use
`device=True` on any result method to keep results as Warp arrays.
The adjoint above is for the sum of infiltration depths. Multiply the
weights by cell plan area to differentiate infiltrated volume.

|Role|Fields|
|---|---|
|State entering and leaving the source interval|`water_depth`, `cumulative_infiltration`, `infiltration_cap_remaining_m`|
|Applied depth during this interval|`applied_infil`|
|Cell rates|`rainfall_rate`, `other_source_rate`, `additional_source_rate`|
|Soil controls|`green_ampt_ks`, `green_ampt_psi`, `green_ampt_delta_theta`|
|Optional limited face flux per width|`committed_qx`, `committed_qy`|

For consecutive source intervals, propagate all three state directions.
In reverse, pass those three cotangents to the preceding interval and
sum gradients of shared controls. Recompute the local operator on replay
when using a checkpointed driver. Each operator stores a single interval.
The masks and cap-activation flag are fixed. The exclusion mask disables
uptake and preserves the budget. Inactive cells pass state through unchanged.

## Derivative

For suction times deficit \(a\), cumulative uptake \(b\) at ponding,
ponded duration \(t\), and saturated conductivity \(K_s\), the finite
ponded increment \(x\) solves

\[
x-a\log\left(1+\frac{x}{b+a}\right)=K_s t.
\]

Differentiate the converged root using its derivative
\((b+x)/(b+a+x)\). The kernel uses a cancellation-resistant series for
\((1+r)\log(1+r)-r\) at small \(r=x/(b+a)\). If ponding begins partway
through a dry interval with total supply rate \(R>K_s\), the threshold
\(b=K_s a/(R-K_s)\) satisfies \(R b/(b+a)=K_s\). Consequently the two
terms multiplying the derivative of the transition time cancel. The
supply derivative of total uptake on this branch is the pre-ponding
duration times \(1+\partial x/\partial b\).

When the unit wet fraction leaves capacity below water availability,
the accepted sink gives the root directly. At the water limit the product
uses the production capacity functions to resolve the active branch.
It differentiates rain-first supply, committed outflow, finite soil
storage and the cumulative update. Scalar partials are local to each
Warp thread. No Jacobian or Newton iteration history is stored.

At transitions use perturbations on both sides. Branch derivatives include
a fixed zero-flux convention at a face, the nonnegative side at zero raw
rate, the active storage limit at equality and the executed dry or ponded
law. They need not predict a perturbation that changes the branch. No
forward physics is smoothed.

## CPU verification

Run `python -m pytest -q tests/test_green_ampt_adjoint.py` and
`python benchmarks/green_ampt_adjoint.py`. Warp 1.17 on CPU passed four
tests. CUDA was unavailable. The public fixed-step case uses 21 isolated
active cells to suppress lateral flow. It checks all four outputs across
seven regimes including dry-to-ponded transition, depletion, exclusions
and storage limits. Relative errors in applied depth were 4.73e-8, 3.57e-9
and 3.53e-8 at perturbations 1e-3, 1e-4 and 1e-5. A second test chains
different intervals. The committed-flux test independently perturbs the
actual after-limiter source kernel.

Warm CPU measurements below cover a single 0.7 s source update with
heterogeneous controls and initially wet and dry cells. Times include
returning host arrays. Peak RSS is process-wide through the products,
including Warp. The finite-difference reference uses the production
source kernel separately. These timings exclude hydraulic routing.

|Cells|Model setup s|Source s|JVP s|VJP s|Source, linearisation and VJP s|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|---:|
|9,216|.0150|.00331|.00268|.00287|.00652|196.1|
|147,456|.2812|.04692|.05120|.04147|.09100|290.3|

At perturbation 1e-4 the large case gave 4.28e-5 relative error. At cell
(339, 72), one perturbation left 3.48e-10 m surface water and the other
left zero. Reducing the perturbation to 3e-5 resolved the active-set
change and gave 1.15e-7 relative error. At 1e-5 the error was 3.56e-7.
The benchmark reports the worst cell and both perturbed depths for each
step size.
