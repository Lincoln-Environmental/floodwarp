"""Full public local-inertial steps with hydraulically isolated active cells."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.config import PRECISION_MODE
from floodwarp.green_ampt_adjoint import GreenAmptSourceLinearization
from floodwarp.local_inertial_solver import LocalInertialSolver

pytestmark = pytest.mark.skipif(PRECISION_MODE != "fp64", reason="FP64 Green-Ampt source interface")
SHAPE = (5, 13)


def build(delta=0.0, *, all_wet=False, device="cpu", method="green_ampt"):
    rng = np.random.default_rng(1221)
    mask = np.zeros(SHAPE, dtype=np.int32)
    mask[::2, ::2] = 1
    entries = dict(
        water_depth=np.full(SHAPE, 0.02),
        cumulative_infiltration=np.full(SHAPE, 0.01),
        infiltration_cap_remaining_m=np.full(SHAPE, 0.05),
        rainfall_rate=np.full(SHAPE, 2.0e-6),
        other_source_rate=np.full(SHAPE, 1.0e-6),
        additional_source_rate=np.full(SHAPE, 1.0e-6),
        green_ampt_ks=np.full(SHAPE, 1.0e-5),
        green_ampt_psi=np.full(SHAPE, 0.1),
        green_ampt_delta_theta=np.full(SHAPE, 0.3),
    )
    if not all_wet:
        # Ponded, supply-limited, newly ponded, water-limited, capped,
        # excluded, and initially dry with prior uptake above ponding.
        entries["water_depth"][:, [2, 4, 12]] = 0.0
        entries["water_depth"][:, 6] = 0.00004
        entries["cumulative_infiltration"][:, 2] = 0.0
        entries["cumulative_infiltration"][:, 4] = 0.0001
        entries["cumulative_infiltration"][:, 6] = 0.005
        entries["infiltration_cap_remaining_m"][:, 8] = 0.00001
        entries["rainfall_rate"][:, [4, 12]] = 0.001
    entries["water_depth"] *= mask
    direction = {k: field * rng.normal(size=SHAPE) * 0.3 * mask for k, field in entries.items()}
    v = {k: field + delta * direction[k] for k, field in entries.items()}
    solver = LocalInertialSolver(
        *SHAPE,
        3.0,
        4.0,
        np.zeros(SHAPE),
        np.full(SHAPE, 0.03),
        mask,
        infiltration_method=method,
        infiltration_ks_m_per_s=v["green_ampt_ks"],
        infiltration_psi_f_m=v["green_ampt_psi"],
        infiltration_delta_theta=v["green_ampt_delta_theta"],
        device=device,
    )
    solver.set_water_depth(v["water_depth"])
    solver.set_source_rates(rain=v["rainfall_rate"], other=v["other_source_rate"])
    solver.set_additional_source_rate(v["additional_source_rate"])
    solver.set_infiltration_storage_limit_m(v["infiltration_cap_remaining_m"])
    solver.cumulative_infiltration.assign(v["cumulative_infiltration"])
    exclude = np.zeros(SHAPE)
    exclude[:, 10] = 1.0
    solver.set_infiltration_exclusion_mask(exclude)
    return solver, direction


def dot(left, right):
    return sum(np.sum(value * right[key]) for key, value in left.items())


def test_persistent_history_and_cap():
    solver, d = build(all_wet=True)
    first = GreenAmptSourceLinearization(solver, 0.45)
    solver.step(fixed_dt=0.45)
    second = GreenAmptSourceLinearization(solver, 0.75)
    fields = ("water_depth", "cumulative_infiltration", "infiltration_cap_remaining_m")
    mid = first.jvp(d, device=True)
    propagated = dict(d)
    for key in fields:
        propagated[key] = mid[key]
    tangent = second.jvp(propagated)["applied_infil"]
    g2 = second.vjp({"applied_infil": np.ones(SHAPE)})
    g1 = first.vjp({key: g2[key] for key in fields})
    for key in set(d) - set(fields):
        g1[key] += g2[key]
    np.testing.assert_allclose(tangent.sum(), dot(d, g1), rtol=1.0e-12)
    eps = 1.0e-4
    values = []
    for delta in (-eps, eps):
        solver, _ = build(delta, all_wet=True)
        solver.step(fixed_dt=0.45)
        solver.step(fixed_dt=0.75)
        values.append(solver.applied_infil.numpy().copy())
    np.testing.assert_allclose(tangent, (values[1] - values[0]) / (2 * eps), rtol=1.0e-6, atol=2.0e-12)
