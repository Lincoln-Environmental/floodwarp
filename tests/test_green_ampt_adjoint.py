"""Full public local-inertial steps with hydraulically isolated active cells."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.config import PRECISION_MODE
from floodwarp.green_ampt_adjoint import GreenAmptSourceLinearization
from floodwarp.local_inertial_solver import LocalInertialSolver

pytestmark = pytest.mark.skipif(PRECISION_MODE != "fp64", reason="FP64 Green-Ampt source interface")
SHAPE = (5, 13)


def build(delta=0., *, all_wet=False, device="cpu", method="green_ampt"):
    rng = np.random.default_rng(1221)
    mask = np.zeros(SHAPE, dtype=np.int32)
    mask[::2, ::2] = 1
    entries = dict(water_depth=np.full(SHAPE, .02), cumulative_infiltration=np.full(SHAPE, .01),
                   infiltration_cap_remaining_m=np.full(SHAPE, .05),
                   rainfall_rate=np.full(SHAPE, 2.e-6), other_source_rate=np.full(SHAPE, 1.e-6),
                   additional_source_rate=np.full(SHAPE, 1.e-6),
                   green_ampt_ks=np.full(SHAPE, 1.e-5), green_ampt_psi=np.full(SHAPE, .1),
                   green_ampt_delta_theta=np.full(SHAPE, .3))
    if not all_wet:
        # Ponded, supply-limited, newly ponded, water-limited, capped,
        # excluded, and initially dry with prior uptake above ponding.
        entries["water_depth"][:, [2, 4, 12]] = 0.
        entries["water_depth"][:, 6] = .00004
        entries["cumulative_infiltration"][:, 2] = 0.
        entries["cumulative_infiltration"][:, 4] = .0001
        entries["cumulative_infiltration"][:, 6] = .005
        entries["infiltration_cap_remaining_m"][:, 8] = .00001
        entries["rainfall_rate"][:, [4, 12]] = .001
    entries["water_depth"] *= mask
    direction = {k: field * rng.normal(size=SHAPE) * .3 * mask for k, field in entries.items()}
    v = {k: field + delta * direction[k] for k, field in entries.items()}
    solver = LocalInertialSolver(
        *SHAPE, 3., 4., np.zeros(SHAPE), np.full(SHAPE, .03), mask,
        infiltration_method=method, infiltration_ks_m_per_s=v["green_ampt_ks"],
        infiltration_psi_f_m=v["green_ampt_psi"], infiltration_delta_theta=v["green_ampt_delta_theta"],
        device=device,
    )
    solver.set_water_depth(v["water_depth"])
    solver.set_source_rates(rain=v["rainfall_rate"], other=v["other_source_rate"])
    solver.set_additional_source_rate(v["additional_source_rate"])
    solver.set_infiltration_storage_limit_m(v["infiltration_cap_remaining_m"])
    solver.cumulative_infiltration.assign(v["cumulative_infiltration"])
    exclude = np.zeros(SHAPE)
    exclude[:, 10] = 1.
    solver.set_infiltration_exclusion_mask(exclude)
    return solver, direction


def dot(left, right):
    return sum(np.sum(value * right[key]) for key, value in left.items())


def test_independent_green_ampt_steps():
    solver, d = build()
    m = GreenAmptSourceLinearization(solver, 1.)
    t = m.jvp(d)
    primal = m.forward()
    solver.step(fixed_dt=1.)
    for key, value in primal.items():
        np.testing.assert_array_equal(value, getattr(solver, key).numpy())
    rng = np.random.default_rng(2)
    weights = {key: rng.normal(size=SHAPE) for key in t}
    grad = m.vjp(weights)
    np.testing.assert_allclose(dot(t, weights), dot(d, grad), rtol=1.e-13)
    for eps in (1.e-3, 1.e-4, 1.e-5):
        values = []
        for delta in (-eps, eps):
            solver, _ = build(delta)
            solver.step(fixed_dt=1.)
            values.append({key: getattr(solver, key).numpy().copy() for key in t})
        for key in t:
            fd = (values[1][key] - values[0][key]) / (2 * eps)
            assert np.linalg.norm(fd - t[key]) < 1.e-7 * np.linalg.norm(t[key])


def test_persistent_history_and_cap():
    solver, d = build(all_wet=True)
    first = GreenAmptSourceLinearization(solver, .45)
    solver.step(fixed_dt=.45)
    second = GreenAmptSourceLinearization(solver, .75)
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
    np.testing.assert_allclose(tangent.sum(), dot(d, g1), rtol=1.e-12)
    eps = 1.e-4
    values = []
    for delta in (-eps, eps):
        solver, _ = build(delta, all_wet=True)
        solver.step(fixed_dt=.45)
        solver.step(fixed_dt=.75)
        values.append(solver.applied_infil.numpy().copy())
    np.testing.assert_allclose(tangent, (values[1] - values[0]) / (2 * eps), rtol=1.e-6, atol=2.e-12)


def test_committed_fluxes():
    # Test the after-limiter source boundary directly. These face arrays are
    # independent inputs, so an entire hydraulic step would recompute them.
    solver, _ = build()
    rng = np.random.default_rng(432)
    qx = rng.uniform(-1.e-5, 1.e-5, (SHAPE[0], SHAPE[1] + 1))
    qy = rng.uniform(-1.e-5, 1.e-5, (SHAPE[0] + 1, SHAPE[1]))
    d = dict(committed_qx=qx * .1, committed_qy=qy * .2)
    m = GreenAmptSourceLinearization(solver, 1., committed_qx=qx, committed_qy=qy)
    t = m.jvp(d)["applied_infil"]
    g = m.vjp({"applied_infil": np.ones(SHAPE)})
    np.testing.assert_allclose(t.sum(), dot(d, g), rtol=1.e-12)
    assert np.linalg.norm(t) > 0.
    eps = 1.e-4
    values = []
    for delta in (-eps, eps):
        solver, _ = build()
        x = wp.array(qx + delta * d["committed_qx"], device="cpu", dtype=wp.float64)
        y = wp.array(qy + delta * d["committed_qy"], device="cpu", dtype=wp.float64)
        solver._apply_sources(wp.float64(1.), False, False, x, y)
        values.append(solver.applied_infil.numpy().copy())
    np.testing.assert_allclose(t, (values[1] - values[0]) / (2 * eps), rtol=1.e-8, atol=1.e-14)


def test_source_guards():
    with pytest.raises(ValueError, match="coarse FP64"):
        GreenAmptSourceLinearization(build(method="constant")[0], 1.)
    s, _ = build()
    with pytest.raises(ValueError, match="Both committed"):
        GreenAmptSourceLinearization(s, 1., committed_qx=np.zeros(SHAPE))
    m = GreenAmptSourceLinearization(s, 1.)
    with pytest.raises(ValueError, match="Unsupported"):
        m.jvp({"manning_n": np.ones(SHAPE)})
    with pytest.raises(ValueError, match="Unsupported"):
        m.vjp({"discharge": np.ones(SHAPE)})


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_source_cuda():
    outputs = []
    for device in ("cpu", "cuda"):
        solver, d = build(device=device)
        m = GreenAmptSourceLinearization(solver, 1.)
        t = m.jvp(d)
        g = m.vjp({"applied_infil": np.ones(SHAPE)})
        outputs.append(np.concatenate([a.ravel() for a in (*t.values(), *g.values())]))
    np.testing.assert_allclose(*outputs, rtol=1.e-8, atol=1.e-11)
