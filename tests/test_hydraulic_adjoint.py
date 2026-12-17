"""Small real-kernel tests with private independent runs of the public forward solver."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from floodwarp.fv2_solver import FV2Solver, HancockSolver
from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation


def case(method, *, perturb=0.0, device="cpu", mode="sparse", mixed=False, predictor=None, graded=False):
    ny, nx = 5, 12
    rng = np.random.default_rng(3424)
    n = ny * nx
    h = rng.uniform(0.09, 0.2, (ny, nx))
    bed = rng.uniform(-0.01, 0.01, h.shape)
    q = np.column_stack([h.ravel(), rng.uniform(-0.02, 0.02, n), rng.uniform(-0.02, 0.02, n)])
    d = dict(
        q=rng.normal(size=(n, 3)) * 0.05,
        manning=rng.normal(size=n) * 0.012,
        rain_rates=rng.normal(size=3) * 0.004,
        multiplier=rng.normal(size=n) * 0.3,
        fd=rng.normal(size=n) * 0.002,
        conductivity=rng.normal(size=n) * 0.0001,
        f0=rng.normal(size=n) * 0.0001,
    )
    opts = {}
    if mixed:
        opts["manning_precision"] = "fp32_power"
    if predictor is not None:
        opts["flux_precision"] = "fp32_wet"
        opts["predictor_precision"] = predictor
    dx, dy = (np.linspace(0.7, 1.3, nx), np.linspace(1.1, 0.7, ny)) if graded else (1.0, 0.9)
    s = method(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        bed_elevation=bed,
        active_mask=np.ones_like(h),
        manning_n=0.03 + perturb * d["manning"].reshape(h.shape),
        maximum_dt=0.02,
        device=device,
        execution_mode=mode,
        **opts,
    )
    s.q.assign(q + perturb * d["q"])
    s.set_rainfall_hyetograph(
        times_s=[0.0, 0.075, 1.0], rates_m_s=np.array([0.002, 0.003, 0.001]) + perturb * d["rain_rates"]
    )
    s.set_rainfall_spatial_multiplier(multiplier=1.0 + perturb * d["multiplier"].reshape(h.shape))
    s.set_exponential_infiltration(
        f0=0.001 + perturb * d["f0"].reshape(h.shape),
        fd=0.002 + perturb * d["fd"].reshape(h.shape),
        conductivity=0.0001 + perturb * d["conductivity"].reshape(h.shape),
    )
    rows = [
        Observation(0.06, np.arange(n)),
        Observation(0.13, [1, 12, 17], "q", 1),
        Observation(0.13, [2, 11, 19], "volume_x"),
        Observation(0.13, [8, 9], "flux_y"),
        Observation(0.13, [3, 8], "soil"),
        Observation(0.13, [9, 5, 41]),
    ]
    return s, rows, d, rng.normal(size=n + 13)


def forward(s):
    while s.time < 0.06:
        s.step(remaining_time=0.06 - s.time)
    depths = s.q.numpy()[:, 0].copy()
    while s.time < 0.13:
        s.step(remaining_time=0.13 - s.time)
    f = s._fields
    return np.concatenate(
        [
            depths,
            s.q.numpy()[[1, 12, 17], 1],
            f["volume_x"].numpy()[[2, 11, 19]],
            f["flux_y"].numpy()[[8, 9], 0],
            f["soil"].numpy()[[3, 8]],
            s.q.numpy()[[9, 5, 41], 0],
        ]
    )


def test_discrete_sweep():
    method, mode = (FV2Solver, 'dynamic')
    graded = False
    solver, rows, d, w = case(method, mode=mode, graded=graded)
    m = HydraulicLinearization(solver, rows, checkpoint_budget=3)
    np.testing.assert_array_equal(m.replay(), m.predictions)
    tangent = m.jvp(d)
    grad = m.vjp(w, fields=d)
    np.testing.assert_allclose(tangent @ w, sum(np.sum(v * grad[k]) for k, v in d.items()), atol=2.0e-13)
    assert m.diagnostics["checkpoints"] <= 3
    np.testing.assert_array_equal(tangent, m.jvp(d))
    errors = []
    # On the graded RK2 mesh the larger perturbation crosses a limiter switch.
    for eps in [2.0e-6, 2.0e-7] if graded and method is FV2Solver else [2.0e-5, 2.0e-6]:
        hi = forward(case(method, mode=mode, graded=graded, perturb=eps)[0])
        lo = forward(case(method, mode=mode, graded=graded, perturb=-eps)[0])
        np.testing.assert_allclose((hi - lo) / (2 * eps), tangent, rtol=1.0e-6, atol=2.0e-9)
        errors.append(abs((hi - m.predictions) @ w - eps * (tangent @ w)))
    assert errors[-1] < 0.03 * errors[0] + 1.0e-14


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_cuda():
    results = []
    for device in ("cpu", "cuda"):
        s, rows, d, w = case(HancockSolver, device=device)
        m = HydraulicLinearization(s, rows)
        results.append(np.concatenate([m.predictions, m.jvp(d), m.vjp(w, fields=["q"])["q"].ravel()]))
    np.testing.assert_allclose(*results, rtol=1.0e-9, atol=1.0e-11)
