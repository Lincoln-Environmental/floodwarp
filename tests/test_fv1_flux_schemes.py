"""Riemann fluxes, contact transport, shocks and frictional fronts."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp
from floodwarp import full_swe_kernels as kernels
from floodwarp import full_swe_reference as reference
from floodwarp.full_swe_reference import research_flux as numpy_flux
from floodwarp.full_swe_solver import FullSWESolver
from validation.fv1_diffusion_domains import design, front_depth, front_mean


@wp.kernel
def sample_flux(
    left: wp.array(dtype=wp.vec3d),
    right: wp.array(dtype=wp.vec3d),
    mode: int,
    result: wp.array(dtype=wp.vec3d),
):
    k = wp.tid()
    result[k] = kernels.hll(left[k], right[k], wp.float64(9.80665), wp.float64(1e-4), mode)


def build(*, scheme, stage_mode, device, shape=(5, 8), depth=1.0, u=0.3, v=0.1, cap=0.03):
    solver = FullSWESolver(
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros(shape),
        manning_n=0.04,
        active_mask=np.ones(shape, bool),
        gravity=9.80665,
        maximum_dt=cap,
        flux_scheme=scheme,
        stage_boundary_momentum=stage_mode,
        device=device,
    )
    solver.set_water_depth(depth=np.full(shape, depth))
    solver.set_momentum(hu=np.full(shape, depth * u), hv=np.full(shape, depth * v))
    bx = np.zeros((shape[0], shape[1] + 1), int)
    bx[:, [0, -1]] = 1
    bx[::2, -1] = 3
    by = np.zeros((shape[0] + 1, shape[1]), int)
    by[[0, -1]] = 1
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=np.full(bx.shape, 0.1))
    return solver


@pytest.mark.parametrize('scheme', ['legacy_hll', 'contact_hll', 'star_hll', 'star_contact_hll'])
def test_flux_matches_independent_numpy_and_resolves_contacts(scheme, device):
    rng = np.random.default_rng(seed=12345)
    left = rng.uniform(-2, 2, (300, 3))
    right = rng.uniform(-2, 2, (300, 3))
    left[:, 0] = rng.uniform(0.00001, 10, 300)
    right[:, 0] = rng.uniform(0.00001, 10, 300)
    left[:8] = [[1, 0, 2], [1, 1, 2], [1, -1, 2], [0, 0, 0], [1, 0, 2], [0, 0, 0], [1, -10, 2], [1e-5, 0, 0]]
    right[:8] = [
        [1, 0, -3],
        [1, 1, -3],
        [1, -1, -3],
        [1, 0, 2],
        [0, 0, 0],
        [0, 0, 0],
        [1, 10, -3],
        [1e-5, 0, 0],
    ]
    out = wp.zeros(len(left), dtype=wp.vec3d, device=device)
    mode = ('legacy_hll', 'contact_hll', 'star_hll', 'star_contact_hll').index(scheme)
    wp.launch(
        kernel=sample_flux,
        dim=len(left),
        inputs=[
            wp.array(left, dtype=wp.vec3d, device=device),
            wp.array(right, dtype=wp.vec3d, device=device),
            mode,
            out,
        ],
        device=device,
    )
    actual = out.numpy()
    expected = reference.hll_flux(left=left, right=right, gravity=9.80665, dry_depth=1e-4, flux_scheme=scheme)
    np.testing.assert_allclose(actual=actual, desired=expected, rtol=3e-13, atol=3e-13)
    assert np.isfinite(actual).all()
    if 'contact' in scheme:
        np.testing.assert_array_equal(actual=actual[:3, 2], desired=np.array([0.0, 2.0, 3.0]))
        baseline = reference.hll_flux(
            left=left,
            right=right,
            gravity=9.80665,
            dry_depth=1e-4,
            flux_scheme='star_hll' if mode == 3 else 'legacy_hll',
        )
        np.testing.assert_allclose(actual=actual[:, :2], desired=baseline[:, :2], rtol=3e-13, atol=3e-13)
    assert actual[5, 2] == 0.0


def test_exact_c7d8a43_historical_replay_and_missing_field_rejection():
    path = Path(__file__).parent / 'fixtures/fv1_c7d8a43_legacy.npz'
    with np.load(file=path) as saved:
        solver = FullSWESolver(
            ny=6,
            nx=8,
            dx=1.0,
            dy=1.0,
            bed_elevation=saved['bed'],
            manning_n=0.04,
            active_mask=np.ones((6, 8), bool),
            device='cpu',
            gravity=9.80665,
            maximum_dt=0.01,
            stage_boundary_momentum='discharge_extrapolation',
            flux_scheme='legacy_hll',
        )
        solver.set_water_depth(depth=saved['h'])
        solver.set_momentum(hu=saved['hu'], hv=saved['hv'])
        solver.set_boundary_type_qx(boundary_type=saved['bx'])
        solver.set_boundary_type_qy(boundary_type=saved['by'])
        solver.set_boundary_stage_qx(stage=saved['sx'])
        solver.set_source_rates(rain=0.0003, infil=0.0002)
        solver.run_device_loop(duration=0.1, use_cuda_graph=False)
        legacy = solver.capture_state()
        legacy['configuration'].pop('flux_scheme')
        legacy['configuration'].pop('stage_boundary_momentum')
        solver.restore_state(state=legacy)
        solver.run_device_loop(duration=0.1, use_cuda_graph=False)
        np.testing.assert_array_equal(actual=solver.get_conservative_state(), desired=saved['final'])
        np.testing.assert_array_equal(actual=solver._fields['flux_x'].numpy(), desired=saved['flux_x'])
        np.testing.assert_array_equal(actual=solver._fields['flux_y'].numpy(), desired=saved['flux_y'])
        assert solver.steps == int(saved['steps'])
        candidate = build(
            scheme='contact_hll', stage_mode='velocity_extrapolation', device='cpu', shape=(6, 8)
        )
        snapshot = candidate.capture_state()
        with pytest.raises(ValueError, match='configuration'):
            candidate.restore_state(state=legacy)
        for key, value in snapshot['arrays'].items():
            np.testing.assert_array_equal(actual=candidate.capture_state()['arrays'][key], desired=value)


def test_contact_flux_advects_shear_without_overshoot_or_energy_gain():
    scheme = 'contact_hll'
    u = 1.0
    shape = (4, 80)
    h = np.ones(shape)
    hu = np.full(shape, u)
    hv = np.where(np.indices(shape)[1] < 40, 0.5, -0.5)
    solver = FullSWESolver(
        ny=4,
        nx=80,
        dx=1.0,
        dy=1.0,
        bed_elevation=np.zeros(shape),
        manning_n=0.0,
        active_mask=np.ones(shape, bool),
        device='cpu',
        gravity=9.80665,
        flux_scheme=scheme,
        stage_boundary_momentum='velocity_extrapolation',
        maximum_dt=0.1,
    )
    solver.set_water_depth(depth=h)
    solver.set_momentum(hu=hu, hv=hv)
    bx = np.zeros((4, 81), int)
    bx[:, [0, -1]] = 3
    by = np.zeros((5, 80), int)
    by[[0, -1]] = 3
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_type_qy(boundary_type=by)
    solver.set_boundary_stage_qx(stage=np.ones(bx.shape))
    solver.set_boundary_stage_qy(stage=np.ones(by.shape))
    initial = solver.get_conservative_state()
    solver.run_device_loop(duration=1.0, use_cuda_graph=False)
    q = solver.get_conservative_state()
    assert q[..., 2].min() >= -0.5 - 1e-14 and q[..., 2].max() <= 0.5 + 1e-14
    assert np.sum(q[..., 2] ** 2) <= np.sum(initial[..., 2] ** 2) + 1e-12
    assert q[1, 40, 2] > initial[1, 40, 2]


def physical_flux(*, state, g):
    h, m, n = state
    return np.array([m, m * m / h + g * h * h / 2.0, m * n / h])


def outer_bounds(*, left, right, g):
    hl, hr = left[0], right[0]
    ul, ur = left[1] / hl, right[1] / hr
    cl, cr = np.sqrt(g * np.array([hl, hr]))
    head = min(ul - cl, ur - cr)
    tail = max(ul + cl, ur + cr)
    cm = (cl + cr) / 2.0 + (ul - ur) / 4.0
    if cm > 0.0:
        um = (ul + ur) / 2.0 + cl - cr
        head, tail = min(head, um - cm), max(tail, um + cm)
    return head, tail


def random_states(*, rng, count):
    h = 10.0 ** rng.uniform(low=-3.0, high=1.0, size=count)
    velocity = rng.uniform(low=-12.0, high=12.0, size=(count, 2))
    return np.column_stack((h, h[:, None] * velocity))


def test_hllc_three_rankine_hugoniot_jumps():
    rng = np.random.default_rng(seed=67123)
    left = random_states(rng=rng, count=500)
    right = random_states(rng=rng, count=500)
    left[0], right[0] = (2.0, 0.0, 0.0), (0.4, 0.0, 0.0)
    g = 9.81
    flux = numpy_flux(left=left, right=right, gravity=g, dry_depth=1.0e-4, flux_scheme='hllc')
    for a, b, actual in zip(left, right, flux, strict=True):
        lower, upper = outer_bounds(left=a, right=b, g=g)
        fl, fr = physical_flux(state=a, g=g), physical_flux(state=b, g=g)
        if lower >= 0.0 or upper <= 0.0:
            expected = fl if lower >= 0.0 else fr
        else:
            hll = (upper * b - lower * a - (fr - fl)) / (upper - lower)
            assert hll[0] > 0.0
            la, rb = hll.copy(), hll.copy()
            la[2], rb[2] = hll[0] * a[2] / a[0], hll[0] * b[2] / b[0]
            fa = fl + lower * (la - a)
            fb = fr + upper * (rb - b)
            middle = fa[0] / hll[0]
            assert lower <= middle <= upper
            np.testing.assert_allclose(actual=fb - fa, desired=middle * (rb - la), atol=3.0e-12)
            expected = fa if middle >= 0.0 else fb
        np.testing.assert_allclose(actual=actual, desired=expected, rtol=2.0e-12, atol=3.0e-12)


def test_frictional_front_satisfies_momentum_and_cell_average():
    for case in design():
        if case.family != "front":
            continue
        x = np.array([0.01, 0.1, 1.0, 5.0, 15.0])
        dh = 1.0e-5
        h = front_depth(distance=x, case=case)
        deriv = (front_depth(distance=x + dh, case=case) - front_depth(distance=x - dh, case=case)) / (2 * dh)
        np.testing.assert_allclose(
            deriv, (case.n * case.speed) ** 2 / h ** (4 / 3) - case.slope, rtol=4e-7, atol=2e-10
        )
        low = np.array([-2.0, 0.0, 0.1, 25.0])
        for hi in (low + 2.5, low + 10):
            mean = front_mean(low=low, high=hi, case=case, order=16)
            other = front_mean(low=low, high=hi, case=case, order=48)
            np.testing.assert_allclose(mean, other, atol=2e-9, rtol=1e-8)
