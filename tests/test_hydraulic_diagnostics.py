"""Accepted face volumes, flow reversal and hydrograph errors."""

import json
from pathlib import Path

import numpy as np
import pytest
from floodwarp.boundary_conditions import BOUNDARY_SPECIFIED_STAGE
from floodwarp.local_inertial_solver import LocalInertialSolver
from research.floodwarp_methods_paper.fidelity.hydrograph import evaluate


def test_absolute_exceeds_net_under_flow_reversal(device: str):
    # Ponded water against an eastern SPECIFIED_STAGE boundary: the stage is
    # first held above the pond surface (inflow, qx < 0 on the east face),
    # then lowered to bed level (drainage, qx > 0), so the face reverses
    # sign mid-run.
    ny, nx = 2, 3
    solver = LocalInertialSolver(
        ny=ny,
        nx=nx,
        dx=2.0,
        dy=2.0,
        bed_elevation=np.zeros((ny, nx)),
        manning_n=np.full((ny, nx), 0.05),
        active_mask=np.ones((ny, nx), dtype=np.int32),
        device=device,
        maximum_dt=0.05,
        adaptive_dt_growth_factor=None,
        track_cumulative_face_volumes=True,
    )
    boundary = solver.boundary_type_qx.numpy()
    boundary[:, nx] = BOUNDARY_SPECIFIED_STAGE
    solver.set_boundary_type_qx(boundary_type=boundary)
    stage = np.zeros((ny, nx + 1))
    stage[:, nx] = 0.55
    solver.set_boundary_stage_qx(stage=stage)
    solver.set_water_depth(np.full((ny, nx), 0.4))

    dt = 0.05
    east_fluxes = []
    for _ in range(5):
        solver.step(remaining_time=dt, fixed_dt=dt)
        east_fluxes.append(solver.get_qx()[:, nx].copy())
    stage[:, nx] = 0.0
    solver.set_boundary_stage_qx(stage=stage)
    # The inflow phase builds inward momentum, so the drainage phase needs
    # more steps before the face flux changes sign.
    for _ in range(30):
        solver.step(remaining_time=dt, fixed_dt=dt)
        east_fluxes.append(solver.get_qx()[:, nx].copy())

    east_fluxes = np.asarray(east_fluxes)
    assert np.any(east_fluxes < 0.0)
    assert np.any(east_fluxes > 0.0)

    volumes = solver.get_cumulative_face_volumes()
    dy = float(solver.dy)
    net = volumes["cumulative_net_qx_volume_m3"][:, nx]
    absolute = volumes["cumulative_abs_qx_volume_m3"][:, nx]
    np.testing.assert_allclose(absolute, dy * dt * np.sum(np.abs(east_fluxes), axis=0), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(net, dy * dt * np.sum(east_fluxes, axis=0), rtol=1e-9, atol=1e-12)
    # Strictly greater where the flow reversed sign during the run.
    assert np.all(absolute > np.abs(net))


@pytest.fixture
def config():
    source = Path(__file__).resolve().parents[1] / "research/floodwarp_methods_paper/fidelity/design.json"
    return json.loads(source.read_text())


def compare(*, model, reference, cfg, edges=None):
    if edges is None:
        edges = np.arange(len(model) + 1)
    return evaluate(edges=edges, model=model, reference=reference, config=cfg)


def triangle(*, half_width, centre, bins=100):
    wave = np.maximum(0.0, 1 - np.abs(np.arange(bins) - centre) / half_width)
    return wave / wave.sum()


def test_progressive_equal_volume_broadening(config):
    ref = triangle(half_width=8, centre=40)
    last = 0
    for width in (12, 18, 24):
        row = compare(model=triangle(half_width=width, centre=40), reference=ref, cfg=config)
        assert row["volume_bias_pct"] == pytest.approx(0, abs=1e-12)
        assert row["peak_bias_pct"] == pytest.approx(100 * (8 / width - 1))
        assert row["centroid_delay_s"] == pytest.approx(0, abs=1e-12)
        assert row["width80_bias_pct"] > last
        assert row["shape_tv_pct"] > 0
        last = row["width80_bias_pct"]
