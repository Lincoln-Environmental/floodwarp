"""Contracts for the prepared six-week case and its checkpointed driver."""

from pathlib import Path

import numpy as np
import pytest

from benchmarks import floodplain_six_weeks as river
from floodwarp import GridBuilder


def test_flood_forcing_and_refinement():
    path = Path(__file__).resolve().parents[1] / "examples" / "six_week_flood"
    t, q, rain = river.forcing()
    table = np.loadtxt(path / "forcing.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(table, np.column_stack((t[:-1], t[1:], q, rain)))
    assert t[0] == 0 and t[-1] == 42 * 86400
    assert np.all(np.diff(t) == 900) and q.max() == 120.0
    assert np.dot(q, np.diff(t)) == pytest.approx(36288000.0, abs=1e-6)
    # Contiguous positive rainfall intervals delimit the five storms.
    indices = np.flatnonzero(np.diff((rain > 0).astype(int), prepend=0, append=0))
    np.testing.assert_allclose(
        [rain[a:b].sum() / 4 for a, b in indices.reshape(-1, 2)], [6, 9, 120, 12, 8]
    )
    assert q[rain.argmax()] == 120.0
    with np.load(path / "grid.npz", allow_pickle=False) as f:
        x, y = f["centres_m"].T
        widths = f["widths_m"]
        assert np.all(widths[:, 0] == widths[:, 1])
        np.testing.assert_array_equal(np.unique(widths), [5, 10, 20])
        assert widths.prod(axis=1).sum() == 100_000_000.0
        channel = abs(y - river.centreline(x)[0]) < 21.4
        assert np.all(widths[channel] == 5)
        assert np.all(widths[abs(y - 5000) > 500] == 20)
        ids = f["west_cells"]
        unit_flow = f["initial_hu_m2_s"][ids] * widths[ids, 1]
        np.testing.assert_allclose(
            unit_flow, q[0] * f["west_discharge_fraction"], atol=1e-12
        )


def test_replay_across_rate_changes(tmp_path, monkeypatch):
    # Short intervals exercise a rise, a downpour and a falling limb.
    # Keep the production driver and solver, shrink only the inputs.
    grid = GridBuilder(extent=(0.0, 0.0, 60.0, 40.0), base_size=5.0).build(
        method="quadtree"
    )
    zero = np.zeros(grid.n)
    west = grid.boundary_cells("west")
    case = river.Floodplain(
        grid,
        zero,
        zero + 0.035,
        zero + 0.5,
        zero,
        zero,
        zero,
        np.full(len(west), 1.0 / len(west)),
    )
    monkeypatch.setattr(river, "mesh", lambda: grid)
    monkeypatch.setattr(river, "PERIOD", 1)
    monkeypatch.setattr(river, "END", 4)
    lines = (
        "start_s,end_s,inflow_m3_s,rain_mm_h\n0,1,8,0\n1,2,120,10\n2,3,55,5\n3,4,8,0\n"
    )
    for name in ("continuous", "restart"):
        folder = tmp_path / name
        folder.mkdir()
        np.savez(folder / "grid.npz", **case.fields())
        (folder / "forcing.csv").write_text(lines)
    direct = tmp_path / "continuous"
    split = tmp_path / "restart"
    river.simulate(direct, until_s=4, dense=True)
    river.simulate(split, until_s=2)
    with pytest.raises(FileExistsError):
        river.simulate(split, until_s=4)
    (split / "forcing.csv").write_text(lines.replace("120", "121"))
    with pytest.raises(ValueError, match="changed"):
        river.simulate(split, until_s=4, resume=True)
    (split / "forcing.csv").write_text(lines)
    river.simulate(split, until_s=4, resume=True)
    assert (split / "history.csv").read_bytes() == (direct / "history.csv").read_bytes()
    with (
        np.load(direct / "checkpoint.npz") as a,
        np.load(split / "checkpoint.npz") as b,
    ):
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
        last = dict(zip(river.COLUMNS, a["history"][-1], strict=True))
        assert last["rain_m3"] == pytest.approx(15 * 2400 / 3.6e6)
        assert last["boundary_inflow_m3"] == pytest.approx(191.0)
        assert abs(last["residual_m3"]) < 1e-9
