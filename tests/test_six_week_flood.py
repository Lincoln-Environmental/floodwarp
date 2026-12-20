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


def test_crest_timing_and_restart_modes(tmp_path, monkeypatch):
    import json

    from benchmarks import floodplain_crest as crest

    b = GridBuilder(extent=(0.0, 4860.0, 120.0, 5140.0), base_size=20.0)
    b.refine_lines([[(0.0, 5000.0), (120.0, 5000.0)]], cell_size=5.0, buffer=45.0)
    grid = b.build(method="quadtree")
    case = river.setup(grid)
    flux = np.array([0.0, 900.0, 120.0, 9.895833])
    start = np.column_stack((case.depth, case.hu, case.hv))
    monkeypatch.setattr(crest, "SEGMENTS", (2, 1))
    for method in crest.METHODS:
        crest.benchmark(case, flux, start, method, "cpu", tmp_path, "fixture")
        report = json.loads((tmp_path / f"{method}.json").read_text())
        assert report["wall_s"] > 0.0
        assert len(report["intervals"]) == 2
        for interval in report["intervals"]:
            assert interval["timing"]["thread_cpu_s"] > 0.0
            assert interval["water_m3"]["boundary_inflow"] == pytest.approx(
                120.0 * interval["end_s"]
            )
            assert abs(interval["water_m3"]["residual"]) < 1.0e-9

    # The optional dry sample must use the production compact path and
    # overwrite neither the crest restart nor its reference comparisons.
    base = tmp_path / "base"
    base.mkdir()
    crest.benchmark(
        case, [0, 3, 8, 0], start, "explicit", "cpu", base, "fixture", segments=(3,)
    )
    sample = json.loads((base / "explicit.json").read_text())
    assert sample["intervals"][0]["packs"] >= 1
    assert sample["wall_s"] == sample["intervals"][0]["timing"]["wall_s"]
    assert json.loads((tmp_path / "explicit.json").read_text())["rain_mm_h"] > 0

    monkeypatch.setattr(river, "mesh", lambda: grid)
    monkeypatch.setattr(river, "PERIOD", 3)
    monkeypatch.setattr(river, "END", 6)
    np.savez(tmp_path / "grid.npz", **case.fields())
    (tmp_path / "forcing.csv").write_text(
        "start_s,end_s,inflow_m3_s,rain_mm_h\n0,3,120,9.895833\n3,6,80,5\n"
    )
    river.simulate(tmp_path, until_s=3, integration="packed")
    with pytest.raises(ValueError, match="changed"):
        river.simulate(tmp_path, until_s=6, resume=True, integration="diagonal")
    end = river.simulate(tmp_path, until_s=6, resume=True, integration="packed")
    assert end[0] == 6


def test_auto_restart_during_wet_phase(tmp_path, monkeypatch, capsys):
    import json

    from benchmarks.floodplain_switching import hydrograph

    table = np.loadtxt(
        Path(__file__).resolve().parents[1] / "examples/six_week_flood/forcing.csv",
        delimiter=",",
        skiprows=1,
    )
    phases = hydrograph(table)
    assert sum(row[1] for row in phases) == 3600
    assert phases[1][2:] == pytest.approx((120.0, table[:, 3].max()))
    b = GridBuilder(extent=(0.0, 0.0, 120.0, 10000.0), base_size=20.0)
    b.refine_lines([[(0.0, 5000.0), (120.0, 5000.0)]], cell_size=5.0, buffer=45.0)
    grid = b.build(method="quadtree")
    case = river.setup(grid)
    monkeypatch.setattr(river, "mesh", lambda: grid)
    monkeypatch.setattr(river, "PERIOD", 3)
    monkeypatch.setattr(river, "END", 12)
    for name in ("full", "resumed"):
        folder = tmp_path / name
        folder.mkdir()
        np.savez(folder / "grid.npz", **case.fields())
        (folder / "forcing.csv").write_text(
            "start_s,end_s,inflow_m3_s,rain_mm_h\n"
            "0,3,8,0\n3,6,120,3\n6,9,8,0\n9,12,8,0\n"
        )
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    river.simulate(full, until_s=12, integration="auto")
    intervals = json.loads(capsys.readouterr().out.splitlines()[-1])["intervals"]
    assert [i["schedules"][0]["mode"] for i in intervals] == [
        "compact",
        "implicit",
        "implicit",
        "compact",
    ]
    river.simulate(resumed, until_s=6, integration="auto")
    with pytest.raises(ValueError, match="changed"):
        river.simulate(resumed, until_s=12, integration="packed", resume=True)
    river.simulate(resumed, until_s=12, integration="auto", resume=True)
    with (
        np.load(full / "checkpoint.npz") as a,
        np.load(resumed / "checkpoint.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_gpu_cost_model():
    import csv

    from benchmarks import floodplain_gpu_estimate as estimate

    with (estimate.CASE / "forcing.csv").open(newline="") as fp:
        table = list(csv.DictReader(fp))
    forcing, _ = estimate.schedule(table, 0, 0)
    assert forcing == {"base": 3808, "minor": 56, "crest": 168}
    bins, saves = estimate.schedule(table, 6, 24)
    assert bins == {"base": 3616, "minor": 152, "crest": 264}
    assert saves == {"dry": 100, "post": 804, "crest": 104}
    assert estimate.schedule(table, 1000, 1000)[0].total() == len(table)
    rates = estimate.historical_rates()
    assert estimate.interpolate(rates[0], 250000) == pytest.approx(1020.098, abs=0.001)
    runs = estimate.read_json(estimate.REVIEW / "leaf_crest.json")["runs"]
    work = {r["method"]: r["intervals"] for r in runs}
    assert sum(map(estimate.extra_kernels, work["packed"])) == 163202
    assert sum(map(estimate.extra_kernels, work["diagonal"])) == 134509
    for method in estimate.METHODS:
        intervals = work[method]
        low = estimate.model(intervals, False, rates, 304552, 1, 2)
        high = estimate.model(intervals, False, rates, 304552, 2, 12)
        assert 0 < low < high


def test_measured_projection_rejects_mixed_trials(tmp_path):
    import json

    from benchmarks import floodplain_gpu_estimate as estimate

    forcing = [{"inflow_m3_s": 8, "rain_mm_h": rain} for rain in (0, 3, 9)]
    for folder, record in zip(("base", "minor", "."), forcing, strict=True):
        directory = tmp_path / folder
        directory.mkdir(exist_ok=True)
        for method in estimate.METHODS:
            sample = dict(
                record,
                inputs="fixture",
                device="cpu",
                initial_q_sha256=folder,
                method=method,
                wall_s=1.5,
                intervals=[{"duration_s": 900}],
            )
            path = directory / f"{method}.json"
            path.write_text(json.dumps(sample))
    times, device = estimate.measured(tmp_path, "fixture", forcing)
    assert device == "cpu" and times["packed"]["minor"] == 1.5
    path.write_text(json.dumps(dict(sample, initial_q_sha256="different")))
    with pytest.raises(ValueError, match="initial states"):
        estimate.measured(tmp_path, "fixture", forcing)
