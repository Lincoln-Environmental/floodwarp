"""Shared-state explicit and implicit stepping on a single local mesh."""

import os

import numpy as np
import pytest

from floodwarp import RectilinearGrid, as_local_grid, create_local_solver


@pytest.fixture
def strip():
    return as_local_grid(RectilinearGrid.uniform(nx=120, ny=6, dx=1.0))


def channel(grid, device, *, two_rate, dt):
    x, y = grid.centres.T
    model = create_local_solver(
        grid,
        device=device,
        bed_elevation=np.where(x < 5, 0.0, 1.0),
        maximum_dt=dt,
        auto_switch=True,
        implicit_gravity=True,
        subcycle_mask=x < 12 if two_rate else None,
    )
    model.set_water_depth(np.where(x < 5, 0.5 + 0.02 * np.sin(y), 0.0))
    return model


def modes(stats):
    return [event["mode"] for event in stats["schedules"]]


@pytest.mark.parametrize("two_rate", [True, False])
def test_return_to_compact_during_one_call(strip, device, two_rate):
    check_recession(strip, device, two_rate)


def check_recession(strip, device, two_rate):
    s = channel(strip, device, two_rate=two_rate, dt=0.05)
    infil = np.where(strip.centres[:, 0] < 5, 0.0, 0.002)
    s.set_source_rates(infil=infil)
    assert modes(s.run_device_loop(duration=0.1)) == ["compact"]
    s.set_source_rates(rain=0.003, infil=infil)
    wet = s.run_device_loop(duration=0.5)
    assert modes(wet) == ["implicit"] and wet["packs"] == 0
    assert s.get_water_depth().min() > 0
    s.set_source_rates(infil=infil)
    # Let the film drain and a compact step commit, then exhaust the
    # caller's step budget. The whole call must roll back across the switch.
    state = s.get_conservative_state()
    totals = s.cells.totals.numpy().copy()
    time, steps = s.time, s.steps
    with pytest.raises(ArithmeticError, match="step limit"):
        s.run_device_loop(duration=2.5, max_steps=33)
    assert (s.time, s.steps) == (time, steps)
    np.testing.assert_array_equal(s.get_conservative_state(), state)
    np.testing.assert_array_equal(s.cells.totals.numpy(), totals)
    stats = s.run_device_loop(duration=2.5)
    assert modes(stats) == ["implicit", "compact"]
    assert stats["schedules"][1]["step"] == 32
    assert stats["schedules"][1]["elapsed_s"] == pytest.approx(1.6)
    assert stats["steps"] == 50
    assert abs(s.cumulative_accounting()["residual"]) < 1e-10
    assert modes(s.run_device_loop(duration=0.1)) == ["compact"]
    # Full-grid receipt capture must stay independent of compact replay.
    assert np.max(abs(s.step_with_receipt(remaining_time=0.02).defect())) < 1e-12
    s.set_source_rates(rain=0.003, infil=infil)
    assert modes(s.run_device_loop(duration=0.1)) == ["implicit"]


def test_spreading_front_switches_without_rain(strip, device):
    check_spreading(strip, device)


@pytest.mark.skipif(os.getenv("FLOODWARP_VULKAN") != "1", reason="requires installed direct worker")
def test_leaf_switch(strip):
    check_recession(strip, "vulkan:0", True)
    check_spreading(strip, "vulkan:0")


def check_spreading(strip, device):
    x = strip.centres[:, 0]
    s = create_local_solver(
        strip,
        device=device,
        implicit_gravity=True,
        subcycle_mask=x < 35,
        auto_switch=True,
        maximum_dt=0.25,
        manning_n=0.0,
    )
    s.set_water_depth(np.where(x < 4, 0.9, 0.0))
    s.set_boundary_inflow(side="west", discharge_m3_s=1.0)
    result = s.run_device_loop(duration=8.0)
    assert modes(result) == ["compact", "implicit"]
    assert result["packs"] > 1
    assert result["schedules"][1]["list_cells"] > strip.n / 8
    assert result["substeps"] > 0
    budget = s.cumulative_accounting()
    assert budget["boundary_inflow"] == pytest.approx(8.0)
    assert abs(budget["residual"]) < 1e-10


def test_dry_and_wet_equal_the_corresponding_fixed_methods(strip, device):
    s = channel(strip, device, two_rate=True, dt=0.5)
    x = strip.centres[:, 0]
    for rain, expected in [(0.0, "compact"), (0.001, "implicit"), (0.0, "compact")]:
        ref = create_local_solver(
            strip,
            device=device,
            maximum_dt=0.5,
            bed_elevation=np.where(x < 5, 0.0, 1.0),
            implicit_gravity=bool(rain),
            subcycle_mask=x < 12 if rain else None,
        )
        state = s.get_conservative_state()
        ref.set_water_depth(state[:, 0])
        ref.set_momentum(hu=state[:, 1], hv=state[:, 2])
        ref.cells.totals.assign(s.cells.totals)
        for solver in (s, ref):
            solver.set_source_rates(rain=rain, infil=np.where(x < 5, 0.0, 0.002))
        stats = s.run_device_loop(duration=1.0)
        fixed = ref.run_device_loop(duration=1.0, sparse=not rain)
        assert modes(stats) == [expected]
        assert stats["steps"] == fixed["steps"]
        assert stats["pressure_iterations"] == fixed.get("pressure_iterations", 0)
        assert stats["substeps"] == fixed.get("substeps", 0)
        np.testing.assert_array_equal(
            s.get_conservative_state(), ref.get_conservative_state()
        )
        np.testing.assert_array_equal(s.cells.totals.numpy(), ref.cells.totals.numpy())
    assert abs(s.cumulative_accounting()["residual"]) < 1e-10


def test_auto_requires_implicit(strip):
    with pytest.raises(ValueError, match="implicit_gravity"):
        create_local_solver(strip, auto_switch=True)
    with pytest.raises(ValueError, match="boolean"):
        create_local_solver(strip, auto_switch=1, implicit_gravity=True)


def test_empty_grid_can_reactivate(strip, device):
    s = create_local_solver(
        strip, device=device, implicit_gravity=True, auto_switch=True, maximum_dt=0.5
    )
    s.set_source_rates(infil=1e-6)
    result = s.run_device_loop(duration=3.0)
    assert result["steps"] == 6 and result["pressure_iterations"] == 0
    assert result["active_cells"] == result["active_faces"] == 0
    assert modes(result) == ["compact"]
    s.set_boundary_inflow(side="west", discharge_m3_s=0.2)
    result = s.run_device_loop(duration=0.5)
    assert result["active_cells"] > 0
    assert s.cumulative_accounting()["boundary_inflow"] == pytest.approx(0.1)
    s.set_source_rates(rain=np.full(strip.n, 1e-5))
    assert modes(s.run_device_loop(duration=0.2)) == ["implicit"]
    assert abs(s.cumulative_accounting()["residual"]) < 1e-12


def test_compact_replay_reads_new_ids_after_pressure(strip, monkeypatch):
    """Exercise the CUDA capture path on Warp CPU with two equal-sized lists."""
    from floodwarp.local_active import ActiveLeaves

    monkeypatch.setattr(ActiveLeaves, "explicit", ActiveLeaves.captured_explicit)
    s = create_local_solver(
        strip, device="cpu", implicit_gravity=True, auto_switch=True, maximum_dt=0.5
    )
    x = strip.centres[:, 0]
    rain = np.zeros_like(x)
    graph = None
    for mask, mode in [(x < 3, "compact"), (x > 0, "implicit"), (x > 117, "compact")]:
        rates = 0.001 * mask
        s.set_source_rates(rain=rates, infil=0.002)
        stats = s.run_device_loop(duration=1.0)
        assert modes(stats) == [mode]
        if graph is None:
            graph = s._active.graph
        assert graph is not None and s._active.graph is graph
        rain += rates
        np.testing.assert_allclose(s.cells.totals.numpy()[:, 0], rain, atol=1e-15)
        np.testing.assert_array_equal(s.get_water_depth(), 0.0)
    s.maximum_dt = 0.25
    assert s.run_device_loop(duration=1.0)["steps"] == 4
    assert s._active.graph is not graph


def test_thinning_film_shrinks_the_work_list(strip, device):
    x = strip.centres[:, 0]
    s = channel(strip, device, two_rate=True, dt=0.05)
    ref = create_local_solver(
        strip, device=device, bed_elevation=np.where(x < 5, 0.0, 1.0), maximum_dt=0.05
    )
    for solver in (s, ref):
        solver.set_water_depth(np.where(x < 5, 0.5, np.where(x < 12, 1e-4, 0.0)))
        solver.set_source_rates(infil=np.where(x < 5, 0.0, 0.01))
    stats = s.run_device_loop(duration=7.0)
    assert modes(stats) == ["compact"]
    assert stats["packs"] == 2
    assert stats["schedules"][0]["list_cells"] > stats["active_cells"]
    assert stats["pressure_iterations"] == 0
    assert abs(s.cumulative_accounting()["residual"]) < 1e-10
    assert ref.run_device_loop(duration=7.0, sparse=True)["packs"] == 1
    np.testing.assert_array_equal(
        s.get_conservative_state(), ref.get_conservative_state()
    )
    np.testing.assert_array_equal(s.cells.totals.numpy(), ref.cells.totals.numpy())


@pytest.mark.skipif(os.getenv("FLOODWARP_VULKAN") != "1", reason="requires installed direct worker")
@pytest.mark.parametrize("fraction", [.21, 1.])
def test_leaf_switch_measured_schedule(strip, fraction):
    """Reproduce each selected interval with manual Warp CPU hydraulics."""
    x, y = strip.centres.T
    active = x < 120 * fraction
    fast = x < 50
    options = dict(maximum_dt=.05, bed_elevation=np.where(active, 0., 1.), manning_n=.03)
    pressure = dict(implicit_gravity=True, pressure_mask=x < 20)
    with create_local_solver(
        strip, device="vulkan:0", auto_switch=True, switch_policy="measured",
        subcycle_mask=fast, **pressure, **options,
    ) as solver:
        solver.set_water_depth(np.where(active, .5 + .005*np.sin(y), 0.))
        q = solver.get_conservative_state().copy()
        with pytest.raises(ArithmeticError, match="step limit"):
            solver.run_device_loop(duration=.75, max_steps=7)
        np.testing.assert_array_equal(solver.get_conservative_state(), q)
        stats = solver.run_device_loop(duration=.75)
        assert stats["backend"] == "direct_vulkan"
        samples = stats["method_samples"]
        explicit = "dense" if fraction == 1. else "compact"
        assert [s["mode"] for s in samples[:4]] == ["packed", "subcycled", "single-packed", explicit]
        assert sum(s["steps"] for s in samples) == stats["steps"] == 15
        assert sum(s["pressure_iterations"] for s in samples) == stats["pressure_iterations"]
        assert sum(s["duration_s"] for s in samples) == pytest.approx(.75)
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-10
        residual = strip.areas*(solver.get_conservative_state()[:, 0] - q[:, 0])
        volumes = solver.get_interval_face_volumes()
        for sign, cells in ((1., solver.faces.conn.left), (-1., solver.faces.conn.right)):
            ids = cells.numpy()
            np.add.at(residual, ids[ids >= 0], sign*volumes[ids >= 0])
        np.testing.assert_allclose(residual, 0., atol=1.e-12)
        for sample in samples:
            assert sample["wall_s"] > 0.
            mode = sample["mode"]
            mask = fast if mode in ("packed", "subcycled") else None
            gravity = pressure if mode in ("packed", "single-packed") else {}
            manual = create_local_solver(strip, device="cpu", subcycle_mask=mask, **options, **gravity)
            manual.set_water_depth(q[:, 0])
            manual.set_momentum(hu=q[:, 1], hv=q[:, 2])
            manual.run_device_loop(duration=.05*sample["steps"], sparse=mode == "compact")
            q = manual.get_conservative_state()
        np.testing.assert_allclose(solver.get_conservative_state(), q, rtol=0., atol=2.e-12)


@pytest.mark.parametrize("device", ["vulkan:0", "rust:cpu"])
def test_leaf_switch_surveys_across_short_gauge_windows(strip, device):
    flag = "FLOODWARP_VULKAN" if device == "vulkan:0" else "FLOODWARP_RUST_CPU"
    if os.getenv(flag) != "1":
        pytest.skip(f"Requires {flag}=1")
    x, y = strip.centres.T
    policy = dict(switch_policy="measured") if device == "vulkan:0" else dict(cpu_policy="measured")
    with create_local_solver(strip, device=device, implicit_gravity=True, auto_switch=True,
                             pressure_mask=x < 20, subcycle_mask=x < 50, maximum_dt=.05, **policy) as solver:
        solver.set_water_depth(.5 + .005*np.sin(y))
        before = solver.get_conservative_state().copy()
        options = dict(times=np.arange(1, 9)/32., gauges=[("depth", [0, 117])])
        failure = ArithmeticError if device == "vulkan:0" else RuntimeError
        with pytest.raises(failure, match="step limit"):
            solver.run_gauges(max_steps=5, **options)
        np.testing.assert_array_equal(before, solver.get_conservative_state())
        stats = solver.run_gauges(**options)
        assert stats["steps"] == 8
        assert [event["mode"] for event in stats["schedules"]] == [
            "packed", "packed", "subcycled", "subcycled", "single-packed", "single-packed",
            "dense", "dense",
        ]
        np.testing.assert_array_equal(stats["gauges"][-1], solver.get_conservative_state()[[0, 117], 0])
        assert abs(solver.cumulative_accounting()["residual"]) < 1.e-10
