"""Matched Hancock schedules on a perennial channel with three catchment-wide storms."""

from hashlib import sha256

import numpy as np
import warp as wp

from floodwarp.solver_factory import create_overland_solver

# Each pulse has a five-second rise, a 20-second plateau and a five-second fall.
PEAKS_MM_H = (48.0, 90.0, 48.0)
LOSS_MM_H = 36.0
CELL_SIZE = 10.0


def rainfall(*, period_s):
    if period_s <= 30.0:
        raise ValueError("The rainfall period must leave a dry interval between pulses")
    times = [0.0]
    rates = [0.0]
    for pulse, peak in enumerate(PEAKS_MM_H, start=1):
        start = pulse * period_s - 30.0
        times.extend([start, start + 5.0, start + 25.0, start + 30.0])
        rates.extend([0.0, peak, peak, 0.0])
    times.append((len(PEAKS_MM_H) + 1) * period_s)
    rates.append(0.0)
    return np.array(times), np.array(rates) / 3.6e6


def channel(*, nx, ny, mode, device, period_s=120.0, timestep_predictor="legacy",
            spacing=CELL_SIZE, grade=0.0004, maximum_dt=1., roughness_scale=1., **options):
    """Start with a flowing, four-cell-wide channel and a dry floodplain."""
    rows, cols = np.indices((ny, nx))
    offset = np.abs(rows - (ny - 1) / 2.0)
    river = offset < 2.0
    bed = -grade * spacing * cols + np.where(river, 0.0, 1.0 + 0.003 * offset)
    depth = np.where(river, 0.45, 0.0)
    velocity = 0.45 ** (2.0 / 3.0) * np.sqrt(grade) / 0.035
    # Omit all method and scheduling choices for the public default control.
    if mode is not None:
        options.update(solver_method="hancock", execution_mode=mode)
    if maximum_dt is not None:
        options["explicit_maximum_dt"] = maximum_dt
    if timestep_predictor != "legacy":
        options["timestep_predictor"] = timestep_predictor
    solver = create_overland_solver(
        nx=nx, ny=ny, dx=spacing, dy=spacing, device=device,
        active_mask=np.ones_like(river), bed_elevation=bed, manning_n=np.where(river, 0.035, 0.06)*roughness_scale,
        **options,
    )
    solver.set_water_depth(depth=depth)
    solver.set_momentum(hu=depth * velocity, hv=0.0)
    # A reservoir on the west end sustains inflow. Its discharge is solved.
    bx = np.zeros((ny, nx + 1), dtype=np.int32)
    bx[river[:, 0], 0] = 3
    bx[river[:, -1], -1] = 2
    level = np.zeros_like(bx, dtype=float)
    level[river[:, 0], 0] = 0.50
    solver.set_boundary_type_qx(boundary_type=bx)
    solver.set_boundary_stage_qx(stage=level)
    solver.set_source_rates(infil=np.where(river, 0.0, LOSS_MM_H / 3.6e6))
    times, rates = rainfall(period_s=period_s)
    solver.set_rainfall_hyetograph(times_s=times, rates_m_s=rates)
    return solver, river


def fingerprint(solver):
    state = solver.capture_state()
    fields = state["arrays"]
    fields["control"] = state["control"]
    fields["fallback"] = solver.predictor_fallback_cells()
    return {key: sha256(values.tobytes()).hexdigest() for key, values in fields.items()}


def compare(*, nx=256, ny=128, period_s=120.0, device="cpu", use_cuda_graph=None,
            timestep_predictor="legacy"):
    # Separate dry, rainfall and recovery intervals. Read diagnostics only
    # at the reporting times, outside the synchronised solver clock.
    intervals = []
    for pulse, phase in enumerate(("film", "wet", "film"), start=1):
        intervals.append((pulse * period_s - 30.0, "base" if pulse == 1 else "recovery"))
        intervals.append((pulse * period_s, phase))
    intervals.append(((len(PEAKS_MM_H) + 1) * period_s, "recovery"))
    reference = {}
    times, rates = rainfall(period_s=period_s)
    expected_rain = np.trapezoid(rates, times) * nx * ny * CELL_SIZE ** 2
    for mode in ("dense", "tiles", "hybrid"):
        solver, river = channel(nx=nx, ny=ny, mode=mode, device=device, period_s=period_s,
                                timestep_predictor=timestep_predictor)
        # Warm up and restore in place to retain captured device pointers.
        initial = solver.capture_state()
        warm = solver.run_device_loop(duration=1.0, use_cuda_graph=use_cuda_graph)
        for name, values in initial["arrays"].items():
            solver._fields[name].assign(values)
        solver.time, solver.steps = initial["time"], initial["steps"]
        solver.ctrl.assign(initial["control"])
        if solver._tiles is not None:
            solver._tiles.previous.fill_(1)
        del initial
        wp.synchronize_device(device)
        print(f"{mode} {nx}x{ny} {device} graph={warm['cuda_graph']} predictor={timestep_predictor} "
              f"compile={warm['compilation_seconds']:.3f}s capture={warm['graph_capture_seconds']:.3f}s")
        total = 0.0
        previous_inflow = 0.0
        for end, phase in intervals:
            stats = solver.run_device_loop(duration=end - solver.time, use_cuda_graph=use_cuda_graph)
            if stats["graph_capture_seconds"] != 0.0:
                raise RuntimeError("Unexpected graph recapture")
            total += stats["loop_seconds"]
            result = fingerprint(solver)
            if mode == "dense":
                reference[end] = result
            elif result != reference[end]:
                changed = [key for key in result if result[key] != reference[end][key]]
                raise AssertionError(f"{mode} differs at {end} s in {changed}")
            budget = solver.cumulative_accounting()
            if (budget["boundary_inflow"] <= previous_inflow or budget["boundary_outflow"] <= 0.0
                    or abs(budget["residual"]) > 1.e-9 * max(1.0, solver.initial_volume)):
                raise ArithmeticError(budget)
            previous_inflow = budget["boundary_inflow"]
            floodplain = solver.get_water_depth()[~river]
            if not np.isfinite(floodplain).all() or floodplain.min() < 0.0:
                raise ArithmeticError("Invalid floodplain state")
            d = solver.execution_diagnostics()
            full = d.get("full_cells", d.get("evaluated_cells", nx * ny))
            film = d.get("film_or_dry_cells", 0)
            print(f"  {end:4.0f}s {phase:8} {stats['loop_seconds']:.4f}s "
                  f"steps={stats['steps']} retries={stats['rejected_cfl_trials']} "
                  f"plain_max={1000*floodplain.max():.5f}mm full={full} film_or_dry={film} "
                  f"dense_fallback={d.get('dense_fallback', False)}")
        if not np.isclose(budget["rain"], expected_rain, rtol=1.e-12, atol=1.e-10):
            raise ArithmeticError("Integrated rainfall does not match the prescribed hyetograph")
        print(f"{mode} {total:.4f}s, {len(result)} fields, {budget}", flush=True)
        del solver


if __name__ == "__main__":
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    compare(nx=512, ny=256, period_s=900.0, device=device)
