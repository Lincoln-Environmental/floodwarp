"""Compare the two Hancock schedules on one device with an identical warm start."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import create_model
from validation.fv2_cost import reset


def build(*, case, device, compact_step):
    options = dict(device=device, compact_step=compact_step, solver_method="hancock")
    if case in ("stoker", "dry_patch"):
        # Same FP64 setup as hancock_long_storm_review/fusion.json.
        x = np.broadcast_to(np.arange(1024) + 0.5 - 512, (640, 1024))
        depth = np.where(x < 0.0, 2.0, 0.4)
        if case == "dry_patch":
            depth = np.where(np.abs(x) < 32.0, 0.45, 0.0)
        terrain = terrain_from_array(elevation=np.zeros(x.shape), dx=1.0, dy=1.0,
                                     row_order="south_to_north", vertical_datum="local")
        model = create_model(terrain=terrain, initial_depth=depth, manning_n=1e-7, gravity=9.80665,
                             manning_precision="fp64", explicit_minimum_dt=1e-8,
                             explicit_maximum_dt=1.0 / 32.0, **options)
        return model.solver, 2.0
    if case == "orton":
        root = Path(__file__).resolve().parents[1] / "examples" / "purau"
        bed = np.load(root / "native_terrain.npy").astype(float)
        mask = np.repeat(np.repeat(np.load(root / "active.npy"), 5, axis=0), 5, axis=1)
        terrain = terrain_from_array(elevation=bed, active=mask, dx=1.0, dy=1.0,
                                     row_order="south_to_north", vertical_datum="NZVD2016")
        bx, by = boundary_faces(terrain=terrain)
        by[1:][mask & ~np.pad(mask[1:], ((0, 1), (0, 0)))] = 2
        series = np.loadtxt(root / "rainfall.csv", delimiter=",", skiprows=1)
        model = create_model(terrain=terrain, boundary_qx=bx, boundary_qy=by, manning_n=0.035,
                             rainfall_series=tuple(series.T), explicit_maximum_dt=0.5, **options)
        return model.solver, 120.0
    if case != "wet":
        raise ValueError(f"Unknown case {case}")
    y, x = np.indices((288, 360))
    bed = 20 - 0.002*x + 0.03*np.cos(y/8.0) + 0.012*np.sin(x/7.0)
    terrain = terrain_from_array(elevation=bed, dx=5.0, dy=5.0, row_order="south_to_north",
                                 vertical_datum="local")
    bx, by = boundary_faces(terrain=terrain)
    bx[:, -1] = 2
    depth = 0.15 + 0.05*np.sin(x/23.0) + 0.05*np.cos(y/17.0)
    model = create_model(terrain=terrain, initial_depth=depth, manning_n=0.035, rainfall=1e-5,
                         infiltration=2e-6, boundary_qx=bx, boundary_qy=by,
                         explicit_maximum_dt=0.5, **options)
    model.solver.set_momentum(hu=depth*(0.1 + 0.03*np.cos(y/5.0)), hv=depth*0.02*np.sin(x/6.0))
    return model.solver, 24.0


def measure(*, case, mode, device, compact_step, use_cuda_graph):
    solver, duration = build(case=case, device=device, compact_step=compact_step)
    solver.configure_execution(mode=mode)
    initial = solver.capture_state()
    warm = solver.run_device_loop(duration=solver.maximum_dt, use_cuda_graph=use_cuda_graph)
    # Restore array contents in place so captured pointers remain valid.
    reset(solver=solver, state=initial)
    if solver._tiles is not None:
        solver._tiles.previous.fill_(1)
    del initial
    wp.synchronize_device(device)
    start = perf_counter()
    stats = solver.run_device_loop(duration=duration, use_cuda_graph=use_cuda_graph)
    wp.synchronize_device(device)
    elapsed = perf_counter() - start
    if stats["graph_capture_seconds"] != 0.0:
        raise RuntimeError("Unexpected graph recapture during timing")
    state = solver.capture_state()
    fields = state["arrays"]
    fields["control"] = state["control"]
    fields["fallback"] = solver.predictor_fallback_cells()
    hashes = {key: sha256(values.tobytes()).hexdigest() for key, values in fields.items()}
    budget = solver.cumulative_accounting()
    if not np.isfinite(fields["q"]).all() or fields["q"][:, 0].min() < 0:
        raise ArithmeticError("Invalid conservative state")
    if abs(budget["residual"]) > 1e-9 * max(1.0, solver.initial_volume + budget["rain"]):
        raise ArithmeticError(f"Water balance failed {budget}")
    print(f"{case} {mode} compact={compact_step} graph={stats['cuda_graph']} "
          f"cells={solver.q.size} steps={stats['steps']} retries={stats['rejected_cfl_trials']} "
          f"warmup_compile={warm['compilation_seconds']:.4f}s capture={warm['graph_capture_seconds']:.4f}s "
          f"measured={elapsed:.6f}s balance={budget['residual']:.3g}m³", flush=True)
    return elapsed, hashes


def compare(*, case, mode, device, use_cuda_graph=None):
    args = dict(case=case, mode=mode, device=device, use_cuda_graph=use_cuda_graph)
    before, expected = measure(compact_step=False, **args)
    after, result = measure(compact_step=True, **args)
    changed = [key for key in expected if expected[key] != result[key]]
    if changed:
        raise AssertionError(f"{case} changed {changed}")
    print(f"Matched {len(result)} arrays, speedup {before / after:.3f}x, q sha256 {result['q']}", flush=True)


if __name__ == "__main__":
    device = "cuda:0"
    for case, mode in (("wet", "dense"), ("orton", "dense"), ("stoker", "dense"),
                       ("dry_patch", "dense"), ("dry_patch", "tiles")):
        compare(case=case, mode=mode, device=device, use_cuda_graph=True)
