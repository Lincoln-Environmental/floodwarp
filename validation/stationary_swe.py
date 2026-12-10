"""Reproducible stationary hydraulic benchmarks and independent Hancock update probes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from floodwarp.fv2_solver import HancockSolver
from floodwarp.stationary import StationarySWE
from validation.fv2_flow_truth import bump_cell_averages


@dataclass
class Case:
    name: str
    dx: float
    bed: np.ndarray
    active: np.ndarray
    roughness: float
    source: np.ndarray
    capacity: np.ndarray
    initial: np.ndarray
    fixed: np.ndarray
    bx: np.ndarray
    by: np.ndarray
    exact: np.ndarray | None
    regions: np.ndarray


def benchmark(*, name, count, start):
    oblique = name == "oblique"
    ny = (
        max(12, count // 2)
        if oblique
        else (7 if name in ("spill", "lake", "dry_network", "junction", "spillway") else 3)
    )
    nx = count + 6
    y, x = np.indices((ny, nx))
    dx = 160.0 / count if name in ("subcritical", "supercritical", "jump") else 24.0 / count
    xx = (x - 2.5) * dx
    yy = (y + 0.5) * dx
    active = np.ones_like(x, dtype=bool)
    fixed = (x < 3) | (x >= nx - 3)
    bx = np.zeros((ny, nx + 1), dtype=np.int32)
    by = np.zeros((ny + 1, nx), dtype=np.int32)
    source, capacity = np.zeros_like(xx), np.zeros_like(xx)
    exact = np.zeros((*x.shape, 3))
    regions = np.zeros_like(x)
    roughness = 0.025
    if name in ("subcritical", "supercritical", "jump"):
        regime = "transcritical_jump" if name == "jump" else name
        z, h = bump_cell_averages(
            centres=xx[0] - 80.0,
            dx=dx,
            regime=regime,
            height=0.4,
            half_width=60.0,
            discharge=1.5,
            gravity=9.81,
            jump=22.5,
            quadrature=8,
        )
        bed = np.broadcast_to(z, x.shape).copy()
        exact[..., 0] = h
        exact[..., 1] = 1.5
        roughness = 0.0
    elif name in ("manning", "rain", "opposing", "oblique"):
        angle = 0.43 if oblique else 0.0
        if oblique:
            fixed |= (y < 3) | (y >= ny - 3)
        along = xx * np.cos(angle) + yy * np.sin(angle)
        h = 0.29
        source[:] = 0.0 if name == "manning" else 0.0014
        capacity[:] = 0.001 if name in ("opposing", "oblique") else 0.0
        q0 = 0.18
        net = source - capacity
        discharge = q0 + net * along
        # Steady conservative momentum along a streamline at constant depth.
        # An infiltrating parcel carries its local horizontal momentum.
        bed = -(2 * source - capacity) * (q0 * along + 0.5 * net * along**2) / (9.81 * h * h)
        bed -= (
            roughness**2
            * (q0 * q0 * along + q0 * net * along**2 + net**2 * along**3 / 3.0)
            / h ** (10.0 / 3.0)
        )
        exact[..., 0] = h
        exact[..., 1] = discharge * np.cos(angle)
        exact[..., 2] = discharge * np.sin(angle)
    elif name == "lake":
        fixed[:] = False
        bed = 0.23 * np.cos(xx / 2.0) + 0.045 * np.sin(yy + 0.1 * xx)
        exact[..., 0] = np.maximum(0.13 - bed, 0.0)
    elif name in ("junction", "spillway"):
        fixed[:] = False
        outlet_y = ny // 2
        active[:] = False
        active[outlet_y, :] = True
        bx[outlet_y, -1] = 2
        bed = 0.012 * (xx.max() - xx)
        if name == "junction":
            # Two tributaries feed a trunk through a shared junction. Their
            # impermeable banks are represented by the active grid boundary.
            meet = nx // 2
            active[[1, -2], : meet + 1] = True
            active[1:-1, meet] = True
            active[outlet_y, :meet] = False
            bed += 0.018 * np.abs(y - outlet_y) * dx
            source[[1, -2], :meet] = 0.00025
            regions[1, :meet] = 1
            regions[-2, :meet] = 2
        else:
            bed += 0.18 * np.exp(-(((xx - 11.0) / 1.3) ** 2))
            source[outlet_y, xx[outlet_y] < 7.0] = 0.00025
            regions[outlet_y, xx[outlet_y] < 11.0] = 1
            active[-1, :] = True
            bed[-1] = 0.1 + 0.002 * (xx[-1] - 11.0) ** 2
            regions[-1] = 2
        exact = None
    elif name in ("dry_network", "spill"):
        fixed[:] = False
        outlet_y = ny // 2
        bed = 0.015 * (xx.max() - xx) + 0.014 * (y - outlet_y) ** 2
        source[1:-1, 1 : nx // 2] = 0.00025
        bx[outlet_y, -1] = 2
        if name == "spill":
            # A ridge lies across the valley and contains a lower saddle.
            bed += 0.18 * np.exp(-(((xx - 11.0) / 1.3) ** 2))
            active[-2] = False
            source[-2:] = 0.0
            bed[-1] = 0.1 + 0.002 * (xx[-1] - 11.0) ** 2
            regions[xx < 11.0] = 1
            regions[-1] = 2
        exact = None
    else:
        raise ValueError(f"unknown stationary case {name}")
    if exact is None:
        q = np.zeros((*x.shape, 3))
        if name in ("spill", "spillway"):
            q[-1, :, 0] = np.maximum(0.0, 0.15 - bed[-1])
        if start == "developed":
            # Locally uniform Manning depth is an initial guess only.
            unit = source.cumsum(axis=1) * dx
            q[:-2, :, 0] = (roughness * unit[:-2] / np.sqrt(0.015)) ** 0.6
            q[:-2, :, 1] = unit[:-2]
            q[~active] = 0.0
    else:
        q = exact.copy()
        if start == "dry":
            q[~fixed] = 0.0
        elif start == "perturbed":
            phase = 0.6 * x if name in ("jump", "subcritical", "supercritical") else 0.6 * x + 0.4 * y
            q[..., 0][~fixed] *= (1.0 + 0.12 * np.sin(phase))[~fixed]
            q[..., 1:][~fixed] *= 0.6
            if name == "lake":
                # Each isolated pool has its own conserved initial volume.
                from scipy.ndimage import label

                groups, number = label(exact[..., 0] > 0.0)
                for pool in range(1, number + 1):
                    m = groups == pool
                    q[..., 0][m] *= exact[..., 0][m].sum() / q[..., 0][m].sum()
    return Case(name, dx, bed, active, roughness, source, capacity, q, fixed, bx, by, exact, regions)


def build(*, case, device, order, limiter=None):
    options = {} if limiter is None else {"limiter": limiter}
    s = HancockSolver(
        ny=case.bed.shape[0],
        nx=case.bed.shape[1],
        dx=case.dx,
        dy=case.dx,
        bed_elevation=case.bed,
        manning_n=case.roughness,
        active_mask=case.active,
        device=device,
        wet_dry_formulation="continuous",
        routed_contact_infiltration=True,
        spatial_order=order,
        **options,
    )
    s.set_boundary_type_qx(boundary_type=case.bx)
    s.set_boundary_type_qy(boundary_type=case.by)
    s.set_source_rates(rain=case.source, infil=case.capacity)
    return StationarySWE(
        surface=s, order=order, source=case.source, infiltration=case.capacity, prescribed=case.fixed
    )


def transient_check(*, op, state, duration=None):
    """Use a complete restore for every dt, then independently audit the shared-face ledger."""
    s = op.surface
    if s.spatial_order != op.order:
        raise ValueError("production hold must use the same reconstruction as the stationary operator")
    original = s.capture_state()
    try:
        return _measure_transient(op=op, state=state, duration=duration)
    finally:
        s.restore_state(state=original, reuse_graph_if_compatible=True)


def _measure_transient(*, op, state, duration):
    s = op.surface
    s.set_water_depth(depth=state[..., 0])
    s.set_momentum(hu=state[..., 1], hv=state[..., 2])
    saved = s.capture_state()
    rate = op.r.numpy().reshape(state.shape)
    h = state[..., 0]
    wet = h > s.dry_depth
    speed = np.sqrt(s.gravity * np.maximum(h, s.dry_depth))
    speed += np.divide(np.linalg.norm(state[..., 1:], axis=2), h, out=np.zeros_like(h), where=wet)
    wave_time = min(s.dx, s.dy) / speed[op.domain].max()
    tests = []
    for cap in np.array([0.04, 0.004, 0.0004]) * wave_time:
        s.restore_state(state=saved, reuse_graph_if_compatible=True)
        dt = s.step(fixed_dt=cap)
        change = (s.get_conservative_state() - state) / dt
        defect = (change + rate)[op.domain]
        tests.append(
            dict(
                dt_s=dt,
                rms_by_component=np.sqrt(np.mean(defect**2, axis=0)).tolist(),
                max_by_component=np.max(abs(defect), axis=0).tolist(),
            )
        )
    s.restore_state(state=saved, reuse_graph_if_compatible=True)
    seconds = wave_time if duration is None else duration
    started = perf_counter()
    if not op.prescribed.any():
        s.run_device_loop(duration=seconds, use_cuda_graph=s.device.is_cuda)
    while s.time < seconds:
        s.step(remaining_time=seconds - s.time)
        if op.prescribed.any():
            field = s.get_conservative_state()
            field[op.prescribed] = state[op.prescribed]
            s.q.assign(np.ascontiguousarray(field.reshape(-1, 3)))
    final = s.get_conservative_state()
    delta = final[op.domain] - state[op.domain]
    volumes = s.get_cumulative_face_volumes()
    net = (np.diff(volumes["qx"], axis=1) + np.diff(volumes["qy"], axis=0))[op.domain].sum()
    area = s.dx * s.dy
    source = s._fields["rain_sum"].numpy().reshape(op.shape)[op.domain].sum() * area
    sink = s._fields["soil"].numpy().reshape(op.shape)[op.domain].sum() * area
    entry = op.diagnostics()["global_balance"]
    return dict(
        dt_probes=tests,
        hold_s=s.time,
        steps=s.steps,
        wall_s=perf_counter() - started,
        drift_rms=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
        drift_max=np.max(abs(delta), axis=0).tolist(),
        initial_boundary_net_m3_s=entry["export_m3_s"] - entry["inflow_m3_s"],
        mean_boundary_net_m3_s=float(net / s.time),
        independent_defect_m3=float(area * delta[:, 0].sum() + net + sink - source),
    )


def run_case(*, name, count, start, device, order, iterations, tolerance, seconds, output, nested=False):
    c = benchmark(name=name, count=count, start=start)
    before = perf_counter()
    op = build(case=c, device=device, order=order)
    built = perf_counter() - before
    result = op.solve(
        q=c.initial,
        tolerance=tolerance,
        max_iterations=iterations,
        wall_limit_s=seconds,
        regions=c.regions,
        reconstruction_continuation=nested,
    )
    row = dict(
        case=name,
        count=count,
        shape=list(c.bed.shape),
        start=start,
        device=device,
        order=order,
        dx_m=c.dx,
        reconstruction_continuation=nested,
        tolerance_m_s=tolerance,
        converged=result.converged,
        reason=result.reason,
        build_s=built,
        solve_s=result.wall_s,
        iterations=len(result.history),
        diagnostics=result.diagnostics,
        history=result.history,
    )
    if c.exact is not None:
        error = (result.state - c.exact)[op.domain]
        row["analytical_l1"] = np.mean(abs(error), axis=0).tolist()
        row["analytical_max"] = np.max(abs(error), axis=0).tolist()
    if result.converged:
        row["production"] = transient_check(op=op, state=result.state)
    output.mkdir(exist_ok=True, parents=True)
    label = f"{name}-{count}-{order}-{device.replace(':', '')}-{start}"
    if nested:
        label += "-nested"
    np.savez_compressed(
        output / (label + ".npz"),
        q=result.state,
        continuity_momentum=op.r.numpy().reshape(result.state.shape),
        film_force=op.film.numpy().reshape(*op.shape, 2),
    )
    (output / (label + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(
        label,
        result.reason,
        len(result.history),
        round(result.wall_s, 3),
        result.diagnostics["continuity_max_m_s"],
        result.diagnostics["scaled_momentum_max_m_s"],
        result.diagnostics["scaled_film_max_m_s"],
        row.get("analytical_l1"),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["manning"])
    parser.add_argument("--order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--start", choices=["dry", "perturbed", "exact", "developed"], default="perturbed")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=70)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--tolerance", type=float, default=1.0e-7)
    parser.add_argument(
        "--nested",
        action="store_true",
        help="Continue from piecewise constant traces to full MUSCL within the total budget",
    )
    args = parser.parse_args()
    for case_name in args.cases:
        run_case(
            name=case_name,
            count=args.count,
            start=args.start,
            device=args.device,
            order=args.order,
            iterations=args.iterations,
            tolerance=args.tolerance,
            seconds=args.seconds,
            output=args.output,
            nested=args.nested,
        )
