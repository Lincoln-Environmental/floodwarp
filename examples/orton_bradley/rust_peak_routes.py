# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve the two peak locations in the full-grid 180 s clock comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from gpu_execution.surface import ReplayCFLViolation
from gpu_execution.surface_cpu import CpuSurface

from .run_model import build_model


SITES = ((271, 794), (384, 425))
RADIUS = 45
SHAPE = (1123, 843)


def square(site, radius):
    i, j = site
    return np.s_[i-radius:i+radius+1, j-radius:j+radius+1]


def sample(plan, site):
    q, peak = plan.get_state_and_peak()
    ledger = plan.get_water_ledger()
    volumes = plan.get_cumulative_face_volumes()
    vx, vy = volumes["qx"], volumes["qy"]
    i, j = site
    faces = np.array([vx[i, j], -vx[i, j+1], vy[i, j], -vy[i+1, j]])
    local = 25.*(ledger["rain_sum"][site]-ledger["soil"][site])
    residual = q[i, j, 0]*25.-local-faces.sum()
    assert abs(residual) < 1.e-7
    pools = []
    for radius in (1, 4, 12, 30):
        box = square(site, radius)
        h = q[box][..., 0]
        storage = float(25.*h.sum())
        source = float(25.*(ledger["rain_sum"][box]-ledger["soil"][box]).sum())
        pools.append(dict(radius=radius, storage_m3=storage, source_m3=source,
                          net_inward_m3=storage-source, max_h_m=float(h.max())))
    return dict(depth_m=float(q[i, j, 0]), peak_m=float(peak[site]), source_m3=float(local),
                signed_inward_m3=faces.tolist(), residual_m3=float(residual), pools=pools)


def full(state, cap):
    config = dict(state["configuration"], maximum_dt=cap, timestep_predictor="damped" if cap == 1. else "legacy")
    results = []
    schedules = []
    with CpuSurface.from_floodwarp(dict(state, configuration=config), execution_mode="dense", threads=4) as plan:
        for stop in (60, 120, 180):
            row = plan.run(60., record_clock=True)
            assert abs(row["balance_error_m3"]) < 1.e-6
            schedules.append(row["schedule"])
            results.append(dict(stop=stop, loop_s=row["solve_s"], steps=row["steps"],
                                rejected=row["rejected_cfl_trials"], sites=[sample(plan, site) for site in SITES]))
        q, peak = plan.get_state_and_peak()
        reference = [(q[square(site, 4)].copy(), peak[square(site, 4)].copy()) for site in SITES]
    print("route grid", json.dumps(dict(cap_s=cap, windows=results)), flush=True)
    return schedules, reference


def patch(state, site):
    fields = state["arrays"]
    box = square(site, RADIUS)

    def plane(key):
        return fields[key].reshape(SHAPE)[box].copy()

    i, j = site
    r = RADIUS
    tx = fields["types_x"].reshape(SHAPE[0], SHAPE[1]+1)[i-r:i+r+1, j-r:j+r+2]
    ty = fields["types_y"].reshape(SHAPE[0]+1, SHAPE[1])[i-r:i+r+2, j-r:j+r+1]
    # Closed cuts at the crop edges, preserving all original stage faces.
    options = dict(dx=5., dy=5., bed_elevation=plane("bed"), active_mask=plane("active"),
                   manning_n=plane("manning"), rain=plane("rain"), infiltration=plane("infil"),
                   rainfall=(state["rain_times"], state["rain_rates"]), rainfall_multiplier=plane("multiplier"),
                   exponential_infiltration=tuple(plane(k) for k in ("f0", "fd", "conductivity")),
                   boundary_x=tx.copy(), boundary_y=ty.copy(), gravity=9.80665, dry_depth=.0001,
                   cfl=.4, minimum_dt=.000001, fp32_power=True, threads=2)
    assert options["bed_elevation"].shape == (2*r+1, 2*r+1)
    return options


def match(options, clocks, ref):
    # Compare the cropped stencil on every original accepted step,
    # independent of the timestep proposed on the smaller domain.
    with CpuSurface(**options, maximum_dt=1.) as plan:
        try:
            for schedule in clocks:
                plan.replay_steps(schedule)
        except ReplayCFLViolation:
            return dict(accepted=False)
        q, peak = plan.get_state_and_peak()
        box = square((RADIUS, RADIUS), 4)
        return dict(accepted=True, max_state=np.max(abs(q[box]-ref[0]), axis=(0, 1)).tolist(),
                    max_peak_m=float(abs(peak[box]-ref[1]).max()))


def ablate(options, cap):
    with CpuSurface(**options, maximum_dt=cap) as plan:
        rows = [plan.run(60.) for _ in range(3)]
        info = sample(plan, (RADIUS, RADIUS))
    assert max(abs(row["balance_error_m3"]) for row in rows) < 1.e-7
    return dict(cap_s=cap, steps=sum(row["steps"] for row in rows), loop_s=sum(row["solve_s"] for row in rows),
                peak_m=info["peak_m"], end_m=info["depth_m"], faces=info["signed_inward_m3"],
                source_m3=info["source_m3"], net_9x9_m3=info["pools"][1]["net_inward_m3"])


def run(directory):
    model = build_model(directory=directory, method="hancock", device="rust:cpu",
                        rainfall_start_s=86250., timestep_predictor="damped", maximum_dt=1.)
    with model.solver as solver:
        state = solver.capture_state()
    assert state["arrays"]["active"].sum() == 559985
    experiments = {cap: full(state, cap) for cap in (1., .045)}
    for index, site in enumerate(SITES):
        options = patch(state, site)
        checks = {cap: match(options, clocks, ref[index]) for cap, (clocks, ref) in experiments.items()}
        centre = square((RADIUS, RADIUS), 2)
        bed = options["bed_elevation"]
        n = options["manning_n"]
        print("route site", json.dumps(dict(site=site, checks=checks, bed=bed[centre].tolist(),
              roughness=n[centre].tolist(), mask=options["active_mask"][centre].tolist())), flush=True)
        variants = dict(production={}, double_power=dict(fp32_power=False),
                        lower_dry=dict(dry_depth=1.e-8), minmod=dict(limiter="minmod"),
                        lighter_drag=dict(manning_n=n*.5), stronger_drag=dict(manning_n=n*2.),
                        half_relief=dict(bed_elevation=.5*bed))
        for name, change in variants.items():
            caps = (.18, .09, .045, .0225, .01125) if name == "production" else (.18, .045, .0225)
            rows = [ablate(options | change, cap) for cap in caps]
            print("route patch", json.dumps(dict(site=site, variant=name, results=rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
