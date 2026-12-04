"""Fresh-process complete FV1 cost and exact closed-reservoir source errors."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import warp as wp

from floodwarp.full_swe_solver import FullSWESolver


def measure(*, settings, enabled, demand, output):
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    shape = settings['shape']
    solver = FullSWESolver(ny=shape[0], nx=shape[1], dx=settings['width_m'], dy=settings['width_m'],
        bed_elevation=0., manning_n=0., active_mask=np.ones(shape=shape, dtype=bool),
        maximum_dt=settings['maximum_dt_s'], device=settings['device'], surface_evaporation=enabled)
    solver.set_water_depth(depth=settings['initial_depth_m'])
    if enabled:
        solver.set_evaporation_rate(rate_m_s=demand)
    wp.synchronize_device(device=solver.device)
    began = perf_counter()
    report = solver.run_device_loop(duration=settings['duration_s'])
    wp.synchronize_device(device=solver.device)
    solve = perf_counter()-began
    end = perf_counter()-started
    expected = max(settings['initial_depth_m']-demand*settings['duration_s'], 0.)
    error = solver.get_water_depth()-expected
    account = solver.cumulative_accounting()
    paths = [Path(__file__), Path('src/floodwarp/full_swe_solver.py'), Path('src/floodwarp/fv1_evaporation.py')]
    record = dict(settings=settings, enabled=enabled, demand_m_s=demand,
        maximum_depth_error_m=float(np.max(np.abs(error))), depth_rmse_m=float(np.sqrt(np.mean(error**2))),
        analytical_loss_m3=(settings['initial_depth_m']-expected)*np.prod(shape)*settings['width_m']**2,
        account=account, report=report, solve_wall_s=solve, setup_and_solve_wall_s=end,
        cuda_allocator_peak_bytes=wp.get_mempool_used_mem_high(device=solver.device),
        revision=subprocess.check_output(args=['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(data=json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    settings = dict(shape=(128, 128), width_m=10., maximum_dt_s=.1, duration_s=10.,
        initial_depth_m=.02, device='cuda:0')
    index = int(os.environ.get('FV1_EVAP_CASE', '0'))
    cases = [(False, 0.), (True, 0.), (True, .0001)]
    output = Path(os.environ.get('FV1_EVAP_OUTPUT', 'validation/fv1_evaporation_review'))/f'case_{index}.json'
    enabled, demand = cases[index]
    measure(settings=settings, enabled=enabled, demand=demand, output=output)
