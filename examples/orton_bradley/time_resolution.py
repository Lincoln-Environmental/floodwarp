"""Compare hydraulic time resolution on the dry-start 30 s peak-rainfall window."""
from pathlib import Path
from time import perf_counter

import numpy as np

from floodwarp.model import advance, diagnostics
from .run_model import build_model


def sample(directory: Path, *, device, maximum_dt=1., predictor="legacy",
           implicit_gravity=False, local_switching=None):
    """Run a single case and retain the state for matched scoring in memory."""
    start = perf_counter()
    model = build_model(
        directory=directory, method="hancock", device=device, maximum_dt=maximum_dt,
        rainfall_start_s=86250., timestep_predictor=predictor,
        implicit_gravity=implicit_gravity, local_switching=local_switching,
    )
    solver = model.solver
    direct = device in ("vulkan:0", "rust:cpu")
    ready = perf_counter()
    report = dict(device=device, cap_s=maximum_dt, predictor=predictor, construction_s=ready-start,
                  implicit_gravity=implicit_gravity, local_switching=local_switching, intervals=[])
    try:
        if direct:
            report["worker"] = dict(solver.prepare())
        report["preparation_s"] = perf_counter()-ready
        for end in (10., 20., 30.):
            interval = advance(model=model, end_time=end)
            interval["residual_m3"] = diagnostics(model=model)["residual_m3"]
            report["intervals"].append(interval)
        read = perf_counter()
        faces = solver.get_cumulative_face_volumes()["qy"]
        ports = solver._fields["types_y"].numpy().reshape(faces.shape) == 3
        if ports.sum() != 212 or model.terrain.active.sum() != 559985:
            raise ValueError("Expected the complete 5 m Orton Bradley inputs")
        fields = dict(h=solver.get_water_depth(), peak=solver.get_max_water_depth(),
                      coast=faces[ports].copy(), active=model.terrain.active.copy())
        report.update(read_s=perf_counter()-read, wall_s=perf_counter()-start)
        return fields, report
    finally:
        if direct:
            solver.close()


def score(fields, reference):
    """Use an identical active mask and separate film and 1 mm classifications."""
    active = fields["active"]
    np.testing.assert_array_equal(active, reference["active"])
    h = fields["h"][active]
    target = reference["h"][active]
    peak = fields["peak"][active]
    return dict(
        peak_m=float(peak.max()), coastal_volume_m3=float(fields["coast"].sum()),
        rms_depth_m=float(np.sqrt(np.mean((h-target)**2))),
        maximum_depth_difference_m=float(np.max(np.abs(h-target))),
        maximum_peak_difference_m=float(np.max(np.abs(peak-reference["peak"][active]))),
        wet_cells=int((h > .0001).sum()),
        wet_class_changes=int(np.count_nonzero((h > .0001) != (target > .0001))),
        end_above_mm=int((h >= .001).sum()), peak_above_mm=int((peak >= .001).sum()),
        mm_class_changes=int(np.count_nonzero((h >= .001) != (target >= .001))),
    )
