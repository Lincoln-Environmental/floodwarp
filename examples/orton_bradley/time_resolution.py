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


def slope_patch(directory: Path, *, reference_depths=None):
    """Resolve a sensitive 11 by 11 interior with 15 buffer cells on every side.

    reference_depths maps maximum_dt in seconds to full-model final depth.
    Use the same dry start and peak-rainfall offset as sample().
    """
    from floodwarp.inputs import read_terrain
    from gpu_execution.surface_cpu import CpuSurface

    from .run_model import load_forcing

    directory = Path(directory)
    dem = read_terrain(path=directory / "outputs/orton_bradley_dem_5m.tif", vertical_datum="NZVD2016")
    times, rates, fields = load_forcing(path=directory / "inputs/inputs_f64.bin")
    roughness = np.loadtxt(directory / "inputs/roughness.asc", skiprows=6)[::-1]
    offset = 86250.
    index = np.searchsorted(times, offset, side="right")
    rainfall = (np.r_[0., times[index:]-offset], np.r_[np.interp(offset, times, rates), rates[index:]])
    window = np.s_[304:345, 690:731]
    interior = np.s_[15:26, 15:26]
    active, cover, f0, fd, conductivity, ports = fields[:, 304:345, 690:731]
    if not active.all() or ports.any():
        raise ValueError("Expected a fully active interior patch without boundary forcing")
    bed = dem.elevation[window]
    manning = roughness[window]
    options = dict(dx=5., dy=5., bed_elevation=bed, gravity=9.80665, cfl=.4, minimum_dt=1.e-6,
                   threads=4, rainfall=rainfall, rainfall_multiplier=cover, manning_n=manning,
                   exponential_infiltration=(f0, fd, conductivity))
    cases = dict(original={}, lower_dry=dict(dry_depth=1.e-8), flat=dict(bed_elevation=bed*0.),
                 low_drag=dict(manning_n=.1*manning), high_drag=dict(manning_n=2.*manning))
    results = {}
    for name, changes in cases.items():
        rows = []
        previous = None
        for level in range(7 if name == "original" else 5):
            cap = .18/2**level
            with CpuSurface(**(options | changes), maximum_dt=cap) as solver:
                stats = [solver.run(10.) for _ in range(3)]
                h = solver.get_water_depth()[interior].copy()
            record = dict(cap=cap, peak_end=float(h.max()), minimum=float(h.min()),
                          above_mm=int((h >= .001).sum()), steps=sum(r["steps"] for r in stats),
                          residual=max(abs(r["balance_error_m3"]) for r in stats))
            if previous is not None:
                record.update(rms=float(np.sqrt(((previous-h)**2).mean())),
                              change_max=float(abs(previous-h).max()))
            if name == "original" and reference_depths is not None and cap in reference_depths:
                expected = reference_depths[cap][window][interior]
                record["max_diff_full"] = float(abs(h-expected).max())
            if not np.isfinite(h).all() or h.min() < 0. or record["residual"] >= 1.e-9:
                raise ArithmeticError("Invalid spot-check hydraulics")
            previous = h
            rows.append(record)
        results[name] = rows
    return results
