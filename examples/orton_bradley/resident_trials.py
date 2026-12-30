"""Short dry-start peak forcing trial on the full published Orton Bradley grid."""

from time import perf_counter

import numpy as np

from examples.orton_bradley.run_model import build_model
from floodwarp.hydraulic_adjoint import Observation


def resident_trials(directory, *, timestep_predictor="legacy"):
    """Evaluate one matched replay and one roughness perturbation, in sequence."""
    start = perf_counter()
    model = build_model(directory=directory, method="hancock", device="vulkan:0",
                        maximum_dt=1., rainfall_start_s=86250., timestep_predictor=timestep_predictor)
    with model.solver as solver:
        construction = perf_counter() - start
        begin = perf_counter()
        settings = solver.prepare()
        setup = perf_counter() - begin
        receipt = dict(timestep_predictor=timestep_predictor, construction_s=construction, setup_s=setup,
                       device=settings["device"],
                       prepared_bytes=settings["allocated_bytes"], setup_transfers=solver.take_transfers())
        cells = np.flatnonzero(solver._fields["active"].numpy())
        gauges = cells[np.linspace(0, len(cells) - 1, 128, dtype=int)]
        coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
        rows = []
        for target in (10., 20., 30.):
            rows.extend([Observation(target, gauges), Observation(target, coast, "volume_y")])
        roughness = solver._fields["manning"].numpy().reshape(solver.ny, solver.nx).copy()
        receipt.update(active_cells=int(cells.size), coastal_faces=int(coast.size), depth_gauges=int(gauges.size))
        begin = perf_counter()
        with solver.record_trajectory(rows, checkpoint_budget=1) as track:
            receipt["reference"] = dict(track.diagnostics, wall_seconds=perf_counter() - begin,
                                        transfers=solver.take_transfers())
            predictions = track.predictions.reshape(len(rows) // 2, -1)
            receipt["reference"]["coastal_outflow_m3"] = float(predictions[-1, len(gauges):].sum())
            for name, factor in (("unchanged", 1.), ("perturbed", 1.01)):
                values = track.replay(controls={"manning": roughness * factor})
                result = dict(track.last_replay, transfers=solver.take_transfers())
                difference = (values - track.predictions).reshape(len(rows) // 2, -1)
                result["max_depth_change_m"] = float(np.max(abs(difference[:, :len(gauges)])))
                result["max_face_volume_change_m3"] = float(np.max(abs(difference[:, len(gauges):])))
                if factor == 1.:
                    np.testing.assert_allclose(values, track.predictions, atol=1.e-12, rtol=1.e-12)
                receipt[name] = result
    receipt["total_s"] = perf_counter() - start
    return receipt
