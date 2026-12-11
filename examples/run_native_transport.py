"""Run the installed native solute, marker, random-walk and sediment APIs.

Each demonstration owns a separate hydraulic instance. An advance call takes
one hydraulic step and one transport step together. Run from any directory:

    python /path/to/run_native_transport.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

import floodwarp
from floodwarp import FullSWESolver


def _flow(device):
    solver = FullSWESolver(
        nx=6,
        ny=1,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((1, 6), dtype=bool),
        maximum_dt=0.05,
        device=device,
    )
    solver.set_water_depth(depth=0.5)
    solver.set_momentum(hu=0.1, hv=0.0)
    boundary = np.zeros((1, 7), dtype=np.int32)
    boundary[:, (0, -1)] = 3
    solver.set_boundary_type_qx(boundary_type=boundary)
    solver.set_boundary_stage_qx(stage=np.full((1, 7), 0.5))
    return solver


def run(*, backend="warp", device="cpu", steps=10):
    """Return independent native demonstration budgets and marker positions.

    :param backend: Transport backend, numpy or warp.
    :param device: Native Warp hydraulic device.
    :param steps: Positive number of accepted hydraulic steps in each example.
    """
    if int(steps) != steps or steps < 1:
        raise ValueError("steps must be a positive integer.")
    solute_flow = _flow(device)
    solute = solute_flow.create_solute_transport(2.0, backend=backend)
    solute_flow.set_source_rates(rain=0.002, infil=0.001)
    for _ in range(steps):
        solute_report = solute_flow.advance_transport(
            solute,
            fixed_dt=0.05,
            dispersion=0.01,
            injection_concentration=2.0,
            inflow_concentrations={"xmin": 2.0, "xmax": 2.0},
        )
    np.testing.assert_allclose(solute.snapshot()["concentration"], 2.0, atol=1.0e-10)

    marker_flow = _flow(device)
    markers = marker_flow.create_particle_tracker(
        [[0.5, 0.5], [2.5, 0.5]], backend=backend
    )
    for _ in range(steps):
        marker_flow.advance_particles(markers, fixed_dt=0.05)

    random_flow = _flow(device)
    walk = random_flow.create_random_walk(
        [[0.5, 0.5], [2.5, 0.5]],
        [0.25, 0.75],
        backend=backend,
        seed=2026,
    )
    for _ in range(steps):
        random_report = random_flow.advance_random_walk(
            walk,
            fixed_dt=0.05,
            dispersion=0.01,
            inflow_concentrations={"xmin": 0.0, "xmax": 0.0},
        )

    sediment_flow = _flow(device)
    sediment = sediment_flow.create_sediment_transport(
        0.1,
        bed_inventory=0.2,
        settling_velocity=0.001,
        erosion_coefficient=0.0001,
        critical_shear_stress=0.1,
        backend=backend,
    )
    for _ in range(steps):
        sediment_report = sediment_flow.advance_sediment(
            sediment,
            fixed_dt=0.05,
            bed_shear_stress=0.15,
            inflow_concentrations={"xmin": 0.1, "xmax": 0.1},
        )

    return {
        "backend": backend,
        "hydraulic_device": str(solute_flow.device),
        "time": solute_flow.time,
        "solute": asdict(solute_report.transport.budget),
        "marker_positions": markers.snapshot().positions.tolist(),
        "random_walk": asdict(random_report.transport.budget),
        "sediment": asdict(sediment_report.transport.budget),
        "bed_mass": float(np.sum(sediment.snapshot()["bed_mass"])),
    }


def _verify_native_imports():
    package_root = Path(floodwarp.__file__).resolve().parent
    for name in sys.modules:
        assert name != "gpu_solvers" and not name.startswith("gpu_solvers."), name
    for name in ("transport", "particles", "random_walk", "sediment"):
        module = sys.modules["floodwarp." + name]
        assert package_root in Path(module.__file__).resolve().parents


if __name__ == "__main__":
    result = run(backend="warp", device="cpu", steps=10)
    _verify_native_imports()
    print(json.dumps(result, indent=2))
