"""Run all four installed native transport APIs on one Hancock water history.

One shared transaction advances water once, then solute, ordinary markers,
random-walk parcels and sediment from the same accepted receipt. Run from any
directory:

    python /path/to/run_native_transport.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

import floodwarp
from floodwarp.solver_factory import create_overland_solver


def _flow(device):
    solver = create_overland_solver(
        nx=6,
        ny=1,
        dx=1.0,
        dy=1.0,
        bed_elevation=0.0,
        manning_n=0.0,
        active_mask=np.ones((1, 6), dtype=bool),
        explicit_maximum_dt=0.05,
        device=device,
    )
    solver.set_water_depth(depth=0.5)
    solver.set_momentum(hu=0.1, hv=0.0)
    solver.set_source_rates(rain=0.002, infil=0.001)
    boundary = np.zeros((1, 7), dtype=np.int32)
    boundary[:, (0, -1)] = 3
    solver.set_boundary_type_qx(boundary_type=boundary)
    solver.set_boundary_stage_qx(stage=np.full((1, 7), 0.5))
    return solver


def run(*, backend="warp", device="cpu", steps=10):
    """Return shared native-water counts, transport budgets and marker positions.

    The consumers represent independent tracer or sediment inventories using
    the same changing water. Each keeps its own source concentration and
    extraction law. Ordinary markers pass through distributed sinks here;
    weighted parcels account for the actual mass extracted by infiltration.

    :param backend: Transport backend, numpy or warp.
    :param device: Native Warp hydraulic device.
    :param steps: Positive number of shared accepted hydraulic steps.
    """
    if int(steps) != steps or steps < 1:
        raise ValueError("steps must be a positive integer.")
    flow = _flow(device)
    solute = flow.create_solute_transport(2.0, backend=backend)
    markers = flow.create_particle_tracker(
        [[0.5, 0.5], [2.5, 0.5]], backend=backend, sink_policy="pass",
    )
    walk = flow.create_random_walk(
        [[0.5, 0.5], [2.5, 0.5]], [0.25, 0.75],
        backend=backend, seed=2026,
    )
    sediment = flow.create_sediment_transport(
        0.1,
        bed_inventory=0.2,
        settling_velocity=0.001,
        erosion_coefficient=0.0001,
        critical_shear_stress=0.1,
        backend=backend,
    )
    transaction = flow.create_transport_transaction(
        solute=solute, particles=markers, random_walk=walk, sediment=sediment,
    )
    for _ in range(int(steps)):
        accepted = transaction.advance(
            fixed_dt=0.05,
            solute_options={
                "dispersion": 0.01,
                "injection_concentration": 2.0,
                "inflow_concentrations": {"xmin": 2.0, "xmax": 2.0},
            },
            random_walk_options={
                "dispersion": 0.01,
                "inflow_concentrations": {"xmin": 0.0, "xmax": 0.0},
            },
            sediment_options={
                "bed_shear_stress": 0.15,
                "injection_concentration": 0.1,
                "infiltration_transmission": 0.0,
                "inflow_concentrations": {"xmin": 0.1, "xmax": 0.1},
            },
        )

    # Identical initial, source and inflow concentrations preserve C=2 despite
    # the changing native water volume. The three mass budgets are independent.
    np.testing.assert_allclose(solute.snapshot()["concentration"], 2.0, atol=1.0e-10)
    assert flow.steps == steps == len(transaction.receipts)
    assert accepted.receipt.method == "fv1_hancock"
    assert flow.time == transaction.current_time == accepted.receipt.end_time
    consumer_times = {
        "solute": solute.current_time,
        "particles": markers.time,
        "random_walk": walk.current_time,
        "sediment": sediment.current_time,
    }
    for value in consumer_times.values():
        assert value == flow.time
    for report in (accepted.solute, accepted.random_walk, accepted.sediment):
        assert abs(report.budget.mass_error) < 1.0e-12

    return {
        "backend": backend,
        "hydraulic_device": str(flow.device),
        "hydraulic_method": accepted.receipt.method,
        "hydraulic_steps": flow.steps,
        "receipt_count": len(transaction.receipts),
        "time": flow.time,
        "consumer_times": consumer_times,
        "solute": asdict(accepted.solute.budget),
        "marker_positions": markers.snapshot().positions.tolist(),
        "random_walk": asdict(accepted.random_walk.budget),
        "sediment": asdict(accepted.sediment.budget),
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
