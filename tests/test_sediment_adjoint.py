"""Full accepted mass and diagnostic tests across smooth finite-bed regimes."""

import numpy as np
from floodwarp.sediment import SedimentTransportSolver
from floodwarp.transport import FlowInterval, StructuredGrid3D
from floodwarp.transport_adjoint import SedimentStep


def system(method, eps=0.0):
    grid = StructuredGrid3D(6, 1, 1)
    shape = grid.shape
    dt = 0.08
    rng = np.random.default_rng(548)
    directions = {
        k: rng.normal(size=shape) * 0.1
        for k in (
            "bed_mass",
            "mass",
            "water",
            "settling_volume_rate",
            "bed_shear",
            "erosion_coefficient",
            "critical_shear_stress",
        )
    }
    directions["candidate_water"] = directions["water"]
    directions["settling_volume_rate"][..., 1] = 0.0
    water = 0.6 + eps * directions["water"]
    packet = FlowInterval(
        0.0,
        dt,
        water,
        water,
        np.ones((1, 1, 7)) * 0.02,
        np.zeros((1, 2, 6)),
        np.zeros((2, 1, 6)),
        inflow_concentrations={"xmin": 0.5},
    )
    velocity = np.array([0.2, 0.0, 0.3, 0.2, 0.00001, 0.4]) + eps * directions["settling_volume_rate"]
    solver = SedimentTransportSolver(
        grid,
        backend="warp",
        settling_velocity=velocity,
        method=method,
        advection="upwind",
        linear_relative_tolerance=1e-13,
        linear_absolute_tolerance=1e-14,
        erosion_coefficient=0.7 + eps * directions["erosion_coefficient"],
        critical_shear_stress=1.0 + eps * directions["critical_shear_stress"],
    )
    shear = np.array([0.2, 1.8, 2.3, 2.2, 1.8, 1.3]) + eps * directions["bed_shear"]
    inventory = np.array([0.3, 0.35, 0.005, 0.05, 0.35, 0.3]) + eps * directions["bed_mass"]
    c = (rng.uniform(0.1, 0.5, size=shape) + eps * directions["mass"]) / water
    solver.reset(c, water_volume=water, bed_inventory=inventory)
    if eps:
        solver.advance(packet, bed_shear_stress=shear)
        return solver.snapshot()
    op = SedimentStep.from_interval(solver, packet, bed_shear_stress=shear)
    assert solver.current_time == 0.0
    np.testing.assert_array_equal(solver.backend.bed_shear.numpy(), 0.0)
    for key in ("bed_mass", "settling_volume_rate"):
        directions[key] *= solver.area.reshape(shape)
    return op, directions


def test_exchange_and_transport():
    method = 'backward_euler'
    op, directions = system(method)
    assert np.count_nonzero(op.values["bed_mass"].numpy() == 0.0) == 2
    rng = np.random.default_rng(12)
    weights = {k: rng.normal(size=v.shape) for k, v in op.outputs.items()}
    gradient = op.vjp(weights)
    tangent = op.jvp(directions)
    np.testing.assert_allclose(
        sum(v.numpy() @ weights[k] for k, v in tangent.items()),
        sum(np.ravel(d) @ gradient[k].numpy() for k, d in directions.items()),
        atol=2e-13,
    )
    names = {
        "mass": "solute_mass",
        "bed_mass": "bed_mass",
        "concentration": "concentration",
        "erosion": "eroded_mass",
        "deposition": "deposited_mass",
    }
    for h in (1e-5, 1e-6):
        plus, minus = system(method, h), system(method, -h)
        for key, field in names.items():
            reference = (plus[field] - minus[field]).ravel() / (2 * h)
            np.testing.assert_allclose(tangent[key].numpy(), reference, atol=2e-9, rtol=5e-7)
