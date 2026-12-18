"""One hour of lifting between isolated 40 m square basins."""
import argparse
import math

import numpy as np

from floodwarp.solver_factory import create_overland_solver


def run(*, device="cpu", method="fv1_hancock", maximum_step_s=5.):
    # Two independent pairs. Inactive cells prevent overland flow between them.
    stations = [
        dict(type="pump", id="curve", inlet_row=0, inlet_col=0, outlet_row=0, outlet_col=2,
             on_depth_m=.5, off_depth_m=.2, head_flow_curve=[[0., .375], [3., 0.]]),
        dict(type="screw_pump", id="screw", inlet_row=0, inlet_col=4, outlet_row=0, outlet_col=6,
             on_depth_m=.5, off_depth_m=.2, displacement_m3_rev=.8, speed_rpm=30.,
             volumetric_efficiency=.8, full_depth_m=1., max_head_m=4.),
    ]
    s = create_overland_solver(solver_method=method, device=device, ny=1, nx=7, dx=40., dy=40.,
        bed_elevation=[[0., 0., 2., 0., 0., 0., 2.]], active_mask=np.array([[1, 0, 1, 0, 1, 0, 1]], bool),
        structures=stations, explicit_minimum_dt=0., explicit_maximum_dt=maximum_step_s)
    s.set_water_depth(depth=[[1., 0., 0., 0., 1., 0., 0.]])
    s.run_device_loop(duration=3600.)
    # Initial flows are 250 and 320 L/s. Head rises by V/800 metres.
    # For the screw, the depth available to fill buckets falls by V/1600.
    expected = {"curve": -1600.*math.expm1(-3600./6400.), "screw": -1280.*math.expm1(-3600./4000.)}
    volumes = {r["id"]: r["net_volume_m3"] for r in s.get_structure_diagnostics()}
    for name, reference in expected.items():
        if abs(volumes[name]-reference) > 1.e-6:
            raise ArithmeticError(f"{name} differs from its analytical volume by over 0.001 L")
    residual = s.cumulative_accounting()["residual"]
    if abs(residual) > 1.e-6:
        raise ArithmeticError("Water imbalance exceeds 0.001 L")
    return dict(method=method, steps=s.steps, transferred_m3=volumes, residual_m3=residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("fv1", "fv1_hancock"), default="fv1_hancock")
    parser.add_argument("--maximum-step-s", type=float, default=5.)
    print(run(**vars(parser.parse_args())))
