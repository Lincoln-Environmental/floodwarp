# SPDX-License-Identifier: AGPL-3.0-only
"""Check a rust_cpu --rescale record before comparing hydraulic loops."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
CLOCKS = {30: [(10, 26, 1), (20, 42, 0), (30, 42, 0)],
          180: [(60, 236, 1), (120, 254, 0), (180, 255, 0)]}
FIELDS = ("depth", "peak", "hu", "hv", "qx", "qy", "vx", "vy")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(row):
    seconds, workers = row["seconds"], row["threads"]
    windows = row["intervals"]
    clock = [(w["target"], w["steps"], w["rejected"]) for w in windows]
    require(clock == CLOCKS.get(seconds) and row["active"] == 559985, "Different clock or grid")
    require(row["matched_work"] and row["steps"] == sum(w["steps"] for w in windows)
            and row["rejected"] == 1, "Work counts disagree")
    require(0 < row["loop_s"] < float("inf") and all(0 < w["loop_s"] for w in windows)
            and isclose(sum(w["loop_s"] for w in windows), row["loop_s"]), "Invalid hydraulic timing")
    require(all(abs(w["residual"]) < 1.e-6 for w in windows), "Check the water ledger")
    if workers:
        cfg = row["settings"]
        require(row["device"] == "rust:cpu" and row["mode"] == "dense" and cfg["threads"] == workers
                and cfg["flux_scheme"] == "contact_hll" and not cfg["surface_implicit_gravity"]
                and all(w["backend"] == "rust_cpu" for w in windows), "Different solver")
    else:
        require(row["device"] == "cpu" and row["mode"] == "sparse" and row["cpu_graph"],
                "Expected the screened Warp CPU graph comparison")
    if workers != 4:
        errors = row["max_error"]
        for field in FIELDS:
            bound = 1.e-6 if field in ("depth", "peak") else 1.e-5
            require(0. <= errors[field] < bound and (not workers or errors[field] == 0.),
                    f"Check {field} against the four-thread control")


def compare(path):
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        records = json.loads(path.read_text())["results"]
    keys = [(30, 4), (30, 0), (180, 4), (180, 2), (180, 1), (180, 0)]
    require([(r["seconds"], r["threads"]) for r in records] == keys, "Expected one complete --rescale run")
    for row in records:
        check(row)
    short, base, rust, two, one, warp = records
    archive = json.loads((HERE / "damped_gtx1050.json").read_text())
    require(archive["timestep_predictor"] == "damped" and archive["maximum_dt_s"] == 1.
            and archive["rainfall_start_s"] == 86250., "Different GPU benchmark")
    gpu = archive["matched_180s"]
    require("GTX 1050" in gpu["vulkan"]["setup"]["device"] and gpu["cuda"]["cuda_graph"],
            "Expected the physical GTX 1050 comparison")
    for backend in ("vulkan", "cuda"):
        ref = gpu[backend]
        require((ref["steps"], ref["rejected_cfl_trials"]) == (745, 1)
                and isfinite(ref["loop_seconds"]) and ref["loop_seconds"] > 0., "Different GPU work")
    require(abs(rust["peak_m"]-gpu["cuda"]["peak"]) < 1.e-6
            and abs(rust["coast_m3"]-gpu["cuda"]["coast"]) < 1.e-5
            and rust["extent"] == [gpu["peak_extent"][k]["cuda_cells"] for k in ("0.001", "0.01", "0.1")],
            "Check the storm, soil, coastal stages and peak extents")
    t = rust["loop_s"]
    return dict(rust_1_2_4_s=[one["loop_s"], two["loop_s"], t], warp_s=warp["loop_s"],
                speedup_30=base["loop_s"]/short["loop_s"], speedup_180=warp["loop_s"]/t,
                relative_to_vulkan=gpu["vulkan"]["loop_seconds"]/t,
                relative_to_cuda=gpu["cuda"]["loop_seconds"]/t,
                simulated_per_s=180/t, nominal_cells_per_s=rust["active"]*rust["steps"]/t,
                max_error_from_warp=warp["max_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, nargs="?", default=HERE / "rust_simd.json")
    print(json.dumps(compare(parser.parse_args().record), indent=2, allow_nan=False))
