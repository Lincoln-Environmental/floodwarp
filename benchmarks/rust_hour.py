# SPDX-License-Identifier: AGPL-3.0-only
"""Run the compressed flood with the output clock in leaf_hour_gtx1050.json."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import floodplain_six_weeks as flood
from .floodplain_crest import CASE
from .floodplain_switching import benchmark, hydrograph, windows


def group(rows):
    result = {key: sum(item[key] for item in rows) for key in (
        "steps", "substeps", "pressure_solves", "pressure_iterations", "duration_s",
        "rejected_cfl_trials", "rejected_substeps", "cells", "faces", "rebuilds", "list_s",
        "pressure_prepare_s", "pressure_s", "correction_s", "loop_seconds", "setup_seconds",
        "forcing_s", "read_accounting_s")}
    result.update(windows=len(rows), wall_s=sum(item["timing"]["wall_s"] for item in rows),
                  maximum_budget_m3=max(abs(item["water_m3"]["residual"]) for item in rows),
                  end_water=rows[-1]["water_m3"], end_hash=rows[-1]["state_sha256"])
    for key in ("pressure_max_residual_ratio", "peak_depth_m", "floodplain_over_5cm_m2"):
        result[key] = max(item[key] for item in rows)
    assert result["pressure_max_residual_ratio"]**2 <= 1.01
    return result


def run():
    archived = json.loads(Path(__file__).with_name("leaf_hour_gtx1050.json").read_text())
    case, table = flood.read_case(CASE)
    phases = hydrograph(table)
    with TemporaryDirectory() as temp:
        with redirect_stdout(io.StringIO()):
            report = benchmark(case, windows(phases, 20), "auto", "rust:cpu", Path(temp),
                               flood.input_id(CASE), reference="auto")
        rows = report.pop("intervals")
    assert len(rows) == 180 and report["backend"]["threads"] == 4
    groups = {}
    for name, *_ in phases:
        groups[name] = group([item for item in rows if item["phase"].rsplit("_", 1)[0] == name])
    groups["total"] = group(rows)
    report["groups"] = groups
    report["comparison"] = {}
    for device, gpu in archived.items():
        assert gpu["inputs"] == report["inputs"]
        assert gpu["trial_sha256"] == report["trial_sha256"]
        equal = True
        error = 0.
        for name, row in groups.items():
            ref = gpu["groups"][name]
            assert ref["duration_s"] == row["duration_s"] and ref["windows"] == row["windows"]
            for field in ("steps", "substeps", "pressure_solves", "pressure_iterations"):
                equal &= row[field] == ref[field]
            error = max(error, abs(row["end_water"]["storage"]-ref["end_water"]["storage"]))
        report["comparison"][device] = dict(equal_phase_counts=equal, maximum_end_storage_error_m3=error,
                                            gpu_wall_s=gpu["groups"]["total"]["wall_s"])
    return report


if __name__ == "__main__":
    print("matched hour", json.dumps(run()), flush=True)
