# SPDX-License-Identifier: AGPL-3.0-only
"""Halve the timestep cap beyond the GPU study on the full 5 m watershed."""
import argparse
import json
from pathlib import Path

import numpy as np

from .time_resolution import sample, score


def run(directory):
    published = json.loads(Path(__file__).with_name("temporal_refinement_gtx1050.json").read_text())
    anchor = published["scores"]["0.01125"]
    fields = {}
    rows = {}
    for cap in (1., .0225, .01125, .005625, .0028125):
        name = "damped" if cap == 1. else str(cap)
        outputs, stats = sample(directory, device="rust:cpu", maximum_dt=cap,
                                predictor="damped" if cap == 1. else "legacy")
        windows = stats["intervals"]
        assert stats["worker"]["threads"] == 4
        assert [s["time_s"] for s in windows] == [10., 20., 30.]
        summary = {key: sum(s[key] for s in windows) for key in (
            "steps", "rejected_cfl_trials", "loop_seconds", "balance_check_seconds")}
        check = max(abs(s["residual_m3"]) for s in windows)
        assert check < 1.e-6
        assert np.isfinite(outputs["h"]).all() and outputs["h"].min() >= 0.
        assert np.all(outputs["peak"] >= outputs["h"])
        if cap == 1.:
            assert (summary["steps"], summary["rejected_cfl_trials"]) == (110, 1)
        else:
            assert summary["rejected_cfl_trials"] == 0
        fields[name] = outputs
        item = dict(summary, cap_s=cap, construction_s=stats["construction_s"],
                    preparation_s=stats["preparation_s"], read_s=stats["read_s"],
                    wall_s=stats["wall_s"], residual_m3=check)
        if cap == .01125:
            assert summary["steps"] == published["steps"]
            here = score(outputs, outputs)
            for key in ("coastal_volume_m3", "peak_m"):
                np.testing.assert_allclose(here[key], anchor[key], rtol=1.e-6, atol=1.e-9)
            item["gtx1050_coast_difference_m3"] = here["coastal_volume_m3"]-anchor["coastal_volume_m3"]
            item["gtx1050_peak_difference_m"] = here["peak_m"]-anchor["peak_m"]
        rows[name] = item
        print("resolution window", name, json.dumps(item), flush=True)
    names = list(rows)
    for j, key in enumerate(names):
        rows[key]["to_finest"] = score(fields[key], fields[names[-1]])
        if j+1 < len(rows):
            rows[key]["to_next"] = score(fields[key], fields[names[j+1]])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("resolution result", json.dumps(run(args.directory)), flush=True)
