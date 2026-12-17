"""Hydrograph integration and the integrity of saved runs."""

import json

import numpy as np
import pytest
from research.floodwarp_methods_paper import runner
from research.floodwarp_methods_paper.fidelity import native_archive
from research.floodwarp_methods_paper.fidelity.verification import verify_pass
from research.floodwarp_methods_paper.qualification import observations


def test_fine_hydrograph_aggregation_preserves_signed_transport():
    row = dict(frames=[dict(t_s=i * 60, outlet_m3s=float(i - 10)) for i in range(1, 31)])
    aggregates = observations.integral(record=row, seconds=900)
    np.testing.assert_array_equal(aggregates, [-2, 13])
    assert aggregates.sum() * 900 == sum(f["outlet_m3s"] * 60 for f in row["frames"])


def test_completed_attempt_authenticates_fields_and_result(tmp_path):
    result = tmp_path / "result.json"
    spatial = tmp_path / "spatial.npz"
    attempt = tmp_path / "attempt_1"
    attempt.mkdir()
    result.write_text('{"steps":2}')
    spatial.write_bytes(b"fields")
    receipt = dict(result_sha256=runner.checksum(path=result), spatial_sha256=runner.checksum(path=spatial))
    (attempt / "complete.json").write_text(json.dumps(receipt))
    assert native_archive.prefix_evidence(folder=tmp_path) == dict(receipt, attempt=attempt.name)
    spatial.write_bytes(b"altered")
    with pytest.raises(ValueError, match="authenticates"):
        native_archive.prefix_evidence(folder=tmp_path)
    spatial.write_bytes(b"fields")
    result.write_text('{"steps":3}')
    with pytest.raises(ValueError, match="authenticates"):
        native_archive.prefix_evidence(folder=tmp_path)


def test_verification_resume_authenticates_test_log_summary_and_sources(tmp_path):
    source = {"tests/regression.py": "code"}
    env = {"CUDA_VISIBLE_DEVICES": ""}
    hw = {"gpu": "GPU", "python": "3.14", "cpu_model": "CPU", "warp": "1.17", "numpy": "n"}
    log = tmp_path / "attempt_1.log"
    log.write_text("fixture\n3 passed in 0.12s\n")
    path = tmp_path / "passed.json"
    saved = dict(
        source=source,
        environment=env,
        hardware=hw,
        command=["python", "-m", "pytest", "-q"],
        returncode=0,
        log=log.name,
        sha256=runner.checksum(path=log),
        summary="3 passed in 0.12s",
    )
    runner.write_json(path=path, data=saved)
    verify_pass(path=path, source=source, environment=env, hardware=hw)
    with pytest.raises(ValueError, match="source, environment or test log"):
        verify_pass(path=path, source={"tests/regression.py": "changed"}, environment=env, hardware=hw)
    runner.write_json(path=path, data=dict(saved, summary="4 passed in 0.12s"))
    with pytest.raises(ValueError, match="summary"):
        verify_pass(path=path, source=source, environment=env, hardware=hw)
    runner.write_json(path=path, data=saved)
    log.write_text("replaced\n3 passed in 0.12s\n")
    with pytest.raises(ValueError, match="test log"):
        verify_pass(path=path, source=source, environment=env, hardware=hw)
