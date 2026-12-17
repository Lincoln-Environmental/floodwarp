"""Benchmark interruption, integrity and exact-duration regressions."""

import json
from dataclasses import replace

import numpy as np
import pytest
from validation.benchmark_restart import read_progress
from validation.gpu_benchmark import analytical_case, run_floodwarp


def benchmark_case():
    case = analytical_case(
        name='restart',
        shape=(2, 3),
        spacing=1.0,
        duration=1.37,
        sample_interval=0.4,
        roughness=0.035,
        depth=0.02,
        rain=0.00002,
        infiltration=0.00001,
    )
    return replace(case, times=np.array([0.0, 0.3, 0.8]), rates=np.array([0.0, 0.00003, 0.00001]))


def numerical_controls():
    return dict(
        cfl=0.4,
        minimum_dt_s=0.000001,
        maximum_dt_s=0.1,
        gravity_m_s2=9.80665,
        dry_depth_m=0.0001,
        fv1_stage_momentum='discharge_extrapolation',
    )


def interrupt_after_first(*, time_s):
    raise InterruptedError('Simulated interruption after durable checkpoint')


def test_interrupted_benchmark_matches_continuous(tmp_path):
    method = 'fv1'
    device, graph = ('cpu', False)
    case = benchmark_case()
    numerical = numerical_controls()
    signature = dict(test='restart-v1')
    continuous = run_floodwarp(
        case=case,
        method=method,
        directory=tmp_path / 'continuous',
        device=device,
        numerical=numerical,
        signature=signature,
        graph=graph,
    )
    directory = tmp_path / 'resumed'
    with pytest.raises(InterruptedError, match='durable checkpoint'):
        run_floodwarp(
            case=case,
            method=method,
            directory=directory,
            device=device,
            numerical=numerical,
            signature=signature,
            graph=graph,
            after_checkpoint=interrupt_after_first,
        )
    progress = read_progress(directory=directory, signature=signature)
    assert progress['time_s'] == 0.4
    resumed = run_floodwarp(
        case=case,
        method=method,
        directory=directory,
        device=device,
        numerical=numerical,
        signature=signature,
        graph=graph,
    )
    assert resumed['time_s'] == case.duration
    assert resumed['steps'] == continuous['steps']
    assert resumed['restarts'] == 1
    for a, b in zip(resumed['ledger'], continuous['ledger'], strict=True):
        for name in ('storage_m3', 'rain_m3', 'infiltration_m3', 'outflow_m3', 'inflow_m3'):
            assert a[name] == pytest.approx(b[name], abs=1e-10, rel=1e-9)
        assert abs(a['residual_m3']) < 1e-10
    with np.load(file=directory / 'fields.npz') as a, np.load(file=tmp_path / 'continuous/fields.npz') as b:
        np.testing.assert_allclose(a['depth'], b['depth'], atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(a['maximum'], b['maximum'], atol=1e-5, rtol=1e-4)
    assert (
        run_floodwarp(
            case=case,
            method=method,
            directory=directory,
            device=device,
            numerical=numerical,
            signature=signature,
            graph=graph,
        )
        == resumed
    )
    with pytest.raises(ValueError, match='configuration/source'):
        run_floodwarp(
            case=case,
            method=method,
            directory=directory,
            device=device,
            numerical=numerical,
            signature=dict(test='changed-source'),
            graph=graph,
        )
    original_record = (directory / 'record.json').read_text()
    corrupted = json.loads(original_record)
    corrupted['ledger'][0]['storage_m3'] += 1.0
    (directory / 'record.json').write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match='checksum'):
        run_floodwarp(
            case=case,
            method=method,
            directory=directory,
            device=device,
            numerical=numerical,
            signature=signature,
            graph=graph,
        )
    (directory / 'record.json').write_text(original_record)
    with (directory / 'fields.npz').open('ab') as stream:
        stream.write(b'drift')
    with pytest.raises(ValueError, match='checksum'):
        run_floodwarp(
            case=case,
            method=method,
            directory=directory,
            device=device,
            numerical=numerical,
            signature=signature,
            graph=graph,
        )
