"""Public formulation defaults, sampling endpoints and checkpoint identity."""
import json

import numpy as np
import pytest

from floodwarp import FullSWESolver, LocalInertialSolver, create_overland_solver
from floodwarp.fv2_solver import HancockSolver
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, create_model_from_config, load_checkpoint, save_checkpoint
from floodwarp.sampling import sample_targets


@pytest.mark.parametrize(('duration', 'interval', 'expected'), [
    (2., 5., [2.]), (22., 5., [5., 10., 15., 20., 22.]),
    (23., 5., [5., 10., 15., 20., 23.]), (20., 5., [5., 10., 15., 20.])])
def test_sample_endpoints(duration, interval, expected):
    np.testing.assert_array_equal(actual=sample_targets(duration=duration, interval=interval), desired=expected)


@pytest.mark.parametrize(('duration', 'interval'), [(0., 1.), (1., 0.), (-1., 2.), (np.inf, 1.), (1., np.nan)])
def test_invalid_sample_times(duration, interval):
    with pytest.raises(ValueError, match='Positive finite'):
        sample_targets(duration=duration, interval=interval)


def test_standalone_replay_keeps_identical_sampling():
    from examples.orton_bradley.run_model import sample_targets as standalone_targets
    for duration in (2., 22., 23., 20.):
        np.testing.assert_array_equal(actual=sample_targets(duration=duration, interval=5.),
            desired=standalone_targets(duration=duration, interval=5.))


def test_default_factories_and_cross_formulation_restart(tmp_path):
    terrain = terrain_from_array(elevation=np.zeros((3, 4)), dx=2., dy=2.,
        row_order='south_to_north', vertical_datum='local')
    options = dict(ny=3, nx=4, dx=2., dy=2., bed_elevation=terrain.elevation,
        manning_n=np.full((3, 4), .03), active_mask=np.ones((3, 4), dtype=np.int32))
    assert isinstance(create_overland_solver(**options), HancockSolver)
    assert isinstance(create_overland_solver(solver_method='li', **options), LocalInertialSolver)
    default = create_model(terrain=terrain, rainfall=.001)
    assert isinstance(default.solver, HancockSolver)
    assert default.solver.limiter == 'adaptive' and default.solver.flux_scheme == 'contact_hll'
    assert default.solver.numerical_configuration()['manning_precision'] == 'fp32_power'
    baseline = create_model(terrain=terrain, solver_method='fv1')
    assert type(baseline.solver) is FullSWESolver
    assert baseline.solver.execution_diagnostics()['execution'] == 'sparse_uniform'
    assert baseline.solver.numerical_configuration()['bed_reconstruction'] == 'limited_linear'
    assert baseline.solver.cfl_depth_bound == 'trace_envelope'
    assert baseline.solver.cfl_trace_revision == 2
    dense = create_model(terrain=terrain, solver_method='fv1', execution_mode='dense')
    assert dense.solver.execution_diagnostics()['execution'] == 'dense_uniform'
    li = create_model(terrain=terrain, solver_method='li', rainfall=.001)
    advance(model=li, end_time=.1)
    save_checkpoint(model=li, path=tmp_path/'li.npz')
    before = default.solver.get_water_depth().copy()
    with pytest.raises(ValueError, match='provenance'):
        load_checkpoint(model=default, path=tmp_path/'li.npz')
    np.testing.assert_array_equal(actual=default.solver.get_water_depth(), desired=before)
    advance(model=default, end_time=.1)
    save_checkpoint(model=default, path=tmp_path/'hancock.npz')
    with np.load(tmp_path/'hancock.npz', allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
    assert metadata['numerical_method'] == dict(solver_method='fv1_hancock', limiter='adaptive',
        integration='unsplit_hancock_strang_drag', flux_scheme='contact_hll')
    assert metadata['resolved_numerical'] == dict(precision=default.solver.numerical_precision(),
        execution_mode='dense', cuda_graph=False)
    with pytest.raises(ValueError, match='provenance'):
        load_checkpoint(model=li, path=tmp_path/'hancock.npz')


@pytest.mark.parametrize(("options", "method", "limiter"), [
    ({}, "fv1", None), ({"solver_method": "fv2"}, "fv2", "mc"),
    ({"solver_method": "fv1_hancock"}, "fv1_hancock", "mc"),
    ({"solver_method": "hancock"}, "fv1_hancock", "adaptive"),
    ({"solver_method": "fv1_hancock", "limiter": "adaptive"}, "fv1_hancock", "adaptive"),
    ({"solver_method": "hancock", "manning_precision": "fp32_power"}, "fv1_hancock", "adaptive"),
    ({"solver_method": "fv1", "bed_reconstruction": "limited_linear"}, "fv1", None),
    ({"solver_method": "fv1", "bed_reconstruction": "limited_linear",
      "cfl_depth_bound": "trace_envelope"}, "fv1", None),
    ({"solver_method": "fv1", "bed_reconstruction": "limited_linear",
      "cfl_depth_bound": "trace_envelope", "cfl_trace_revision": 2}, "fv1", None),
])
def test_saved_direct_options_retain_historical_method(options, method, limiter):
    terrain = terrain_from_array(elevation=np.zeros((3, 4)), dx=2., dy=2.,
                                 row_order="south_to_north", vertical_datum="local")
    model = create_model_from_config(terrain=terrain, options=options)
    config = model.solver.numerical_configuration()
    assert (config["solver_method"], config.get("limiter")) == (method, limiter)
    if method == "fv1":
        assert model.solver.bed_reconstruction == options.get("bed_reconstruction", "constant")
        assert model.solver.cfl_depth_bound == options.get("cfl_depth_bound", "doubled")
        if model.solver.cfl_depth_bound == "trace_envelope":
            assert model.solver.cfl_trace_revision == options.get("cfl_trace_revision", 1)
    if method == "fv1_hancock":
        assert model.solver.manning_precision == options.get("manning_precision", "fp64")


def test_default_rejects_unsupported_structures_and_sgs():
    terrain = terrain_from_array(elevation=np.zeros((3, 4)), dx=2., dy=2.,
                                 row_order="south_to_north", vertical_datum="local")
    with pytest.raises(ValueError, match="structure records"):
        create_model(terrain=terrain, structures=[object()])
    with pytest.raises(ValueError, match="solver_method='li'"):
        create_model(terrain=terrain, hydraulic_geometry_mode="traditional")
