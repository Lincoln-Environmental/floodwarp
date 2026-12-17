"""Standalone imports, public solver defaults and physical outputs."""

import ast
import importlib.util
import json
from pathlib import Path

import floodwarp
import numpy as np
import pytest
from floodwarp import FullSWESolver, LocalInertialSolver, create_overland_solver
from floodwarp.fv2_solver import HancockSolver
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, load_checkpoint, save_checkpoint
from rasterio.transform import Affine


def test_default_factories_and_cross_formulation_restart(tmp_path):
    terrain = terrain_from_array(
        elevation=np.zeros((3, 4)), dx=2.0, dy=2.0, row_order='south_to_north', vertical_datum='local'
    )
    options = dict(
        ny=3,
        nx=4,
        dx=2.0,
        dy=2.0,
        bed_elevation=terrain.elevation,
        manning_n=np.full((3, 4), 0.03),
        active_mask=np.ones((3, 4), dtype=np.int32),
    )
    assert isinstance(create_overland_solver(**options), HancockSolver)
    assert isinstance(create_overland_solver(solver_method='li', **options), LocalInertialSolver)
    default = create_model(terrain=terrain, rainfall=0.001)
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
    li = create_model(terrain=terrain, solver_method='li', rainfall=0.001)
    advance(model=li, end_time=0.1)
    save_checkpoint(model=li, path=tmp_path / 'li.npz')
    before = default.solver.get_water_depth().copy()
    with pytest.raises(ValueError, match='provenance'):
        load_checkpoint(model=default, path=tmp_path / 'li.npz')
    np.testing.assert_array_equal(actual=default.solver.get_water_depth(), desired=before)
    advance(model=default, end_time=0.1)
    save_checkpoint(model=default, path=tmp_path / 'hancock.npz')
    with np.load(tmp_path / 'hancock.npz', allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
    assert metadata['numerical_method'] == dict(
        solver_method='fv1_hancock',
        limiter='adaptive',
        integration='unsplit_hancock_strang_drag',
        flux_scheme='contact_hll',
    )
    assert metadata['resolved_numerical'] == dict(
        precision=default.solver.numerical_precision(), execution_mode='dense', cuda_graph=False
    )
    with pytest.raises(ValueError, match='provenance'):
        load_checkpoint(model=li, path=tmp_path / 'hancock.npz')


def test_raster_keeps_active_zero_and_low_elevations(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("matplotlib")
    from examples.orton_bradley.reproduce import write_raster

    values = np.array([[-0.02, 0.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float64)
    active = np.array([[True, True, False], [True, False, True]])
    path = tmp_path / 'terrain.tif'
    transform = Affine(5.0, 0.0, 1574940.0, 0.0, -5.0, 5167275.0)
    result = write_raster(
        path=path,
        values=values,
        active=active,
        transform=transform,
        dtype='float64',
        nodata=-9999.0,
        description='precision and mask control',
        provenance=dict(elevation_attribution='Control dataset'),
    )
    assert result['maximum_conversion_error'] == 0.0
    with rasterio.open(path) as saved:
        assert saved.tags()['vertical_datum'] == 'NZVD2016'
        assert saved.crs.to_epsg() == 2193
        assert saved.transform == transform
        assert saved.read(1)[0, 0] == -0.02
        assert saved.read(1)[0, 1] == 0.0
        assert saved.read(1)[0, 2] == -9999.0
        np.testing.assert_array_equal(actual=saved.read_masks(1).astype(bool), desired=active)


def test_runtime_import_graph_contains_only_standalone_modules():
    directory = Path(floodwarp.__file__).parent
    excluded = {
        'overland_flow',
        'floodfm_data',
        'DarcyWarp',
        'RichardsWarp',
        'SHANZ',
        'cnn_surrogate',
        'ensemble_generator',
        'research',
        'tools',
    }
    for path in directory.glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            imports = []
            if isinstance(node, ast.Import):
                imports = [entry.name for entry in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports = [node.module]
            for name in imports:
                assert name.split('.')[0] not in excluded, (path.name, name)
                if name.startswith('floodwarp.'):
                    assert importlib.util.find_spec(name) is not None
    for name in (
        'kinematic_solver',
        'semi_implicit_solver',
        'inclined_inertial_solver',
        'regional_routing',
        'nested_simulation',
    ):
        assert not (directory / (name + '.py')).exists()
