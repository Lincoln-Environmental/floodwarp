import numpy as np
import pytest

from floodwarp.inputs import (
    read_aligned_field,
    read_terrain,
    terrain_from_array,
    write_raster,
)
from floodwarp.model import (
    advance,
    create_model,
    create_model_from_config,
    diagnostics,
    load_checkpoint,
    save_checkpoint,
)


def terrain():
    return terrain_from_array(
        elevation=np.zeros((4, 5)), dx=2.0, dy=2.0, row_order='south_to_north', vertical_datum='local'
    )


@pytest.mark.parametrize("local", [False, True])
def test_saved_pressure_options_replay_historical_switch(tmp_path, local):
    grid = terrain()
    options = {
        "solver_method": "fv1_hancock",
        "limiter": "adaptive",
        "manning_precision": "fp32_power",
        "implicit_gravity": True,
        "initial_depth": 1.0,
    }
    original = create_model(terrain=grid, local_switching=local, **options)
    advance(model=original, end_time=0.5)
    path = tmp_path / "pressure.npz"
    save_checkpoint(model=original, path=path)
    if local:
        options["local_switching"] = True
    restored = create_model_from_config(terrain=grid, options=options)
    load_checkpoint(model=restored, path=path)
    assert restored.solver.integration == original.solver.integration
    assert restored.solver.time == original.solver.time
    assert ("local_switching" in options) == local
    assert create_model(terrain=grid, **options).identity["numerical"]["local_switching"]


def test_array_rain_mass_and_disk_restart(tmp_path):
    method = 'li'
    grid = terrain()
    options = dict(
        terrain=grid,
        solver_method=method,
        rainfall_series=([0.0, 0.5, 1.0], [0.0, 0.001, 0.0]),
        explicit_maximum_dt=0.05,
    )
    model = create_model(**options)
    advance(model=model, end_time=0.5)
    checkpoint = tmp_path / 'state.npz'
    save_checkpoint(model=model, path=checkpoint)
    fresh = create_model(**options)
    load_checkpoint(model=fresh, path=checkpoint)
    advance(model=model, end_time=1.0)
    advance(model=fresh, end_time=1.0)
    np.testing.assert_array_equal(model.solver.get_water_depth(), fresh.solver.get_water_depth())
    budget = diagnostics(model=model)
    assert abs(budget['residual_m3']) < 1.0e-12
    assert budget['rain'] == pytest.approx(0.04, abs=1.0e-12)
    assert budget['numerical'].get('validation_profile', 'physical_candidate') == 'physical_candidate'


def test_geotiff_roundtrip_and_shift_rejection(tmp_path):
    rasterio = pytest.importorskip('rasterio')
    from rasterio.transform import from_origin

    path = tmp_path / 'terrain.tif'
    values = np.array([[1.0, 2.0], [3.0, -9999.0]])
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        count=1,
        width=2,
        height=2,
        dtype='float64',
        crs='EPSG:2193',
        transform=from_origin(100.0, 200.0, 2.0, 3.0),
        nodata=-9999.0,
    ) as target:
        target.write(values, 1)
        target.update_tags(vertical_datum='NZVD2016')
    grid = read_terrain(path=path, vertical_datum='NZVD2016')
    write_raster(path=tmp_path / 'roundtrip.tif', terrain=grid, values=grid.elevation, quantity='elevation')
    np.testing.assert_array_equal(
        read_aligned_field(path=tmp_path / 'roundtrip.tif', terrain=grid), grid.elevation
    )
    with pytest.raises(ValueError, match='datum'):
        read_terrain(path=path, vertical_datum='local')
    with rasterio.open(tmp_path / 'roundtrip.tif', 'r+') as target:
        target.transform = from_origin(101.0, 200.0, 2.0, 3.0)
    with pytest.raises(ValueError, match='geometry'):
        read_aligned_field(path=tmp_path / 'roundtrip.tif', terrain=grid)


def test_restart_rejects_numerical_drift_before_mutation(tmp_path):
    method = 'fv1'
    model = create_model(terrain=terrain(), solver_method=method, rainfall=0.001)
    advance(model=model, end_time=0.1)
    save_checkpoint(model=model, path=tmp_path / 'state.npz')
    fresh = create_model(terrain=terrain(), solver_method=method, rainfall=0.001)
    fresh.solver.gravity = type(fresh.solver.gravity)(9.0)
    before = fresh.solver.get_water_depth().copy()
    with pytest.raises(ValueError, match='provenance'):
        load_checkpoint(model=fresh, path=tmp_path / 'state.npz')
    np.testing.assert_array_equal(before, fresh.solver.get_water_depth())


def test_graded_terrain_restart_and_grid_identity(tmp_path):
    method = 'hancock'
    dx, dy = np.array([2.0, 1.25, 1.5]), np.array([1.0, 1.35])
    bed = np.arange(6).reshape(2, 3) * 0.0001
    grid = terrain_from_array(elevation=bed, dx=dx, dy=dy, row_order="north_to_south", vertical_datum="local")
    np.testing.assert_array_equal(grid.dy, dy[::-1])
    np.testing.assert_array_equal(grid.elevation, bed[::-1])
    options = dict(
        solver_method=method, rainfall_series=([0.0, 1.0], [0.001, 0.001]), explicit_maximum_dt=0.05
    )
    model = create_model(terrain=grid, **options)
    advance(model=model, end_time=0.5)
    checkpoint = tmp_path / "state.npz"
    save_checkpoint(model=model, path=checkpoint)
    fresh = create_model(terrain=grid, **options)
    load_checkpoint(model=fresh, path=checkpoint)
    for target in (model, fresh):
        advance(model=target, end_time=1.0)
        budget = diagnostics(model=target)
        assert abs(budget["residual_m3"]) < 1.0e-12
        assert budget["rain"] == pytest.approx(0.001 * dx.sum() * dy.sum(), abs=1.0e-12)
    np.testing.assert_array_equal(model.solver.get_water_depth(), fresh.solver.get_water_depth())
    other = terrain_from_array(
        elevation=bed, dx=dx[::-1], dy=dy, row_order="north_to_south", vertical_datum="local"
    )
    with pytest.raises(ValueError):
        load_checkpoint(model=create_model(terrain=other, **options), path=checkpoint)
