"""Controlled topography, georeferencing and evidence-based abstention."""

from pathlib import Path

import numpy as np
import pytest

from floodwarp.terrain_advisor.diagnostics import analyse_array
from floodwarp.solver_advisor.model import descriptors, scales, recommend, recommend_catchment


def test_closed_pit_volume_and_planar_grid_identity():
    z = np.ones((9, 11))
    z[3:6, 4:7] = 0.0
    same, maps, _ = analyse_array(
        elevation=z, native_resolution=1, resolution=1, channel_area_m2=4
    )
    assert same["native"]["depression_storage_m3"] == 9.0
    assert same["comparison"]["elevation_rmse_m"] == 0
    assert same["comparison"]["changed_outlet_fraction"] == 0
    assert maps["fill_depth"][4, 5] == 1
    plane = np.broadcast_to(np.arange(11.0) * 0.01, (9, 11)).copy()
    coarse, _, _ = analyse_array(elevation=plane, native_resolution=1, resolution=2.5)
    assert coarse["model"]["area_m2"] == plane.size
    np.testing.assert_allclose(coarse["native"]["mean_slope"], 0.01)
    assert coarse["native"]["depression_storage_m3"] == 0


def test_projected_raster_metadata_and_nodata(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from floodwarp.terrain_advisor import analyse_dem
    from rasterio.transform import from_origin

    data = np.arange(120, dtype=float).reshape(10, 12)
    data[3, 3] = -9999.0
    dem = tmp_path / "terrain.tif"
    with rasterio.open(
        dem,
        "w",
        driver="GTiff",
        count=1,
        dtype="float64",
        height=10,
        width=12,
        transform=from_origin(10.0, 50.0, 1.0, 1.0),
        crs="EPSG:2193",
        nodata=-9999.0,
    ) as out:
        out.write(data, 1)
    result = analyse_dem(dem=dem, resolution=2.0, output=tmp_path / "result")
    assert result["native"]["cells"] == 119
    with rasterio.open(tmp_path / "result/model/elevation.tif") as out:
        assert (
            out.crs.to_epsg() == 2193 and out.res == (2.0, 2.0) and out.units == ("m",)
        )


def test_advisor_empirical_feasibility_and_unsupported_scale():
    base = dict(
        mean_slope=0.01, area_m2=100.0, cells=100, resolution=1.0, native_resolution=1.0
    )
    rows = []
    for i in range(3):
        for method, t, error in (("fv1", 1.0, 0.03), ("hancock_adaptive", 2.0, 0.002)):
            rows.append(
                dict(
                    features=dict(base, mean_slope=0.005 * (i + 1)),
                    terrain_id=str(i),
                    method=method,
                    errors={"depth": error},
                    qualified={"depth": True},
                    memory_mib=10.0,
                    runtime_s=t,
                    run_id=f"{method}{i}",
                )
            )
    model = dict(
        training=rows,
        scales=scales(rows=rows),
        k=3,
        quantile=0.9,
        distance_limit=1.0,
        tolerances={"depth": 0.01},
        revision="test",
        hardware="test",
    )
    got = recommend(model=model, features=base, objective="depth")
    assert got["method"] == "hancock_adaptive"
    assert (
        recommend(model=model, features=base, objective="depth", tolerance=0.001)[
            "status"
        ]
        == "no_feasible_candidate"
    )
    assert (
        recommend(model=model, features=dict(base, area_m2=1000.0), objective="depth")[
            "status"
        ]
        == "insufficient_evidence"
    )


def test_practical_inundation_abstains_without_independent_threshold_evidence():
    model = dict(
        hardware="test",
        revision="test",
        tolerances={"inundation": 0.05},
        inundation_target="final 1 cm depth IoU",
        training=[],
    )
    features = dict(resolution=5)
    for name in ("inundation_extent", "maximum_inundation_10cm"):
        decision = recommend(
            model=model, features=features, objective=name, tolerance=0.1
        )
        assert decision["status"] == "insufficient_evidence"
        assert "independent validation" in decision["reason"]
        assert decision["objective"] != "inundation"


def test_catchment_selection_uses_reference_for_the_requested_observable():
    features = dict(resolution=10.0, channel_width_m=5.0, expected_depth_m=0.1,
                    face_drop_p50_m=0.4, expected_velocity_m_s=1.0)
    errors = dict(hydrograph_nrmse=0.01, peak_relative_error=0.02,
                  peak_timing_s=300.0, volume_relative_error=0.01)
    pilot = dict(event="matched event", reference="fine-grid solution",
                 resolution_m=10.0, hardware="CUDA device", limits=errors,
                 runs=dict(fv1=dict(runtime_s=100.0, errors=errors),
                           fv1_hancock=dict(runtime_s=140.0, errors=errors)))
    hydrograph = recommend_catchment(features=features, objective="discharge", pilot=pilot)
    assert hydrograph["method"] == "fv1"
    assert hydrograph["physical_indicators"]["depth_to_median_bed_step"] == 0.25
    assert hydrograph["physical_indicators"]["surveyed_channel_cells"] == 0.5
    extent = recommend_catchment(features=features, objective="inundation_extent", pilot=pilot)
    assert extent["status"] == "insufficient_evidence"
    assert extent["method"] is None


@pytest.mark.parametrize(("objective", "metric"), [
    ("maximum_inundation_5cm", "extent_50mm_iou_error"),
    ("maximum_inundation_10cm", "extent_100mm_iou_error"),
])
@pytest.mark.parametrize("thin_film_error", [0.8, None])
def test_catchment_maximum_extent_uses_requested_threshold(objective, metric, thin_film_error):
    errors = dict(extent_50mm_iou_error=0.5, extent_100mm_iou_error=0.5,
                  max_depth_rmse_m=0.5, channel_depth_rmse_m=0.5)
    if thin_film_error is not None:
        errors["extent_10mm_iou_error"] = thin_film_error
    errors[metric] = 1.0 - 0.99
    limits = dict.fromkeys((*errors, "extent_10mm_iou_error"), 0.1)
    pilot = dict(event="matched event", reference="fine-grid solution",
                 resolution_m=10.0, hardware="CUDA device", limits=limits,
                 runs=dict(fv1=dict(runtime_s=100.0, errors=errors)))
    features = dict(resolution=10.0)

    decision = recommend_catchment(features=features, objective=objective, pilot=pilot)
    assert decision["status"] == "recommended"
    assert decision["method"] == "fv1"
    assert decision["candidates"][0]["errors"] == errors
    detailed = recommend_catchment(features=features, objective="detailed_inundation", pilot=pilot)
    assert detailed["status"] == "no_feasible_candidate"

    errors[metric] = 0.2
    failing = recommend_catchment(features=features, objective=objective, pilot=pilot)
    assert failing["status"] == "no_feasible_candidate"
    del errors[metric]
    missing = recommend_catchment(features=features, objective=objective, pilot=pilot)
    assert missing["status"] == "insufficient_evidence"
    assert missing["method"] is None
    assert metric in missing["reason"]


def test_installed_fidelity_support_matches_archived_validation():
    """The published supplement applies only to the frozen cohort and supported grid."""
    from floodwarp.solver_advisor import load_model
    from floodwarp.solver_advisor.fidelity import with_evidence

    model = load_model()
    calibrated = with_evidence(model=model)
    support = calibrated['fidelity_validation']
    assert {name: grids for name, grids in support.items() if grids} == {'relative_peak_discharge': [10.]}
    assert any(row['qualified'].get('relative_peak_discharge') for row in calibrated['training'])
    decision = recommend(model=model, features=dict(resolution=10.), objective='spatial_arrival')
    assert decision['status'] == 'insufficient_evidence'
    assert decision['method'] is None
