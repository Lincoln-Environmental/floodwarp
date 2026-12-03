"""Portable, source-backed soil/land-use and reviewed conditioned-terrain products."""

from pathlib import Path
import numpy as np
from floodwarp.nz.manifest import role_path, resolve_asset


def copy_regional_vector(*, source: Path, target: Path, bounds: tuple) -> None:
    import geopandas as gpd
    import pyogrio
    from pyproj import Transformer
    from shapely.geometry import box

    crs = pyogrio.read_info(source)['crs']
    if not crs:
        raise ValueError('Source vector CRS is missing')
    transformer = Transformer.from_crs(crs_from=2193, crs_to=crs, always_xy=True)
    source_bounds = transformer.transform_bounds(
        left=bounds[0], bottom=bounds[1], right=bounds[2], top=bounds[3]
    )
    frame = gpd.read_file(filename=source, bbox=source_bounds).to_crs(epsg=2193)
    if frame.empty:
        raise ValueError(f'No source features intersect the requested package: {source}')
    frame = frame.clip(mask=box(*bounds))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + '.tmp.gpkg')
    temporary.unlink(missing_ok=True)
    frame.to_file(filename=temporary, driver='GPKG')
    temporary.replace(target)


def prepare_soil(
    *,
    root: Path,
    manifest: dict,
    grid,
    enabled: bool,
    uncovered_policy: str | None = None,
    source_path: Path | None = None,
) -> tuple:
    if not enabled:
        return {}, None, dict(mode='none', assumption='explicit zero-infiltration scenario')
    from floodfm_terrain.prep.soil_infiltration import SoilInfiltrationConfig, prepare_soil_infiltration

    if 'soil' not in manifest:
        raise ValueError('This package has no documented soil parameter mapping')
    settings = manifest['soil']
    if uncovered_policy not in (None, 'error', 'covered_mean'):
        raise ValueError('Choose strict soil coverage or explicit covered_mean extrapolation')
    selected_policy = (
        settings.get('uncovered_policy')
        if uncovered_policy is None
        else None
        if uncovered_policy == 'error'
        else uncovered_policy
    )
    result = prepare_soil_infiltration(
        model_grid=grid,
        config=SoilInfiltrationConfig(
            source=source_path
            if source_path is not None
            else role_path(root=root, manifest=manifest, role='soil'),
            mapping=settings['mapping_mm_h'],
            class_field=settings['class_field'],
            uncovered_fill_rates_mm_per_h=selected_policy,
        ),
    )
    provenance = dict(
        source='local national FSL/NZSC soil vector'
        if manifest.get('source_mode') == 'national'
        else 'portable FSL/NZSC soil vector',
        class_field=settings['class_field'],
        mapping_mm_per_h=settings['mapping_mm_h'],
        parameter_evidence=settings['parameter_evidence'],
        exponential_decay_depth_m=settings['exponential_decay_depth_m'],
        class_histogram=result.class_histogram,
        source_code_labels=result.source_code_labels,
        uncovered_fill_method=result.uncovered_fill_method,
        uncovered_fill_rates_mm_per_h=result.uncovered_fill_rates_mm_per_h,
        uncovered_policy=selected_policy,
        extrapolation_note='Coverage gaps are explicit model assumptions, not measured soil values',
    )
    fields = dict(
        infiltration_initial_rate_m_per_s=result.initial_rate_m_per_s,
        infiltration_final_rate_m_per_s=result.final_rate_m_per_s,
        infiltration_source_code=result.source_class_code,
        infiltration_provenance=provenance,
    )
    return fields, settings['exponential_decay_depth_m'], dict(mode='exponential', provenance=provenance)


def select_terrain(*, root: Path, manifest: dict, grid, raw: np.ndarray, use_conditioned: bool) -> tuple:
    if not use_conditioned:
        return raw, dict(mode='source_aggregation', changed_active_cells=0)
    from floodwarp.nz.catalogue import extract_window

    if 'conditioned_terrain' not in manifest:
        raise ValueError('No source-backed conditioned terrain product is supplied')
    import rasterio

    record = next(record for record in manifest['assets'] if record['role'] == 'conditioned_terrain')
    with rasterio.open(resolve_asset(root=root, relative=record['path'])) as source:
        bounds = list(source.bounds)
    tiled = dict(manifest, assets=[dict(record, role='terrain', bounds=bounds)])
    values = extract_window(root=root, manifest=tiled, bounds=grid.bounds, active=grid.mask)
    delta = values[grid.mask].astype(float) - raw[grid.mask].astype(float)
    return values, dict(
        mode='precomputed_conditioned_terrain',
        **manifest['conditioned_terrain'],
        source_sha256=record['sha256'],
        changed_active_cells=int(np.count_nonzero(delta)),
        minimum_change_m=float(delta.min()),
        maximum_change_m=float(delta.max()),
    )
