"""Native 1 m extraction and unchanged FloodFM hydraulic recovery using FV1."""

from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import shutil
import time
import numpy as np

from floodwarp.nz.hydraulic_engine import FV1Diagnostic
from floodwarp.nz.manifest import role_path, write_document, checksum
from floodwarp.nz.progress import preparation_progress


def recovery_config(device):
    from floodfm_terrain.prep.hydrology import HydraulicTerrainConfig
    from floodfm_terrain.prep.channel_recovery import ChannelRecoveryConfig

    return HydraulicTerrainConfig(
        enabled=True,
        hydraulic_solver_factory=FV1Diagnostic,
        channel_detection_method='hydraulic_conveyance',
        flow_analysis_buffer_m=100.0,
        hydraulic_diagnostic_device=device,
        hydraulic_diagnostic_track_absolute_face_volumes=True,
        stop_at_throughflow_window=True,
        channel_recovery=ChannelRecoveryConfig(enabled=True),
    )


def prepare_native_terrain(*, root, manifest, grid, output, device, cache_only=False):
    from floodfm_terrain.prep.terrain import TerrainConfig
    from floodwarp.nz.terrain_memory import prepare_terrain_bounded as prepare_terrain

    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    hydro = recovery_config(device=device)
    parameters = asdict(hydro)
    parameters['hydraulic_solver_factory'] = 'floodwarp.nz.hydraulic_engine.FV1Diagnostic'
    identity = dict(
        schema=2,
        engine='FloodWarp FV1 exact signed face transport',
        parameters=parameters,
        execution_policy='current FloodWarp sparse FV1 diagnostic',
        grid=dict(
            bounds=list(grid.bounds),
            shape=list(grid.mask.shape),
            resolution_m=grid.dx,
            mask=hashlib.sha256(grid.mask.tobytes()).hexdigest(),
        ),
        sources=[r for r in manifest['assets'] if r['role'] == 'terrain'],
        source_revision=manifest['source_revision'],
    )
    import floodfm_terrain.prep.hydrology as dependency_hydrology
    import floodfm_terrain.prep.terrain as dependency_terrain
    import floodfm_terrain.prep.channel_recovery as dependency_recovery

    identity['implementation'] = {
        p.name: checksum(path=p)
        for p in (
            Path(__file__),
            Path(__file__).with_name('hydraulic_engine.py'),
            Path(__file__).with_name('terrain_memory.py'),
            Path(dependency_hydrology.__file__),
            Path(dependency_terrain.__file__),
            Path(dependency_recovery.__file__),
            # Include native solver/kernel helpers loaded dynamically by FV1.
            *sorted(Path(__file__).parent.parent.glob('*.py')),
        )
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = output.parents[1] / 'corrected_terrain_cache' / key
    started = time.perf_counter()
    if (cache / 'complete.json').exists():
        document = json.loads((cache / 'complete.json').read_text())
        for name, digest in document['checksums'].items():
            if checksum(path=cache / name) != digest:
                raise ValueError('Corrected terrain cache checksum mismatch')
        shutil.copytree(cache, output / 'terrain_qa', dirs_exist_ok=True)
        with np.load(cache / 'fields.npz') as fields:
            bed = fields['bed'].copy()
        return bed, dict(
            document['summary'], cache_hit=True, cache_key=key, lookup_seconds=time.perf_counter() - started
        )
    if cache_only:
        raise ValueError(
            'No validated corrected-terrain cache matches this complete source/configuration identity'
        )
    preparation_progress(
        'native_extraction',
        'Extracting and checking active 1 m LiDAR coverage before the hydraulic diagnostic',
    )
    extraction_started = time.perf_counter()
    raw = prepare_terrain(
        model_grid=grid,
        config=TerrainConfig(
            backend='netcdf',
            nc_path=role_path(root=root, manifest=manifest, role='terrain'),
            aggregation_method='mean',
        ),
        require_primary_coverage=True,
    )
    extraction_seconds = time.perf_counter() - extraction_started
    preparation_progress(
        'hydraulic_correction',
        'Extracting native LiDAR; running the standard exact-window FV1 diagnostic and bounded native channel recovery',
        diagnostic_window_s=hydro.throughflow_window_s,
    )
    result = prepare_terrain(
        model_grid=grid,
        config=TerrainConfig(
            backend='netcdf',
            nc_path=role_path(root=root, manifest=manifest, role='terrain'),
            aggregation_method='mean',
            retain_subgrid_geometry=True,
            hydraulic_conditioning=hydro,
        ),
    )
    if np.any(grid.mask & ~np.isfinite(result.elevation)):
        raise ValueError('Missing native LiDAR inside the active hydraulic domain; fallback is disabled')
    # The pinned terrain package retains this historical Overlander label;
    # the injected diagnostic above used accepted FloodWarp FV1 face fluxes.
    result.hydrology_diagnostics['flow_direction_method'] = 'floodwarp_fv1_face_transport'
    result.hydrology_diagnostics['hydraulic_engine'] = 'FloodWarp FV1'
    qa = output / 'terrain_qa'
    qa.mkdir(parents=True, exist_ok=True)
    actual_correction = np.maximum(raw.elevation - result.elevation, 0.0)
    names = dict(
        raw_dem=raw.elevation,
        corrected_dem=result.elevation,
        correction_depth=actual_correction,
        confirmed_channels=result.hydraulic_confirmed_channel_mask,
        window_throughflow=result.cumulative_net_window_throughflow_m3,
        obstruction_mask=result.channel_recovery_obstruction_mask,
    )
    for name, values in names.items():
        if values is not None:
            write_tile(
                path=qa / (name + '.tif'),
                values=np.where(grid.mask, values, np.nan).astype(np.float32),
                bounds=grid.bounds,
                resolution_m=grid.dx,
                epsg=grid.epsg,
                vertical_datum=manifest['vertical_datum'],
                quantity=name,
            )
    np.savez_compressed(qa / 'fields.npz', bed=result.elevation)
    summary = dict(
        method='FloodFM hydraulic_conveyance plus bounded native channel recovery',
        engine='FloodWarp FV1',
        corrected=True,
        cache_hit=False,
        cache_key=key,
        hydraulic_preparation_seconds=time.perf_counter() - started,
        native_extraction_seconds=extraction_seconds,
        diagnostic_window_s=hydro.throughflow_window_s,
        parameters=parameters,
        maximum_correction_m=float(np.nanmax(actual_correction[grid.mask])),
        diagnostics=result.hydrology_diagnostics,
        native_fill_stats=result.provenance_fill_stats,
        note='Exact-window variant; no recession or LI peak-discharge equivalence is claimed',
    )
    checksums = {p.name: checksum(path=p) for p in qa.iterdir() if p.is_file()}
    from floodfm_data.model import _json_safe

    document = _json_safe(dict(identity=identity, summary=summary, checksums=checksums))
    write_document(path=qa / 'complete.json', document=document)
    cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(qa, cache)
    return result.elevation, document['summary']


def write_tile(
    *,
    path: Path,
    values: np.ndarray,
    bounds: tuple,
    resolution_m: float,
    epsg: int,
    vertical_datum: str,
    quantity: str,
) -> None:
    import rasterio
    from rasterio.transform import from_origin

    temporary = path.with_suffix('.tmp.tif')
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        temporary,
        'w',
        driver='GTiff',
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype='float32',
        crs=f'EPSG:{epsg}',
        transform=from_origin(west=bounds[0], north=bounds[3], xsize=resolution_m, ysize=resolution_m),
        nodata=np.nan,
        compress='deflate',
        tiled=True,
    ) as target:
        target.write(values.astype(np.float32), 1)
        target.update_tags(vertical_datum=vertical_datum, quantity=quantity)
    temporary.replace(path)
