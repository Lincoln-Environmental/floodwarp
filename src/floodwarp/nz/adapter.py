"""Exact PreparedFloodModel -> supported FloodWarp inputs, without solver changes."""

from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np
from floodwarp.inputs import terrain_from_array, boundary_faces, validate_boundaries, write_raster
from floodwarp.nz.manifest import write_document, checksum


@dataclass(frozen=True)
class AdaptedInputs:
    terrain: object
    roughness: np.ndarray
    times_s: np.ndarray
    rates_m_s: np.ndarray
    multiplier: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    stage_x: np.ndarray
    stage_y: np.ndarray
    exponential_soil: dict | None
    source_hash: str
    convention: str
    stage_series_x: tuple | None = None
    stage_series_y: tuple | None = None
    structures: tuple = ()


def adapt_model(
    *,
    prepared,
    boundary: dict,
    vertical_datum: str,
    datum_evidence: str,
    rainfall_end: str,
    exponential_decay_depth_m=None,
) -> AdaptedInputs:
    if not vertical_datum or not datum_evidence:
        raise ValueError('Explicit vertical datum and its evidence are required')
    if prepared.inflows or prepared.green_ampt_ks_m_per_s is not None:
        raise ValueError('Inflows and Green-Ampt require a separate input adapter')
    if prepared.boundaries and prepared.boundaries != tuple(boundary.get('source_records', [])):
        raise ValueError('Prepared boundary records require an explicit matching source_records declaration')
    if rainfall_end not in ('finite_support', 'zero_node'):
        raise ValueError('Declare the original rainfall recession convention')
    if rainfall_end == 'zero_node' and prepared.rainfall.node_rates_m_per_s[-1] != 0:
        raise ValueError('zero_node convention requires an original final zero node')
    grid = prepared.grid
    terrain = terrain_from_array(
        elevation=prepared.bed_elevation,
        active=prepared.active_mask,
        dx=grid.dx,
        dy=grid.dy,
        row_order='north_to_south',
        vertical_datum=vertical_datum,
        crs=f'EPSG:{grid.epsg}',
    )
    from pyproj import CRS

    terrain.metadata.update(
        crs=CRS.from_epsg(code=grid.epsg).to_wkt(),
        transform=[grid.dx, 0.0, grid.bounds[0], 0.0, -grid.dy, grid.bounds[3], 0.0, 0.0, 1.0],
        datum_evidence=datum_evidence,
    )
    roughness = prepared.manning_n[::-1].astype(np.float64)
    times = prepared.rainfall.node_times_s.copy()
    rates = prepared.rainfall.node_rates_m_per_s.copy()
    integral = float(np.trapezoid(y=rates, x=times))
    multiplier = np.ones(shape=terrain.active.shape, dtype=np.float64)
    if prepared.rainfall_event_depth_m is not None:
        depths = prepared.rainfall_event_depth_m[::-1].astype(np.float64)
        if integral <= 0:
            raise ValueError('Spatial event depths require a positive temporal event integral')
        multiplier = depths / integral
        mask = (
            prepared.active_mask if prepared.rainfall_active_mask is None else prepared.rainfall_active_mask
        )
        multiplier[~mask[::-1]] = 0.0
        if not np.isfinite(multiplier[terrain.active]).all() or np.any(multiplier[terrain.active] < 0):
            raise ValueError('Invalid spatial rainfall depths')
    qx, qy = boundary_faces(terrain=terrain)
    sx, sy = np.zeros_like(a=qx, dtype=float), np.zeros_like(a=qy, dtype=float)
    if boundary.get('row_order') != 'south_to_north' or not boundary.get('assumption'):
        raise ValueError('Explicit face orientation and boundary assumption are required')
    if not boundary.get('faces'):
        raise ValueError('Explicit hydraulic boundary faces are required; no implicit open edges')
    seen = set()
    for face in boundary['faces']:
        allowed = {'axis', 'row', 'col', 'type', 'stage_m', 'vertical_datum', 'source_id', 'source', 'notes'}
        if set(face) - allowed:
            raise ValueError(
                'Unsupported hydraulic boundary fields; time-varying conditions require a verified adapter'
            )
        axis, row, col, kind = face['axis'], face['row'], face['col'], face['type']
        if axis not in ('qx', 'qy') or kind not in ('closed', 'free', 'stage'):
            raise ValueError('Unsupported boundary record')
        codes, stages = (qx, sx) if axis == 'qx' else (qy, sy)
        if (
            not isinstance(row, int)
            or not isinstance(col, int)
            or not (0 <= row < codes.shape[0] and 0 <= col < codes.shape[1])
        ):
            raise ValueError('Boundary face index outside grid')
        key = (axis, row, col)
        if key in seen or codes[row, col] != 1:
            raise ValueError('Duplicate boundary or face is not a domain interface')
        seen.add(key)
        codes[row, col] = {'closed': 1, 'free': 2, 'stage': 3}[kind]
        if kind == 'stage':
            if face.get('vertical_datum') != vertical_datum or not np.isfinite(face.get('stage_m', np.nan)):
                raise ValueError('Stage value and matching vertical datum required')
            stages[row, col] = face['stage_m']
    validate_boundaries(terrain=terrain, qx=qx, qy=qy)
    soil = None
    if prepared.infiltration_initial_rate_m_per_s is not None:
        if exponential_decay_depth_m is None:
            raise ValueError('Prepared package has f0/k but no decay depth; supply documented fd explicitly')
        fd = np.asarray(exponential_decay_depth_m, dtype=float)
        if fd.ndim == 0:
            fd = np.full(shape=terrain.active.shape, fill_value=float(fd))
        elif fd.shape == prepared.active_mask.shape:
            fd = fd[::-1].copy()
        else:
            raise ValueError('Decay depth must be scalar or north-first model shape')
        if not np.isfinite(fd[terrain.active]).all() or np.any(fd[terrain.active] <= 0):
            raise ValueError('Exponential decay depth must be positive')
        soil = dict(
            f0=prepared.infiltration_initial_rate_m_per_s[::-1].astype(float),
            fd=fd,
            conductivity=prepared.infiltration_final_rate_m_per_s[::-1].astype(float),
        )
    series = {}
    for axis, nodes in boundary.get('stage_series', {}).items():
        if axis not in ('qx', 'qy') or nodes.get('vertical_datum') != vertical_datum:
            raise ValueError('Stage series axis/datum mismatch')
        from floodwarp.model import series_values

        values = series_values(series=(nodes['times_s'], nodes['stages_m']), name='reviewed stage')
        if not np.any((qx if axis == 'qx' else qy) == 3):
            raise ValueError('Stage series requires stage faces')
        series[axis] = values
    from floodwarp.nz.options import adapt_culverts

    structures = (
        adapt_culverts(structures=prepared.structures, terrain=terrain) if prepared.structures else ()
    )
    return AdaptedInputs(
        terrain=terrain,
        roughness=roughness,
        times_s=times,
        rates_m_s=rates,
        multiplier=multiplier,
        qx=qx,
        qy=qy,
        stage_x=sx,
        stage_y=sy,
        exponential_soil=soil,
        source_hash=prepared.model_hash(),
        convention=rainfall_end,
        stage_series_x=series.get('qx'),
        stage_series_y=series.get('qy'),
        structures=structures,
    )


def write_ui_inputs(
    *,
    adapted: AdaptedInputs,
    output: Path,
    duration_s: float,
    device: str,
    source_package: Path,
    boundary: dict,
):
    from floodwarp.ui_runner import RunConfig

    if duration_s < adapted.times_s[-1]:
        raise ValueError('Run duration cannot truncate the design event')
    output.mkdir(parents=True, exist_ok=True)
    fields = dict(
        dem=adapted.terrain.elevation,
        domain=adapted.terrain.active.astype(float),
        roughness=adapted.roughness,
        multiplier=adapted.multiplier,
    )
    if adapted.exponential_soil:
        fields.update(adapted.exponential_soil)
    for name, values in fields.items():
        if name == 'dem':
            import rasterio
            from affine import Affine

            with rasterio.open(
                output / 'dem.tif',
                'w',
                driver='GTiff',
                height=values.shape[0],
                width=values.shape[1],
                count=1,
                dtype='float64',
                crs=adapted.terrain.metadata['crs'],
                transform=Affine(*adapted.terrain.metadata['transform'][:6]),
                nodata=np.nan,
                compress='deflate',
            ) as target:
                target.write(values[::-1], 1)
                target.update_tags(vertical_datum=adapted.terrain.metadata['vertical_datum'], units='m')
            continue
        write_raster(path=output / f'{name}.tif', terrain=adapted.terrain, values=values, quantity=name)
    with (output / 'rainfall.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'rainfall_m_s'])
        writer.writerows(zip(adapted.times_s, adapted.rates_m_s, strict=True))
    with (output / 'boundaries.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['axis', 'row', 'col', 'type', 'stage_m'])
        for axis, codes, stages in (('qx', adapted.qx, adapted.stage_x), ('qy', adapted.qy, adapted.stage_y)):
            rows, cols = np.where(codes > 1)
            for row, col in zip(rows, cols, strict=True):
                writer.writerow(
                    [
                        axis,
                        int(row),
                        int(col),
                        'free' if codes[row, col] == 2 else 'stage',
                        '' if codes[row, col] == 2 else stages[row, col],
                    ]
                )
    identity = dict(
        prepared_model_hash=adapted.source_hash,
        boundary=boundary,
        vertical_datum=adapted.terrain.metadata['vertical_datum'],
        datum_evidence=adapted.terrain.metadata['datum_evidence'],
        rainfall_end=adapted.convention,
        source_package_files={
            name: checksum(path=source_package / name) for name in ('model_inputs.npz', 'model_inputs.json')
        },
    )
    write_document(path=output / 'adaptation.json', document=identity)
    series = {}
    for axis, nodes in (('qx', adapted.stage_series_x), ('qy', adapted.stage_series_y)):
        if nodes is not None:
            if nodes[0][-1] < duration_s:
                raise ValueError('Stage series must cover the full simulation')
            series[axis] = dict(
                times_s=nodes[0].tolist(),
                stages_m=nodes[1].tolist(),
                vertical_datum=adapted.terrain.metadata['vertical_datum'],
            )
    if series:
        write_document(path=output / 'stage_series.json', document=series)
    culverts_path = ''
    if adapted.structures:
        culverts_path = str(output / 'culverts.json')
        write_document(
            path=Path(culverts_path),
            document=dict(
                vertical_datum=adapted.terrain.metadata['vertical_datum'],
                row_order='south_to_north',
                structures=adapted.structures,
            ),
        )
    return RunConfig(
        culverts_json=culverts_path,
        boundary_series_json=str(output / 'stage_series.json') if series else '',
        dem=str(output / 'dem.tif'),
        rainfall_csv=str(output / 'rainfall.csv'),
        output_parent=str(output.parent),
        vertical_datum=adapted.terrain.metadata['vertical_datum'],
        duration_s=duration_s,
        domain_mode='raster',
        domain=str(output / 'domain.tif'),
        distribution='map',
        multiplier=str(output / 'multiplier.tif'),
        roughness_mode='map',
        roughness_map=str(output / 'roughness.tif'),
        device=device,
        boundary='custom',
        boundary_csv=str(output / 'boundaries.csv'),
        boundary_stage_datum=adapted.terrain.metadata['vertical_datum'],
        rainfall_units='seconds_m_s',
        rainfall_end=adapted.convention,
        interval_s=300.0,
        checkpoint_interval_s=3600.0,
        infiltration_mode='exponential' if adapted.exponential_soil else 'uniform',
        infiltration_map_units='m_s',
        infiltration_f0_map=str(output / 'f0.tif') if adapted.exponential_soil else '',
        infiltration_fd_map=str(output / 'fd.tif') if adapted.exponential_soil else '',
        infiltration_k_map=str(output / 'conductivity.tif') if adapted.exponential_soil else '',
    )
