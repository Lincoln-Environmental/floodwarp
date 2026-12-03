"""Source-backed face policies for inland and coastal receiving water."""

from pathlib import Path
import json
import numpy as np
from floodwarp.nz.manifest import role_path
from floodwarp.inputs import boundary_faces


def load_boundary_policy(*, root: Path, manifest: dict, requested: dict | None) -> dict | None:
    if requested is not None:
        return requested
    if any(record['role'] == 'hydraulic_boundaries' for record in manifest['assets']):
        return json.loads(role_path(root=root, manifest=manifest, role='hydraulic_boundaries').read_text())
    return None


def reviewed_boundaries(*, terrain, grid, policy: dict, domain) -> dict:
    if (
        policy.get('mode') != 'reviewed_faces'
        or not policy.get('source_evidence')
        or not policy.get('assumption')
    ):
        raise ValueError('Reviewed boundaries need source evidence and stated hydraulic assumptions')
    if policy.get('features'):
        policy = spatial_policy(terrain=terrain, policy=policy)
    elif policy.get('grid_hash') != grid.grid_metadata().content_hash():
        raise ValueError('Reviewed boundary geometry does not match this grid')
    if any(kind not in ('coast', 'coastline') for kind in domain.outlet_types):
        if policy.get('receiving_water_representation') not in (
            'prescribed_stage',
            'documented_free_outfall',
        ):
            raise ValueError('Inland outlet requires an explicit receiving-water representation')
        if policy['receiving_water_representation'] == 'prescribed_stage' and not any(
            face['type'] == 'stage' for face in policy.get('faces', [])
        ):
            raise ValueError('Receiving-water policy has no stage faces')
    defaults = boundary_faces(terrain=terrain)
    for face in policy.get('faces', []):
        axis = face['axis']
        if axis not in ('qx', 'qy'):
            raise ValueError('Unknown boundary axis')
        codes = defaults[0 if axis == 'qx' else 1]
        row, col = face['row'], face['col']
        if not (0 <= row < codes.shape[0] and 0 <= col < codes.shape[1]) or codes[row, col] != 1:
            raise ValueError('Reviewed face is not a domain interface')
    return dict(policy, row_order='south_to_north', source_records=list(policy['faces']))


def coastal_boundaries(*, terrain, land_geometry, window_bounds=None):
    """Open land/sea interfaces from LINZ land coverage, retaining closed divides."""
    if land_geometry is None or land_geometry.is_empty:
        raise ValueError('Coastal outlets require the resolved LINZ land geometry')
    from affine import Affine
    from rasterio.features import rasterize

    transform = Affine(*terrain.metadata['transform'][:6])
    ny, nx = terrain.active.shape
    # Include an extra neighbour outside each model edge. Otherwise an inland
    # model edge would be mistaken for sea just because it is outside the grid.
    padded_transform = transform * Affine.translation(-1, -1)
    land = rasterize(
        [(land_geometry, 1)], out_shape=(ny + 2, nx + 2), transform=padded_transform, fill=0, dtype='uint8'
    ).astype(bool)[::-1]
    qx, qy = boundary_faces(terrain=terrain)
    coastal_x = (qx == 1) & (land[1:-1, :-1] != land[1:-1, 1:])
    coastal_y = (qy == 1) & (land[:-1, 1:-1] != land[1:, 1:-1])
    for axis, selected, codes in (('qx', coastal_x, qx), ('qy', coastal_y, qy)):
        rows, cols = np.where(selected)
        if window_bounds is not None:
            x = transform.c + (cols + (0.0 if axis == 'qx' else 0.5)) * terrain.dx
            y = transform.f - (ny - rows - (0.5 if axis == 'qx' else 0.0)) * terrain.dy
            west, south, east, north = window_bounds
            # Clipping edges of the routing source window are not coastlines.
            valid = (
                (x > west + terrain.dx)
                & (x < east - terrain.dx)
                & (y > south + terrain.dy)
                & (y < north - terrain.dy)
            )
            rows, cols = rows[valid], cols[valid]
        codes[rows, cols] = 2
    if not np.any(qx == 2) and not np.any(qy == 2):
        raise ValueError(
            'No LINZ coastal land/sea boundary faces intersect this model; review its receiving-water boundary'
        )
    return qx, qy


def verify_outlet_connectivity(*, active: np.ndarray, boundary: dict) -> dict:
    from scipy.ndimage import label

    labels, count = label(input=active)
    draining = set()
    ny, nx = active.shape
    for face in boundary['faces']:
        if face['type'] == 'closed':
            continue
        row, col = face['row'], face['col']
        cells = ((row, col - 1), (row, col)) if face['axis'] == 'qx' else ((row - 1, col), (row, col))
        for r, c in cells:
            if 0 <= r < ny and 0 <= c < nx and active[r, c]:
                draining.add(int(labels[r, c]))
    undrained = set(range(1, count + 1)) - draining
    if undrained:
        sizes = np.bincount(labels.ravel())
        cells = sorted((int(sizes[i]) for i in undrained), reverse=True)
        raise ValueError(
            f'Hydraulically disconnected active components have no outlet: {len(undrained)} components, cell counts {cells[:20]}. Review inland receiving-water or closed-storage boundaries; no cells have been removed'
        )
    return dict(face_connected_components=count, components_with_outlets=len(draining))


def spatial_policy(*, terrain, policy: dict) -> dict:
    """Map supplied georeferenced boundary records onto exact domain interfaces."""
    from shapely.geometry import shape
    from shapely import points, distance
    from affine import Affine
    from pyproj import CRS

    if int(policy.get('epsg', -1)) != CRS.from_user_input(value=terrain.metadata['crs']).to_epsg():
        raise ValueError('Spatial boundary CRS must match terrain')
    transform = Affine(*terrain.metadata['transform'][:6])
    ny, nx = terrain.active.shape
    defaults = boundary_faces(terrain=terrain)
    result = {}
    series = {}
    for feature in policy['features']:
        geometry = shape(context=feature['geometry'])
        if (
            geometry.is_empty
            or not geometry.is_valid
            or geometry.geom_type not in ('Point', 'LineString', 'MultiLineString')
        ):
            raise ValueError('Boundary feature needs valid source point/line geometry')
        properties = feature['properties']
        tolerance = float(properties['maximum_distance_m'])
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Boundary search tolerance must be finite and positive')
        selected_count = 0
        for axis, codes in (('qx', defaults[0]), ('qy', defaults[1])):
            rows, cols = np.where(codes == 1)
            x = transform.c + (cols + (0.0 if axis == 'qx' else 0.5)) * terrain.dx
            y = transform.f - (ny - rows - (0.5 if axis == 'qx' else 0.0)) * terrain.dy
            selected = distance(a=geometry, b=points(coords=np.column_stack((x, y)))) <= tolerance
            for row, col in zip(rows[selected], cols[selected], strict=True):
                face = dict(axis=axis, row=int(row), col=int(col), type=properties['type'])
                if face['type'] == 'stage':
                    face.update(
                        stage_m=properties.get(
                            'stage_m', properties.get('series', {}).get('stages_m', [None])[0]
                        ),
                        vertical_datum=properties['vertical_datum'],
                    )
                key = (axis, int(row), int(col))
                if key in result and result[key] != face:
                    raise ValueError('Conflicting source boundary features overlap')
                result[key] = face
            if selected.any() and properties.get('series'):
                nodes = dict(properties['series'], vertical_datum=properties['vertical_datum'])
                if axis in series and series[axis] != nodes:
                    raise ValueError(
                        'Independently varying stages on the same axis require a separate native adapter'
                    )
                series[axis] = nodes
            selected_count += int(selected.sum())
        if not selected_count:
            raise ValueError(
                'Source boundary feature does not reach a model interface within its stated tolerance'
            )
    return dict(policy, faces=list(result.values()), stage_series=series)


def coastal_boundary_request(request):
    """Read explicit coastal settings; CSV time is elapsed from simulation start."""
    import csv
    from floodwarp.nz.manifest import checksum
    from floodwarp.model import series_values

    mode = request.get('coastal_boundary_mode', 'free')
    if mode == 'free':
        return None
    if mode not in ('constant', 'time_series'):
        raise ValueError('Choose FREE drainage, a constant coastal level, or a coastal time series')
    datum = request.get('coastal_stage_datum', 'NZVD2016')
    if datum != 'NZVD2016':
        raise ValueError('Coastal levels must already be in NZVD2016; no vertical conversion is applied')
    result = dict(mode='coastal_stage', kind=mode, vertical_datum=datum)
    if mode == 'constant':
        level = float(request.get('coastal_level_m', 0.0))
        if not np.isfinite(level):
            raise ValueError('Constant coastal level must be finite metres in NZVD2016')
        return dict(
            result, level_m=level, source_evidence='User-specified constant coastal level in NZVD2016'
        )
    path = Path(request.get('coastal_series_source', '')).expanduser().resolve()
    if not path.is_file():
        raise ValueError('Choose an existing coastal water-level CSV')
    offset = float(request.get('coastal_series_offset_m', 0.0))
    if not np.isfinite(offset):
        raise ValueError('Coastal time-series offset must be finite metres')
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        header = [name.strip() for name in next(reader, [])]
        time_fields = [name for name in ('time_s', 'time_h') if name in header]
        level_fields = [name for name in ('level_m', 'stage_m') if name in header]
        if len(header) != 2 or len(time_fields) != 1 or len(level_fields) != 1:
            raise ValueError(
                'Coastal CSV needs two columns: time_h,level_m or time_s,level_m (stage_m is also accepted)'
            )
        time_col, level_col = header.index(time_fields[0]), header.index(level_fields[0])
        factor = 3600.0 if time_fields[0] == 'time_h' else 1.0
        times, levels = [], []
        for line, row in enumerate(reader, start=2):
            if not row or not any(value.strip() for value in row):
                continue
            try:
                if len(row) != 2:
                    raise ValueError('expected two values')
                times.append(float(row[time_col]) * factor)
                levels.append(float(row[level_col]) + offset)
            except ValueError as error:
                raise ValueError(f'Invalid coastal CSV row {line}: {error}') from error
    times, levels = series_values(series=(times, levels), name='Coastal time series')
    return dict(
        result,
        times_s=times.tolist(),
        stages_m=levels.tolist(),
        offset_m=offset,
        source=dict(
            path=str(path),
            sha256=checksum(path=path),
            time_column=time_fields[0],
            level_column=level_fields[0],
        ),
        source_evidence=f'User-supplied coastal NZVD2016 CSV: {path.name}; SHA256 {checksum(path=path)}',
    )


def validate_coastal_policy(*, policy, duration_s, vertical_datum):
    if policy is None or policy.get('mode') != 'coastal_stage':
        return
    if policy.get('vertical_datum') != vertical_datum:
        raise ValueError('Coastal level datum must match the terrain vertical datum')
    if policy.get('kind') == 'constant':
        if not np.isfinite(policy['level_m']):
            raise ValueError('Coastal level must be finite')
    elif policy.get('kind') == 'time_series':
        from floodwarp.model import series_values

        times, _ = series_values(series=(policy['times_s'], policy['stages_m']), name='Coastal time series')
        if times[-1] < duration_s:
            raise ValueError(
                f'Coastal time series ends at {times[-1] / 3600:g} h; it must cover the full {duration_s / 3600:g} h simulation'
            )
    else:
        raise ValueError('Unknown coastal level configuration')


def coastal_stage_policy(*, terrain, grid, domain, policy):
    """Apply the specified absolute level to the same source-backed coastal faces."""
    qx, qy = coastal_boundaries(
        terrain=terrain, land_geometry=domain.land_geometry, window_bounds=domain.window_bounds
    )
    level = policy['level_m'] if policy['kind'] == 'constant' else policy['stages_m'][0]
    faces = []
    series = {}
    for axis, codes in (('qx', qx), ('qy', qy)):
        rows, cols = np.where(codes == 2)
        faces.extend(
            dict(
                axis=axis,
                row=int(row),
                col=int(col),
                type='stage',
                stage_m=level,
                vertical_datum=policy['vertical_datum'],
            )
            for row, col in zip(rows, cols, strict=True)
        )
        if rows.size and policy['kind'] == 'time_series':
            series[axis] = dict(
                times_s=policy['times_s'],
                stages_m=policy['stages_m'],
                vertical_datum=policy['vertical_datum'],
            )
    assumption = (
        f'Prescribed constant coastal level {level:g} m NZVD2016 along LINZ coastal interfaces; catchment divides closed.'
        if policy['kind'] == 'constant'
        else f'Prescribed coastal water-level CSV in NZVD2016, linearly interpolated, offset {policy["offset_m"]:+g} m; catchment divides closed.'
    )
    return dict(
        mode='reviewed_faces',
        grid_hash=grid.grid_metadata().content_hash(),
        faces=faces,
        stage_series=series,
        source_evidence=policy['source_evidence'],
        assumption=assumption,
        coastal_configuration=policy,
        receiving_water_representation='prescribed_stage',
    )
