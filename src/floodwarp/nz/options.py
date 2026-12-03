"""Opt-in final-event channel roughness and surveyed circular culvert inputs."""

from pathlib import Path
import numpy as np


def apply_channel_roughness(values, active, confirmed, channel_n):
    result = values.copy()
    if channel_n is None:
        return result, dict(enabled=False, cells=0)
    channel_n = float(channel_n)
    if not np.isfinite(channel_n) or channel_n <= 0:
        raise ValueError('Channel Manning n must be finite and positive')
    if confirmed is None or confirmed.shape != active.shape:
        raise ValueError('Channel roughness needs the verified hydraulic confirmed-channel raster')
    mask = active & confirmed
    result[mask] = channel_n
    return result, dict(
        enabled=True,
        manning_n=channel_n,
        cells=int(mask.sum()),
        rule='Active hydraulically confirmed cells only; other LUCAS values preserved',
    )


def import_culverts(path, grid, bed, vertical_datum):
    import pyogrio
    from floodfm_terrain.prep.structures import import_structures, map_structures_to_grid
    from floodwarp.nz.manifest import checksum

    path = Path(path).expanduser().resolve()
    fields = set(pyogrio.read_info(path)['fields'])
    required = {
        'id',
        'type',
        'shape',
        'diameter_m',
        'inlet_invert_m',
        'outlet_invert_m',
        'length_m',
        'manning_n',
        'entrance_loss_coefficient',
        'exit_loss_coefficient',
        'one_way',
        'maximum_discharge_m3s',
        'vertical_datum',
    }
    if required - fields:
        raise ValueError(f'Culvert line layer is missing fields: {sorted(required - fields)}')
    mapping = {field: field for field in required | ({'invert_source'} & fields)}
    records = import_structures(path, field_mapping=mapping)
    for record in records:
        record.setdefault('invert_source', 'supplied_by_user; accuracy not independently verified')
    if not records:
        raise ValueError('Enabled culvert source contains no features')
    if any(record['vertical_datum'] != vertical_datum for record in records):
        raise ValueError('Culvert invert elevations must declare the DEM vertical datum')
    if any(record['type'] != 'culvert' or record['shape'] != 'circular' for record in records):
        raise ValueError('FV1 supports surveyed circular culverts only; bridges and weirs are unsupported')
    mapped = map_structures_to_grid(
        records,
        x_coords=grid.bounds[0] + (np.arange(grid.mask.shape[1]) + 0.5) * grid.dx,
        y_coords=grid.bounds[3] - (np.arange(grid.mask.shape[0]) + 0.5) * grid.dy,
        dx=grid.dx,
        dy=grid.dy,
        active_mask=grid.mask,
        bed_elevation=bed,
    )
    return mapped, dict(
        enabled=True,
        count=len(mapped),
        source=str(path),
        sha256=checksum(path=path),
        vertical_datum=vertical_datum,
        assumption='Supplied invert levels; no automatic culvert or invert inference',
    )


def adapt_culverts(structures, terrain):
    from floodwarp.full_swe_culverts import validate_culvert_definitions

    records = []
    names = (
        'id',
        'type',
        'shape',
        'diameter_m',
        'inlet_invert_m',
        'outlet_invert_m',
        'length_m',
        'manning_n',
        'entrance_loss_coefficient',
        'exit_loss_coefficient',
        'one_way',
    )
    for source in structures:
        if source.get('type') != 'culvert' or source.get('shape') != 'circular':
            raise ValueError('FV1 adapter supports circular culverts only')
        record = {name: source[name] for name in names}
        for end in ('inlet', 'outlet'):
            record[end + '_row'] = terrain.active.shape[0] - 1 - source[end + '_row']
            record[end + '_col'] = source[end + '_col']
        record['max_discharge_m3_s'] = source['maximum_discharge_m3s']
        records.append(record)
    canonical, _, _ = validate_culvert_definitions(
        structures=records, ny=terrain.active.shape[0], nx=terrain.active.shape[1], active=terrain.active
    )
    return tuple(canonical)
