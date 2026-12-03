"""Require complete LINZ shoreline context for receiving-bay delineation."""

from types import FunctionType
import numpy as np


COASTAL_DOMAIN_POLICY = 'linz_receiving_bay_mouth_v3'


def coastline_viewport(*, root, bounds):
    """Return the actual local LINZ polygon boundaries inside the map view."""
    from pathlib import Path
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform
    from floodwarp.nz.manifest import load_manifest, role_path
    from floodwarp.nz.national import unique_source

    root = Path(root).expanduser().resolve()
    if len(bounds) != 4 or not np.isfinite(bounds).all():
        raise ValueError('Supply finite coastline map bounds')
    west, south, east, north = bounds
    if west >= east or south >= north or south < -90 or north > 90:
        raise ValueError('Invalid coastline map bounds')
    if (root / 'manifest.json').is_file():
        manifest = load_manifest(root=root, verify_checksums=False)
        path = role_path(root=root, manifest=manifest, role='coast')
    else:
        path = unique_source(root=root / 'nz_coast_boundary', pattern='*.shp')
    crs = gpd.read_file(path, rows=0).crs
    if crs is None:
        raise ValueError('The local LINZ coastline has no coordinate reference system')
    converter = Transformer.from_crs(4326, crs, always_xy=True)
    source_bounds = converter.transform_bounds(west, south, east, north, densify_pts=21)
    frame = gpd.read_file(path, bbox=source_bounds)
    geographic = Transformer.from_crs(crs, 4326, always_xy=True)
    window = box(west, south, east, north)
    features = []
    for geometry in frame.geometry:
        if geometry is None or geometry.is_empty:
            continue
        # Clip the original boundary, preserving the true shore at the view edge.
        shoreline = transform(geographic.transform, geometry.boundary).intersection(window)
        if not shoreline.is_empty:
            features.append(
                dict(type='Feature', properties=dict(source='LINZ coastline'), geometry=mapping(shoreline))
            )
    return dict(type='FeatureCollection', features=features)


def receiving_system_mask(
    outlet_id,
    coastal_outlet_cells,
    valid_dem_mask,
    primary_outlet_cell,
    resolution_m,
    max_shoreline_distance_m=None,
):
    from floodfm_terrain.prep.catchment import _coastal_receiving_system_mask
    from scipy.ndimage import generate_binary_structure, label

    mask, outlets, record = _coastal_receiving_system_mask(
        outlet_id=outlet_id,
        coastal_outlet_cells=coastal_outlet_cells,
        valid_dem_mask=valid_dem_mask,
        primary_outlet_cell=primary_outlet_cell,
        resolution_m=resolution_m,
        max_shoreline_distance_m=max_shoreline_distance_m,
    )
    if record.get('reason') != 'shoreline reach touches the routing-window edge':
        return mask, outlets, record

    # The dependency expands selected masks touching its window. Retain the
    # incomplete shore component for that check, then let its unchanged bay
    # grouping resolve the contributing basins after expansion.
    components, _ = label(coastal_outlet_cells, structure=generate_binary_structure(2, 2))
    component = int(components.ravel()[primary_outlet_cell])
    shoreline = components == component
    record = dict(
        record,
        selected=True,
        shoreline_context_incomplete=True,
        reason='LINZ receiving shoreline requires routing-window expansion',
    )
    return shoreline, np.flatnonzero(shoreline), record


def coastal_delineator(function, mouth=None):
    """Adapt the dependency's expansion hook without changing D8 routing."""
    namespace = dict(function.__globals__)
    if mouth is None:
        namespace['_coastal_receiving_system_mask'] = receiving_system_mask
    else:
        from shapely.geometry import LineString, Point, box
        from shapely.ops import split
        from shapely import contains_xy

        line = LineString(mouth)
        if not line.is_simple or line.is_empty or line.length == 0:
            raise ValueError('Draw a simple bay-mouth line between the two shores')
        original_masks = namespace['_coast_masks']
        context = {}

        def coast_masks(elevation, bounds, coast_frame):
            result = original_masks(elevation=elevation, bounds=bounds, coast_frame=coast_frame)
            context.update(bounds=bounds, sea=result[4], land=result[3])
            return result

        def bay_mask(
            outlet_id,
            coastal_outlet_cells,
            valid_dem_mask,
            primary_outlet_cell,
            resolution_m,
            max_shoreline_distance_m=None,
        ):
            sea, land = context['sea'], context['land']
            if sea is None or land is None:
                raise ValueError('LINZ coastline is unavailable for the receiving bay')
            if not all(land.covers(Point(coordinate)) for coordinate in (mouth[0], mouth[-1])):
                raise ValueError('Extend both ends of the bay-mouth line onto LINZ land')
            pieces = list(split(sea, line).geoms)
            if len(pieces) <= len(getattr(sea, 'geoms', [sea])):
                raise ValueError('The mouth line must cut across open bay water between two shores')
            west, south, east, north = context['bounds']
            row, col = divmod(primary_outlet_cell, outlet_id.shape[1])
            primary = Point(west + (col + 0.5) * resolution_m, north - (row + 0.5) * resolution_m)
            bay = min(pieces, key=primary.distance)
            if bay.distance(primary) > 2 * resolution_m:
                raise ValueError('The selected stream does not drain to the drawn receiving bay')
            if bay.intersects(box(west, south, east, north).boundary):
                expansion = np.zeros(outlet_id.shape, dtype=bool)
                bx0, by0, bx1, by1 = bay.bounds
                if bx0 <= west:
                    expansion[:, 0] = True
                if bx1 >= east:
                    expansion[:, -1] = True
                if by0 <= south:
                    expansion[-1, :] = True
                if by1 >= north:
                    expansion[0, :] = True
                return (
                    expansion,
                    np.empty(0, dtype=np.int64),
                    dict(
                        enabled=True,
                        selected=True,
                        shoreline_context_incomplete=True,
                        reason='Drawn receiving bay requires complete LINZ shoreline context',
                        outlet_count=0,
                        contributing_area_m2=0.0,
                    ),
                )
            rows, cols = np.where(coastal_outlet_cells)
            coast = np.zeros(outlet_id.shape, dtype=bool)
            coast[rows, cols] = contains_xy(
                bay.buffer(1.5 * resolution_m),
                west + (cols + 0.5) * resolution_m,
                north - (rows + 0.5) * resolution_m,
            )
            if not coast.ravel()[primary_outlet_cell]:
                raise ValueError('The selected stream outlet is outside the enclosed LINZ bay shoreline')
            # The drawn mouth resolves the receiving water explicitly. Select
            # its coastal terminal IDs from the dependency's D8 routing,
            # including island shores and closed raster shoreline components.
            outlets = np.flatnonzero(coast)
            mask = np.asarray(valid_dem_mask, dtype=bool) & np.isin(outlet_id, outlets)
            record = dict(
                enabled=True,
                selected=True,
                shoreline_context_incomplete=False,
                reason='LINZ receiving shoreline enclosed by the drawn bay mouth',
                outlet_count=int(outlets.size),
                contributing_area_m2=float(mask.sum()) * resolution_m**2,
                bay_mouth_coordinates=mouth,
                extent_source='LINZ shoreline enclosed by the user-drawn bay mouth',
            )
            return mask, outlets, record

        namespace['_coast_masks'] = coast_masks
        namespace['_coastal_receiving_system_mask'] = bay_mask
    adapted = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    adapted.__kwdefaults__ = function.__kwdefaults__
    return adapted
