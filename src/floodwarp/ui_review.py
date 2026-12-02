"""Browser previews made from the same prepared fields used by the worker."""
import base64

import numpy as np

from floodwarp.ui_maps import boundary_features, domain_footprint, map_overlay
from floodwarp.ui_runner import terrain_preview


def preparation_review(*, prepared, context=None):
    terrain = prepared.terrain
    fields = [
        ('roughness', prepared.roughness, 'Manning n (s/m⅓)'),
        ('rainfall', prepared.multiplier, 'Rainfall multiplier'),
    ]
    if prepared.exponential_soil is None:
        fields.append(('infiltration', prepared.infiltration * 3.6e6, 'Infiltration capacity (mm/h)'))
    else:
        soil = prepared.exponential_soil
        fields.extend((
            ('infiltration_f0', soil['f0'] * 3.6e6, 'Initial infiltration capacity (mm/h)'),
            ('infiltration_k', soil['conductivity'] * 3.6e6, 'Final infiltration capacity (mm/h)'),
            ('infiltration_fd', soil['fd'], 'Infiltration decay depth (m)'),
        ))
    layers = {
        name: map_overlay(terrain=terrain, values=np.broadcast_to(values, terrain.active.shape),
                          label=label, maximum_size=512)
        for name, values, label in fields
    }
    return dict(
        summary=prepared.summary,
        terrain_png=base64.b64encode(terrain_preview(prepared=prepared)).decode('ascii'),
        terrain_map=map_overlay(terrain=terrain, values=terrain.elevation, label='Terrain elevation (m)'),
        review_layers=layers,
        domain_geojson=domain_footprint(active=terrain.active[::-1], transform=terrain.metadata['transform'],
                                       crs=terrain.metadata['crs']),
        boundary_geojson=boundary_features(terrain=terrain, qx=prepared.qx, qy=prepared.qy,
                                           stage_x=prepared.stage_x, stage_y=prepared.stage_y,
                                           stage_series=prepared.stage_series,
                                           include_closed=True),
        preparation_context=context,
    )
