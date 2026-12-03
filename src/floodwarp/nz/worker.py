"""Isolated data-preparation and terrain reads for the local UI."""

import json
from pathlib import Path
import sys
import traceback


def read_terrain_store(*, request):
    from floodfm_terrain.store import NetCDFStore
    from netCDF4 import Dataset
    import numpy as np

    path = Path(request["path"])
    with Dataset(path, mode="r") as dataset:
        if not {"elevation_scaled", "dx", "dy", "ulx", "lry"}.issubset(dataset.variables):
            raise ValueError("This file is not a tiled New Zealand DEM")
        if "topology only" in str(getattr(dataset, "source_role", "")).lower():
            raise ValueError("This file is marked as routing terrain only. Choose a hydraulic DEM")
        dx = abs(float(dataset["dx"][...]))
        datum = getattr(dataset, "vertical_datum", None)
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("Invalid spacing in the tiled DEM")
    with NetCDFStore(path=path, expected_resolution_m=dx) as store:
        west, south = float(store.ulx.min()), float(store.lry.min())
        east, north = float(store.right.max()), float(store.top.max())
        for origins in ((store.ulx - west) / dx, (north - store.top) / store.dy):
            if not np.allclose(origins, np.rint(origins), rtol=0, atol=1e-7):
                raise ValueError("Tiled DEM cells do not share one grid origin")
        if "bounds" in request:
            window = store.read_window(bounds=request["bounds"])
            np.save(file=request["target"], arr=window.elevation, allow_pickle=False)
            return dict(tiles=list(window.source_ids))
        return dict(
            crs="EPSG:2193",
            bounds=[west, south, east, north],
            shape=[round((north - south) / store.dy), round((east - west) / dx)],
            transform=[dx, 0, west, 0, -store.dy, north, 0, 0, 1],
            cell_size=[dx, store.dy],
            vertical_datum=datum,
        )


def run_job(*, directory):
    from floodwarp.nz.manifest import write_document
    from floodwarp.nz.progress import preparation_progress
    from floodwarp.nz.workflow import delineate_selection, prepare_selection

    request = json.loads((directory / 'request.json').read_text())
    action = request['action']
    try:
        if action == 'snap':
            from floodwarp.nz.national import stream_candidates

            preparation_progress('stream_screening', 'Checking nearby stream outlets on the routing DEM')
            result = stream_candidates(
                root=request['root'],
                point=request['point'],
                radius_m=request['snap_radius_m'],
                threshold_m2=request['stream_threshold_m2'],
                cache=Path(request['output_parent']) / 'stream_cache',
                resolution_m=float(request.get('routing_resolution_m', 10.0)),
            )
        elif action == 'delineate':
            result = delineate_selection(request=request)
        elif action == 'prepare':
            plan = prepare_selection(request=request)
            write_document(path=directory / 'plan.json', document=plan)
            result = {
                name: plan[name]
                for name in (
                    'preflight',
                    'domain_geojson',
                    'contributing_geojson',
                    'event',
                    'coverage',
                    'qa_warnings',
                )
            }
        else:
            raise ValueError('Unknown NZ preparation task')
        write_document(path=directory / 'response.json', document=result)
        write_document(
            path=directory / 'status.json',
            document=dict(state='completed', phase=action, message='Ready for review'),
        )
    except Exception as error:
        traceback.print_exc()
        write_document(
            path=directory / 'status.json',
            document=dict(state='failed', phase=action, message=f'{type(error).__name__}: {error}'),
        )


def main(*, arguments):
    from floodwarp.nz.dependency import verify_dependency

    verify_dependency()
    action, *options = arguments
    if action == 'job':
        run_job(directory=Path(options[0]))
    elif action == 'bootstrap':
        from floodwarp.nz.manifest import write_document
        from floodwarp.nz.workflow import bootstrap_dataset

        source, result, cache = options
        write_document(path=Path(result), document=bootstrap_dataset(source=source, cache=Path(cache)))
    elif action == 'terrain':
        print(json.dumps(read_terrain_store(request=json.loads(options[0])), allow_nan=False))
    else:
        raise ValueError('Unknown NZ worker action')


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[-1:] == ['--owned']:
        arguments.pop()
        from floodwarp.ui_worker_owner import watch_server
        status_path = Path(arguments[1]) / 'status.json' if arguments[0] == 'job' else None
        watch_server(status_path=status_path)
    main(arguments=arguments)
