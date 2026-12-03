"""Installed-wheel UI launch and real worker run, outside the source checkout."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import Thread
import tempfile
import time
from urllib.request import Request, urlopen

import floodwarp
from floodwarp.ui import make_server
from floodwarp.ui_runner import RunConfig


def get_json(*, url, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Installed UI smoke check timed out')
    with urlopen(url=url, timeout=remaining) as response:
        return json.load(fp=response)


def post_json(*, url, value, token, deadline):
    request = Request(url=url, data=json.dumps(value).encode(),
        headers={'Content-Type': 'application/json', 'X-FloodWarp-Token': token})
    return get_json(url=request, deadline=deadline)


def verify_interface(*, duration, interval, timeout_s, device='cpu'):
    """Launch an installed UI worker on the selected device.

    :param duration: Simulated seconds through the final output.
    :param interval: Diagnostic interval in seconds.
    :param timeout_s: Wall-clock deadline.
    :param device: Explicit CPU or CUDA device.
    """
    assets = Path(floodwarp.__file__).parent/'ui_assets/example'
    with tempfile.TemporaryDirectory(prefix='floodwarp-installed-ui-') as directory:
        output = Path(directory)
        server = make_server(port=0, initial_directory=output)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}'
            deadline = time.monotonic() + timeout_s
            bootstrap = get_json(url=url+'/bootstrap', deadline=deadline)
            config = RunConfig(dem=str(assets/'dem.tif'), rainfall_csv=str(assets/'rainfall.csv'),
                output_parent=str(output), vertical_datum='local', device=device, duration_s=duration,
                interval_s=interval, domain_mode='raster', domain=str(assets/'domain.tif'))
            review = post_json(url=url+'/validate', value=asdict(config), token=bootstrap['token'], deadline=deadline)
            assert review['summary']['device'] == device
            post_json(url=url+'/run-reviewed', value={'review_id': review['review_id']}, token=bootstrap['token'], deadline=deadline)
            while True:
                status = get_json(url=url+'/status', deadline=deadline)
                if status['state'] in ('completed', 'failed'):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('UI worker did not finish')
                time.sleep(.1)
            assert status['state'] == 'completed', status
            assert status['time_s'] == duration
            assert (Path(status['output'])/'maximum_depth.tif').is_file()
            print(json.dumps(dict(launch='installed local server and worker', module=floodwarp.__file__, status=status)))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10.)


if __name__ == "__main__":
    duration = 73.
    interval = 30.
    timeout_s = 180.
    device = os.environ.get('FLOODWARP_SMOKE_DEVICE', 'cpu')
    verify_interface(duration=duration, interval=interval, timeout_s=timeout_s, device=device)
