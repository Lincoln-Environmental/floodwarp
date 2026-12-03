"""Private process entry point; launched by the local interface."""
import json
from pathlib import Path
import sys

from floodwarp.ui_runner import RunConfig, execute_run


def run_request(*, request_path, managed_worker=False):
    request = json.loads(request_path.read_text())
    execute_run(config=RunConfig.from_saved(options=request['config']), output=request_path.parent,
                expected_inputs=request['inputs'], expected_signature=request.get('prepared_signature'), managed_worker=managed_worker)


if __name__ == "__main__":
    request_path = Path(sys.argv[1])
    if '--owned' in sys.argv[2:]:
        from floodwarp.ui_worker_owner import watch_server
        watch_server(status_path=request_path.parent / 'status.json')
    run_request(request_path=request_path, managed_worker='--owned' in sys.argv[2:])
