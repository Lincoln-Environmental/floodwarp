"""Stop an isolated UI worker if its server disappears without closing normally."""

import json
import os
from pathlib import Path
import sys
from threading import Thread

from floodwarp.nz.manifest import write_document


def wait_for_disconnect(*, descriptor: int, status_path: Path | None) -> None:
    """Observe EOF on the server-owned pipe for this worker.

    :param descriptor: Read end of the worker's private standard-input pipe.
    :param status_path: Durable job record to update before exiting.
    """
    os.read(descriptor, 1)
    try:
        if status_path is not None:
            status = json.loads(status_path.read_text())
            if status.get('state') not in ('completed', 'failed', 'stopped'):
                reason = 'Lost connection to the local FloodWarp server'
                status.update(state='failed', error=reason, message=reason)
                write_document(path=status_path, document=status)
    finally:
        os._exit(1)


def watch_server(*, status_path: Path | None) -> None:
    """Arm the worker's server-disconnect check.

    :param status_path: Hydraulic or NZ preparation status file.
    """
    Thread(target=wait_for_disconnect, kwargs=dict(descriptor=sys.stdin.fileno(), status_path=status_path),
           daemon=True).start()
