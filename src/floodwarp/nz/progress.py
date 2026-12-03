"""Preparation subprocess progress, separate from flood-event status."""

import os
from pathlib import Path
import time
from floodwarp.nz.manifest import write_document


def preparation_progress(phase, message, **details):
    print(f'[{phase}] {message}', flush=True)
    target = os.environ.get('FLOODWARP_PREP_STATUS')
    if target:
        write_document(
            path=Path(target),
            document=dict(state='running', phase=phase, message=message, updated=time.time(), **details),
        )
