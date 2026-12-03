"""Grid preparation shared by the Orton Bradley preset and validation controls."""

import numpy as np
from scipy.spatial import cKDTree


def padded(*, a, multiple):
    """Pad at the north and east edges, retaining the southwest grid origin."""
    py, px = (-a.shape[0]) % multiple, (-a.shape[1]) % multiple
    return np.pad(a, [(0, py), (0, px)] + [(0, 0)] * (a.ndim - 2))


def orton_block_mean(*, values, factor):
    values = padded(a=values, multiple=factor)
    ny, nx = values.shape[:2]
    return values.reshape(ny // factor, factor, nx // factor, factor, *values.shape[2:]).mean(axis=(1, 3))


def orton_block_field(*, values, active, fraction, factor, weighted):
    """Average a field over either the active portion or the whole coarse cell."""
    reduced = orton_block_mean(values=np.where(active, values, 0.), factor=factor)
    if weighted:
        return np.divide(reduced, fraction, out=np.zeros_like(fraction), where=fraction > 0.)
    return reduced


def orton_north_stage_faces(*, active, factor, rows, columns):
    """Map fine stage-face centres to the nearest coarse north-facing interface."""
    below = np.pad(active, ((0, 1), (0, 0)))
    above = np.pad(active[1:], ((0, 2), (0, 0)))
    cy, cx = np.nonzero(below & ~above)
    coordinates = np.column_stack(((cy + 1) * factor, (cx + 0.5) * factor))
    shifts, matches = cKDTree(coordinates).query(np.column_stack((rows, columns + 0.5)))
    return cy[matches] + 1, cx[matches], shifts
