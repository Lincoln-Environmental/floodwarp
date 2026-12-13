"""Checks shared by the native hydraulic adjoints in this package."""
import numpy as np


def observation_loss(predictions, targets, weights, cutoff=None):
    """Return the cost and derivative with respect to each prediction.

    Nonnegative inverse standard deviations may be scalar or per observation.
    A positive cutoff in standard deviations selects smooth soft-L1 loss.
    """
    h = np.asarray(predictions, float)
    y = np.asarray(targets, float)
    w = np.asarray(weights, float)
    if (h.ndim != 1 or not h.size or y.shape != h.shape or w.shape not in ((), h.shape)
            or not all(np.isfinite(v).all() for v in (h, y, w)) or np.any(w < 0.)):
        raise ValueError("Expected finite matching targets and nonnegative scalar or per-row weights")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        r = w * (h - y)
        if cutoff is None:
            value, seed = .5 * np.sum(r * r), w * r
        else:
            c = np.asarray(cutoff)
            if c.ndim or c.dtype.kind not in "iuf" or not np.isfinite(c) or c <= 0.:
                raise ValueError("Expected a finite positive scalar soft-L1 cutoff")
            # c² (sqrt(1 + (r/c)²) - 1), rationalized to retain tiny errors.
            scale = float(c) / np.hypot(float(c), r)
            influence = r * scale
            value, seed = np.sum(r * (influence / (1. + scale))), w * influence
    if not np.isfinite(value) or not np.isfinite(seed).all():
        raise ArithmeticError("Nonfinite observation loss or forcing")
    return float(value), seed
