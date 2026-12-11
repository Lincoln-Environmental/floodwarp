"""Exact finite-stock suspended/bed exchange for a frozen water depth."""

from __future__ import annotations

from typing import Any

import numpy as np


def local_exchange(
    suspended: np.ndarray,
    bed: np.ndarray,
    water: np.ndarray,
    settling_volume_rate: np.ndarray,
    potential_erosion_rate: np.ndarray,
    duration: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate simultaneous settling and finite-bed erosion exactly.

    For positive water, S' = e - k S and B' = -S', until B reaches zero.
    At an empty bed the actual erosion cannot exceed instantaneous deposition.
    Thus freshly deposited material may be re-eroded without inventing stock.
    Dry cells transfer their complete suspended residue to the bed and do not
    erode. No concentration clipping is used.

    :param suspended: Nonnegative suspended masses in kg per cell.
    :param bed: Nonnegative bed masses in kg per cell.
    :param water: Physical water volumes in m3 per cell.
    :param settling_volume_rate: Settling velocity times concentration factor
        times horizontal cell area, m3/s.
    :param potential_erosion_rate: Unconstrained erosion rate, kg/s per cell.
    :param duration: Nonnegative exchange duration in seconds.
    """
    total = suspended + bed
    next_suspended = suspended.copy()
    next_bed = bed.copy()
    erosion = np.zeros_like(suspended)
    deposition = np.zeros_like(suspended)
    dry = water == 0.0
    next_suspended[dry] = 0.0
    next_bed[dry] = total[dry]
    deposition[dry] = suspended[dry]
    wet = ~dry
    k = np.zeros_like(water)
    np.divide(settling_volume_rate, water, out=k, where=wet)
    pure = wet & (k == 0.0)
    erosion[pure] = np.minimum(potential_erosion_rate[pure] * duration, bed[pure])
    next_suspended[pure] = suspended[pure] + erosion[pure]
    next_bed[pure] = bed[pure] - erosion[pure]
    active = wet & (k > 0.0)
    if np.any(active):
        ka = k[active]
        s0 = suspended[active]
        b0 = bed[active]
        inventory = total[active]
        rate = potential_erosion_rate[active]
        argument = ka * duration
        removed_fraction = -np.expm1(-argument)
        response = removed_fraction / ka
        s1 = s0 * np.exp(-argument) + rate * response
        eroded = rate * duration
        # The log1p expression remains accurate near the depletion threshold.
        depletable = rate > ka * inventory
        hit = np.full_like(ka, np.inf)
        hit[depletable] = (
            np.log1p(
                ka[depletable]
                * b0[depletable]
                / (rate[depletable] - ka[depletable] * inventory[depletable])
            )
            / ka[depletable]
        )
        exhausted = depletable & (hit <= duration)
        eroded[exhausted] = rate[exhausted] * hit[exhausted] + ka[
            exhausted
        ] * inventory[exhausted] * (duration - hit[exhausted])
        s1[exhausted] = inventory[exhausted]
        # A finite-stock bound is a physical constraint on the exchange itself.
        # It also keeps the rounded closed-form value from exceeding total mass.
        s1 = np.minimum(s1, inventory)
        integral_remainder = duration - response
        small = argument < 1.0e-3
        x = argument[small]
        integral_remainder[small] = (
            duration
            * x
            * (
                0.5
                + x * (-1.0 / 6.0 + x * (1.0 / 24.0 + x * (-1.0 / 120.0 + x / 720.0)))
            )
        )
        deposited = s0 * removed_fraction + rate * integral_remainder
        deposited[exhausted] = eroded[exhausted] - b0[exhausted]
        next_suspended[active] = s1
        next_bed[active] = inventory - s1
        erosion[active] = eroded
        deposition[active] = deposited
    return next_suspended, next_bed, erosion, deposition


def cell_field(values: Any, shape: tuple[int, int, int], name: str) -> np.ndarray:
    """Copy a nonnegative scalar, 2D surface field or 3D one-layer field.

    :param values: Scalar or matching field values.
    :param shape: Required one-layer transport shape.
    :param name: Parameter name for validation errors.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.shape == shape[1:]:
        array = array[None, ...]
    if array.ndim == 0:
        result = np.full(shape, array.item(), dtype=np.float64)
    elif array.shape == shape:
        result = array.copy()
    else:
        raise ValueError(f"{name} must be a scalar or a matching surface cell field.")
    if np.any(~np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result.reshape(-1)
