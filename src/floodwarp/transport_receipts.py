# SPDX-License-Identifier: AGPL-3.0-only
"""Owned accepted-step water receipts for native passive transport.

API version 1 is added against FloodWarp source revision
86e25685822092cde43e804733149b8ef8dbc2e9. Arrays use south-to-north rows;
positive face volumes point east or north. Source and face receipts contain
the amounts actually accepted after availability and draining limiters.

FV2 Runge--Kutta stages are quadrature evaluations, not consecutive physical
time intervals. They remain separate below so a consumer can detect reversals
instead of replacing two opposing transfers with their net volume.
Hancock has one accepted midpoint evaluation with unit quadrature weight,
bracketed by two source half-steps. Its predictor is not a water transfer.
"""

from dataclasses import dataclass

import numpy as np

TRANSPORT_RECEIPT_API = 1
TRANSPORT_SOURCE_REVISION = "86e25685822092cde43e804733149b8ef8dbc2e9"


def _readonly(values):
    result = np.array(values, dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True)
class AcceptedHydraulicStage:
    """One accepted face-flux evaluation, preserving its integration weight.

    :param index: Chronological evaluation index inside this accepted step.
    :param evaluation_time: Native physical time used to evaluate the flux.
    :param quadrature_weight: Weight in the accepted hydraulic update.
    :param water_depth_start: Native provisional Euler input depth, metres.
    :param water_depth_end: Native provisional Euler output depth, metres.
    :param qx_volume: Weighted accepted x-face volume in m3, including face width.
    :param qy_volume: Weighted accepted y-face volume in m3, including face width.
    """

    index: int
    evaluation_time: float
    quadrature_weight: float
    water_depth_start: np.ndarray
    water_depth_end: np.ndarray
    qx_volume: np.ndarray
    qy_volume: np.ndarray

    def __post_init__(self):
        for name in ("water_depth_start", "water_depth_end", "qx_volume", "qy_volume"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class AcceptedSourceStage:
    """Actual injected and infiltrated depths at one native splitting stage.

    :param phase: ``before_fluxes`` or ``after_fluxes`` in native operator order.
    :param duration: Native source integration duration in seconds.
    :param injection_depth: Accepted rain/source depth in metres.
    :param extraction_depth: Accepted, availability-limited infiltration depth.
    """

    phase: str
    duration: float
    injection_depth: np.ndarray
    extraction_depth: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "injection_depth", _readonly(self.injection_depth))
        object.__setattr__(self, "extraction_depth", _readonly(self.extraction_depth))


@dataclass(frozen=True, slots=True)
class AcceptedHydraulicStep:
    """One native accepted step with immutable physical water receipts.

    This is an explicit host receipt. Acquiring it downloads native state and
    flux/source fields; ordinary ``step`` and device-loop execution retain their
    existing paths. Capture/restore remains available through the solver's
    public methods, including all cumulative hydraulic histories.

    :param method: Native numerical method: ``fv1``, ``fv2`` or ``fv1_hancock``.
    :param start_time: Accepted starting clock, seconds.
    :param end_time: Accepted ending clock, seconds.
    :param step_index: Accepted native step index after this update.
    :param water_depth_start: Actual accepted initial water depth in metres.
    :param water_depth_end: Actual accepted final water depth in metres.
    :param stages: Ordered accepted flux quadrature evaluations.
    :param sources: Ordered actual native source receipts.
    :param native_rejected_trials: Native FV2/Hancock CFL trials discarded before acceptance.
    :param api_version: Public receipt contract version.
    :param source_revision: Native source baseline for this receipt contract.
    """

    method: str
    start_time: float
    end_time: float
    step_index: int
    water_depth_start: np.ndarray
    water_depth_end: np.ndarray
    stages: tuple[AcceptedHydraulicStage, ...]
    sources: tuple[AcceptedSourceStage, ...]
    native_rejected_trials: int = 0
    api_version: int = TRANSPORT_RECEIPT_API
    source_revision: str = TRANSPORT_SOURCE_REVISION

    def __post_init__(self):
        object.__setattr__(self, "water_depth_start", _readonly(self.water_depth_start))
        object.__setattr__(self, "water_depth_end", _readonly(self.water_depth_end))
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.end_time > self.start_time or not self.stages:
            raise ValueError("A water receipt requires one positive accepted native step.")

    @property
    def duration(self):
        return self.end_time - self.start_time

    @property
    def qx_volume(self):
        return _readonly(np.sum([stage.qx_volume for stage in self.stages], axis=0))

    @property
    def qy_volume(self):
        return _readonly(np.sum([stage.qy_volume for stage in self.stages], axis=0))

    @property
    def absolute_face_volumes(self):
        return (
            _readonly(np.sum([np.abs(stage.qx_volume) for stage in self.stages], axis=0)),
            _readonly(np.sum([np.abs(stage.qy_volume) for stage in self.stages], axis=0)),
        )

    @property
    def injection_depth(self):
        return _readonly(np.sum([stage.injection_depth for stage in self.sources], axis=0))

    @property
    def extraction_depth(self):
        return _readonly(np.sum([stage.extraction_depth for stage in self.sources], axis=0))

    def has_stage_reversal(self):
        """Report any face with both positive and negative accepted stage volumes."""
        for name in ("qx_volume", "qy_volume"):
            stages = np.stack([getattr(stage, name) for stage in self.stages])
            if np.any(np.any(stages > 0.0, axis=0) & np.any(stages < 0.0, axis=0)):
                return True
        return False
