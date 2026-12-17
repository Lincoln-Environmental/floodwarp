"""Practical criteria retain consequential errors and distinguish sparse coverage."""

import numpy as np
from validation.li_engineering_v2 import depth_assessment


def test_false_inundation_is_included_in_meaningful_depth_assessment():
    result = depth_assessment(
        actual=np.full((3, 2, 2), 0.2),
        reference=np.zeros((3, 2, 2)),
        weights=np.ones(3),
        criteria=dict(meaningful_depth_m=0.05, absolute_depth_m=0.01, relative_depth=0.05, percentile=0.95),
    )
    assert result['covered']
    assert not result['passed']
