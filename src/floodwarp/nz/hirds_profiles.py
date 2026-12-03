"""HIRDS v4 temporal profiles: Carey-Smith et al. (2018), Eq. 8 / Table 11.

Table entries are published scientific constants, ordered as WL, WR, m, n.
Intermediate durations interpolate coefficients in log(duration); this is an
explicit application convention, not an additional published HIRDS profile.
The intensity join is smoothed locally without changing cumulative depth
outside that window; this is also an explicit application convention.
"""

import numpy as np


REPORT_URL = 'https://niwa.co.nz/sites/default/files/2018022CH_HIRDSv4_Final.pdf'
PROFILE_DURATIONS_H = (1.0, 6.0, 12.0, 24.0, 48.0, 72.0)
# Fixed shape policy, independent of rainfall sampling or storm duration.
_JOIN_WIDTH_FRACTION = 0.05
_JOIN_MIN_INTERVALS = 12
REGION_LABELS = {
    'new_zealand': 'New Zealand',
    'north_ni': 'North of North Island',
    'west_ni': 'West of North Island',
    'east_ni': 'East of North Island',
    'north_si': 'North of South Island',
    'west_si': 'West of South Island',
    'east_si': 'East of South Island',
}
PROFILE_PARAMETERS = {
    'north_ni': (
        (3.58, 3.99, 0.55, 0.54),
        (3.05, 4.58, 0.55, 0.65),
        (3.55, 4.76, 0.58, 0.63),
        (4.71, 4.72, 0.52, 0.54),
        (4.85, 6.13, 0.51, 0.53),
        (5.52, 5.89, 0.50, 0.46),
    ),
    'west_ni': (
        (4.28, 3.94, 0.50, 0.49),
        (4.77, 2.63, 0.38, 0.45),
        (4.57, 3.68, 0.56, 0.53),
        (5.52, 4.03, 0.43, 0.46),
        (5.44, 3.02, 0.43, 0.35),
        (4.60, 2.95, 0.65, 0.35),
    ),
    'east_ni': (
        (3.54, 3.28, 0.50, 0.51),
        (3.31, 3.53, 0.48, 0.52),
        (3.25, 3.88, 0.54, 0.57),
        (3.30, 4.48, 0.57, 0.58),
        (5.18, 4.28, 0.43, 0.46),
        (2.86, 7.75, 0.65, 0.63),
    ),
    'north_si': (
        (2.79, 4.55, 0.56, 0.60),
        (3.04, 3.78, 0.54, 0.59),
        (3.80, 4.33, 0.51, 0.56),
        (4.20, 5.86, 0.54, 0.59),
        (5.79, 5.46, 0.44, 0.43),
        (6.77, 4.52, 0.44, 0.35),
    ),
    'west_si': (
        (2.96, 3.85, 0.59, 0.58),
        (3.52, 3.21, 0.46, 0.49),
        (4.05, 3.40, 0.46, 0.48),
        (3.24, 4.53, 0.56, 0.56),
        (5.40, 3.21, 0.46, 0.35),
        (2.46, 6.92, 0.65, 0.62),
    ),
    'east_si': (
        (4.38, 3.12, 0.40, 0.41),
        (3.27, 3.35, 0.50, 0.51),
        (4.07, 3.52, 0.45, 0.48),
        (3.75, 4.66, 0.55, 0.54),
        (5.39, 6.38, 0.51, 0.50),
        (5.93, 6.78, 0.65, 0.51),
    ),
    'new_zealand': (
        (3.24, 3.91, 0.57, 0.57),
        (3.23, 3.55, 0.52, 0.56),
        (3.57, 4.09, 0.52, 0.56),
        (4.00, 4.61, 0.53, 0.55),
        (5.19, 4.51, 0.45, 0.45),
        (4.75, 4.45, 0.48, 0.43),
    ),
}


def profile_parameters(*, duration_h, region):
    if region not in PROFILE_PARAMETERS:
        raise ValueError(f'Choose a HIRDS temporal region: {list(REGION_LABELS)}')
    if not np.isfinite(duration_h) or not PROFILE_DURATIONS_H[0] <= duration_h <= PROFILE_DURATIONS_H[-1]:
        raise ValueError(
            'HIRDS v4 temporal profiles support 1–72 hours; choose centred nested-duration for other source-backed durations'
        )
    table = np.asarray(PROFILE_PARAMETERS[region])
    if duration_h in PROFILE_DURATIONS_H:
        values = table[PROFILE_DURATIONS_H.index(duration_h)]
        source_durations = [float(duration_h)]
        interpolation = 'Published Table 11 coefficients'
    else:
        upper = int(np.searchsorted(a=PROFILE_DURATIONS_H, v=duration_h))
        source_durations = list(PROFILE_DURATIONS_H[upper - 1 : upper + 1])
        weight = float(
            np.log(duration_h / source_durations[0]) / np.log(source_durations[1] / source_durations[0])
        )
        values = (1.0 - weight) * table[upper - 1] + weight * table[upper]
        interpolation = 'Coefficients interpolated linearly in log(duration); application convention'
    return dict(
        region=region,
        region_label=REGION_LABELS[region],
        duration_h=float(duration_h),
        parameters=dict(zip(('wl', 'wr', 'm', 'n'), map(float, values), strict=True)),
        source_durations_h=source_durations,
        interpolation=interpolation,
        source=REPORT_URL,
        reference='HIRDS v4 (2018), Equation 8, Table 11, section 6.3.2',
    )


def configure_temporal_pattern(*, event, pattern=None, region=None):
    pattern = event.get('temporal_pattern', 'hirds_v4') if pattern is None else pattern
    region = event.get('temporal_region', 'new_zealand') if region is None else region
    if pattern not in ('hirds_v4', 'nested_duration'):
        raise ValueError('Temporal pattern must be hirds_v4 or nested_duration')
    configured = dict(event, temporal_pattern=pattern, temporal_region=region)
    if pattern == 'hirds_v4':
        if event['version'] != 'v4':
            raise ValueError('HIRDS v4 temporal profiles require HIRDS v4 rainfall inputs')
        profile = profile_parameters(duration_h=event['duration_h'], region=region)
        configured.update(
            temporal_durations_h=[event['duration_h']],
            temporal_profile=profile,
            temporal_assumption=f"HIRDS v4 temporal profile · {profile['region_label']} · {profile['interpolation']} · smoothed intensity join",
        )
    else:
        configured.pop('temporal_profile', None)
        configured['temporal_assumption'] = (
            'Uniform intensity: only one source duration available'
            if len(event['temporal_durations_h']) == 1
            else 'Centred nested-duration storm using available shorter HIRDS depths'
        )
    return configured


def cumulative_profile(*, fractions, parameters):
    """Raw dimensionless cumulative curve from Equation 8 (before closure)."""
    fractions = np.asarray(fractions, dtype=np.float64)
    if not np.isfinite(fractions).all() or np.any((fractions < 0.0) | (fractions > 1.0)):
        raise ValueError('Temporal fractions must be finite and within [0, 1]')
    wl, wr, m, n = (parameters[name] for name in ('wl', 'wr', 'm', 'n'))
    return np.where(
        fractions <= n, m * np.tanh((fractions - n) * wl) + m, (1.0 - m) * np.tanh((fractions - n) * wr) + m
    )


def smoothed_cumulative_profile(*, fractions, parameters, join_width_fraction):
    """Join the cumulative branches with a C2 quintic Hermite segment.

    Matching cumulative depth and its first two derivatives at both ends
    preserves window rainfall volume and makes intensity and its slope
    continuous. The published curve is retained everywhere else.
    """
    if not np.isfinite(join_width_fraction) or not 0.0 <= join_width_fraction <= 1.0:
        raise ValueError('Join width fraction must be finite and within [0, 1]')
    fractions = np.asarray(fractions, dtype=np.float64)
    cumulative = cumulative_profile(fractions=fractions, parameters=parameters)
    if join_width_fraction == 0.0:
        return cumulative
    wl, wr, m, n = (parameters[name] for name in ('wl', 'wr', 'm', 'n'))
    half_width = min(join_width_fraction / 2.0, n, 1.0 - n)
    left, right = n - half_width, n + half_width
    endpoints = np.array([left, right])
    weights = np.array([m, 1.0 - m])
    widths = np.array([wl, wr])
    tanh = np.tanh((endpoints - n) * widths)
    values = cumulative_profile(fractions=endpoints, parameters=parameters)
    slopes = weights * widths * (1.0 - tanh**2)
    curvature = -2.0 * weights * widths**2 * tanh * (1.0 - tanh**2)
    length = right - left
    c0, c1, c2 = values[0], length * slopes[0], 0.5 * length**2 * curvature[0]
    higher = np.linalg.solve(
        a=np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]]),
        b=np.array(
            [
                values[1] - c0 - c1 - c2,
                length * slopes[1] - c1 - 2.0 * c2,
                length**2 * curvature[1] - 2.0 * c2,
            ]
        ),
    )
    inside = (fractions > left) & (fractions < right)
    position = (fractions[inside] - left) / length
    cumulative[inside] = np.polynomial.polynomial.polyval(x=position, c=np.r_[c0, c1, c2, higher])
    return cumulative


def hirds_temporal_forcing(*, reference_depth_m, duration_h, dt_s, region):
    from floodfm_data import RainfallForcing

    profile = profile_parameters(duration_h=duration_h, region=region)
    if not np.isfinite(reference_depth_m) or reference_depth_m <= 0.0:
        raise ValueError('Reference rainfall depth must be finite and positive')
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError('Rainfall time interval must be finite and positive')
    duration_s = duration_h * 3600.0
    # Keep the join resolved even for short storms or coarse requested sampling.
    intervals = max(int(np.ceil(duration_s / dt_s)), int(np.ceil(_JOIN_MIN_INTERVALS / _JOIN_WIDTH_FRACTION)))
    fractions = np.linspace(start=0.0, stop=1.0, num=intervals + 1)
    cumulative = smoothed_cumulative_profile(
        fractions=fractions, parameters=profile['parameters'], join_width_fraction=_JOIN_WIDTH_FRACTION
    )
    # Section 6.3.2 distributes the endpoint deficit across equal intervals.
    # There are N intervals, so divide by N for exact closure; the printed
    # N-1 denominator would add too much water (and fails for N=1).
    deficit = 1.0 - (cumulative[-1] - cumulative[0])
    interval_depths = reference_depth_m * (np.diff(a=cumulative) + deficit / intervals)
    edges = fractions * duration_s
    rates = interval_depths / np.diff(a=edges)
    times = np.r_[0.0, 0.5 * (edges[:-1] + edges[1:]), duration_s]
    node_rates = np.r_[rates[0], rates, rates[-1]]
    # Equal-duration midpoint nodes with held endpoints preserve the sum of
    # interval depths under the solver's piecewise-linear rainfall integral.
    node_rates *= reference_depth_m / np.trapezoid(y=node_rates, x=times)
    profile.update(
        endpoint_deficit_fraction=float(deficit),
        join_smoothing=dict(
            method='C2 quintic Hermite cumulative join; application convention',
            width_fraction=_JOIN_WIDTH_FRACTION,
            width_s=float(_JOIN_WIDTH_FRACTION * duration_s),
            start_fraction=profile['parameters']['n'] - _JOIN_WIDTH_FRACTION / 2.0,
            end_fraction=profile['parameters']['n'] + _JOIN_WIDTH_FRACTION / 2.0,
            conservation='Cumulative depth and intensity matched at both window ends; unchanged outside the join',
        ),
        endpoint_correction='Equal additive depth across N intervals, exact total-depth closure',
        representation='Interval-mean rates at midpoints, held endpoints, piecewise-linear interpolation',
        requested_interval_s=float(dt_s),
        interval_s=float(duration_s / intervals),
    )
    return RainfallForcing(
        node_times_s=times,
        node_rates_m_per_s=node_rates,
        storm_type='hirds_v4_temporal',
        metadata=dict(temporal_profile=profile),
    )
