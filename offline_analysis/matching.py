"""Exact phase-wise DTW via tslearn, with visibility and reference gates."""
from dataclasses import asdict, dataclass

import numpy as np

from offline_analysis.features import FeatureSeries
from offline_analysis.normalization import _timeline


@dataclass(frozen=True)
class ComparisonContext:
    exercise: str
    variant: str
    view: str
    side: str
    facing: str
    source_id: str
    approved: bool = False
    reviewer: str = ''
    version: str = ''


@dataclass(frozen=True)
class AlignmentPolicy:
    alignment_channels: tuple = ('elbow_deg', 'shoulder_deg')
    channel_scales: tuple = (10., 15.)
    channel_weights: tuple = (1., .5)
    relative_band: float = .15
    min_confidence: float = .15
    min_metric_coverage: float = .8
    max_repeated_steps: int = 8
    max_cells: int = 250000
    max_sample_gap_sec: float = .1


def _validate_series(series):
    _timeline(series.seconds, series.segments)
    shape = (len(series.seconds), len(series.names))
    if (series.values.shape != shape or series.confidence.shape != shape
            or len(series.units) != shape[1] or len(set(series.names)) != shape[1]
            or not np.isfinite(series.confidence).all()
            or np.any((series.confidence < 0) | (series.confidence > 1))):
        raise ValueError('Malformed feature series')


def _validate_policy(policy):
    channels = policy.alignment_channels
    if (not channels or len(set(channels)) != len(channels)
            or len(policy.channel_scales) != len(channels) or len(policy.channel_weights) != len(channels)
            or not np.isfinite(policy.channel_scales + policy.channel_weights).all()
            or min(policy.channel_scales + policy.channel_weights) <= 0
            or not 0 <= policy.relative_band <= 1 or not 0 < policy.min_confidence <= 1
            or not 0 < policy.min_metric_coverage <= 1 or not np.isfinite(policy.max_sample_gap_sec)
            or policy.max_sample_gap_sec <= 0
            or not isinstance(policy.max_repeated_steps, int) or policy.max_repeated_steps < 1
            or not isinstance(policy.max_cells, int) or policy.max_cells < 4):
        raise ValueError('Invalid alignment policy')


SIDE_VIEWS = ('side', 'side_oblique')
# A pull-up is mostly a frontal-plane movement, so the arm angles are visible
# from behind or in front. There the athlete faces away from / toward the
# camera, and `side` only names which arm is measured. Push-ups stay side-only.
FRONTAL_VIEWS = {'back': 'away', 'front': 'camera'}


def supported_view(ctx):
    if ctx.view in SIDE_VIEWS:
        return ctx.facing in ('left', 'right')
    return ctx.exercise == 'pullup' and FRONTAL_VIEWS.get(ctx.view) == ctx.facing


def validate_context(user, reference, diagnostic):
    for ctx in (user, reference):
        if (ctx.exercise not in ('pullup', 'pushup') or not supported_view(ctx)
                or ctx.side not in ('left', 'right')
                or not ctx.variant or ctx.variant in ('unknown', 'not_variant_screened') or not ctx.source_id):
            raise ValueError('Need explicit exercise, variant, supported view, side, facing and source')
    for key in ('exercise', 'variant', 'view', 'side', 'facing'):
        if getattr(user, key) != getattr(reference, key):
            raise ValueError(f'Incompatible reference {key}; no implicit mirroring or view correction')
    if not diagnostic and (reference.approved is not True or not reference.reviewer or not reference.version):
        raise ValueError('An approved, attributed, versioned reference is required; otherwise use diagnostic mode')


def local_cost(user, reference, policy):
    """Dimensionless confidence-weighted RMS; scales are NOT safety tolerances."""
    _validate_policy(policy)
    if user.names != reference.names or user.units != reference.units:
        raise ValueError('Feature names and units must match')
    indices = [user.names.index(name) for name in policy.alignment_channels]
    x, y = user.values[:, indices], reference.values[:, indices]
    qx, qy = user.confidence[:, indices], reference.confidence[:, indices]
    valid = (np.isfinite(x)[:, None] & np.isfinite(y)[None, :]
             & (qx[:, None] >= policy.min_confidence) & (qy[None, :] >= policy.min_confidence))
    weights = np.minimum(qx[:, None], qy[None, :]) * np.asarray(policy.channel_weights)
    weights = np.where(valid, weights, 0.)
    delta = np.where(valid, (x[:, None] - y[None, :]) / np.asarray(policy.channel_scales), 0.)
    denominator = weights.sum(axis=2)
    cost = np.sqrt(np.divide((weights * delta ** 2).sum(axis=2), denominator,
                            out=np.full(denominator.shape, np.inf), where=denominator > 0))
    cost[~valid.all(axis=2)] = np.inf
    return cost


def _longest_repeat(path):
    longest, current, previous = 0, 0, None
    for step in np.diff(path, axis=0):
        direction = tuple(step)
        if direction in ((0, 1), (1, 0)):
            current = current + 1 if direction == previous else 1
            longest = max(longest, current)
        else:
            current = 0
        previous = direction
    return longest


def align_phase(user, reference, policy=AlignmentPolicy()):
    """Return actual index correspondences; abstain instead of forcing a match."""
    _validate_series(user); _validate_series(reference); _validate_policy(policy)
    n, m = len(user.seconds), len(reference.seconds)
    if min(n, m) < 2:
        return dict(status='insufficient_phase_samples')
    if n * m > policy.max_cells:
        return dict(status='alignment_size_limit')
    if (len(np.unique(user.segments)) != 1 or len(np.unique(reference.segments)) != 1
            or np.max(np.diff(user.seconds)) > policy.max_sample_gap_sec + 1e-9
            or np.max(np.diff(reference.seconds)) > policy.max_sample_gap_sec + 1e-9):
        return dict(status='discontinuous_phase')
    cost = local_cost(user, reference, policy)
    ut = (user.seconds - user.seconds[0]) / np.ptp(user.seconds)
    rt = (reference.seconds - reference.seconds[0]) / np.ptp(reference.seconds)
    cost[np.abs(ut[:, None] - rt[None, :]) > policy.relative_band + 1e-9] = np.inf
    if not np.isfinite(cost).any(axis=1).all() or not np.isfinite(cost).any(axis=0).all():
        return dict(status='insufficient_visibility_or_band')
    try:
        from tslearn.metrics import dtw_path_from_metric
    except ImportError as exc:
        raise RuntimeError('Install requirements-offline.txt to enable DTW') from exc
    path, total_cost = dtw_path_from_metric(cost, metric='precomputed')
    path = np.asarray(path, dtype=np.int64)
    if not np.isfinite(total_cost) or not np.isfinite(cost[path[:, 0], path[:, 1]]).all():
        return dict(status='no_feasible_path')
    longest = _longest_repeat(path)
    if longest > policy.max_repeated_steps:
        return dict(status='excessive_temporal_warp', longest_repeated_steps=longest)
    # One existing reference row per user row, so a stretched path never
    # multiplies the weight of the same user's observation in error metrics.
    matched = np.array([int(np.median(path[path[:, 0] == i, 1])) for i in range(n)])
    return dict(status='matched', path=path.tolist(), reference_index_per_user=matched.tolist(),
                accumulated_cost=float(total_cost), longest_repeated_steps=longest)


def _take(series, indices, values=None, confidence=None):
    return FeatureSeries(series.seconds[indices], series.segments[indices],
        (series.values if values is None else values)[indices],
        (series.confidence if confidence is None else confidence)[indices], series.names, series.units)


def _rep_coordinates(series, start, end, min_confidence):
    values, confidence = series.values.copy(), series.confidence.copy()
    indices = np.flatnonzero((series.seconds >= start - 1e-9) & (series.seconds <= end + 1e-9))
    for name in ('pelvis_x', 'pelvis_y'):
        if name not in series.names:
            continue
        k = series.names.index(name)
        if not len(indices) or not np.isfinite(values[indices[0], k]) or confidence[indices[0], k] < min_confidence:
            values[:, k], confidence[:, k] = np.nan, 0.
        else:
            values[:, k] -= values[indices[0], k]
    return values, confidence


def _phase_metrics(user, reference, mapping, start, stop, policy):
    ref_values = reference.values[mapping]
    valid = (np.isfinite(user.values) & np.isfinite(ref_values)
             & (user.confidence >= policy.min_confidence)
             & (reference.confidence[mapping] >= policy.min_confidence))
    error = user.values - ref_values
    edges = np.r_[start, (user.seconds[:-1] + user.seconds[1:]) / 2, stop]
    weights = np.diff(edges)
    metrics = {}
    for k, name in enumerate(user.names):
        mask = valid[:, k]
        covered = float(weights[mask].sum())
        coverage = covered / (stop - start)
        accepted = covered > 0 and coverage >= policy.min_metric_coverage
        e = error[mask, k]; w = weights[mask]
        metrics[name] = dict(unit=user.units[k], coverage_fraction=coverage,
            status='measured' if accepted else 'insufficient_coverage',
            signed_mean=float(np.average(e, weights=w)) if accepted else None,
            mae=float(np.average(np.abs(e), weights=w)) if accepted else None,
            max_abs=float(np.max(np.abs(e))) if accepted else None)
    rows = [dict(user_seconds=float(user.seconds[i]), reference_seconds=float(reference.seconds[mapping[i]]),
                 signed_deviations={name:float(error[i, k]) if valid[i, k] else None for k, name in enumerate(user.names)})
            for i in range(len(user.seconds))]
    return metrics, rows


def compare_repetition(user, reference, user_bounds, reference_bounds, user_context, reference_context,
                       *, diagnostic=False, policy=AlignmentPolicy()):
    """Bounds are source-clock departure/turn/return/completion, not warped time."""
    validate_context(user_context, reference_context, diagnostic)
    _validate_series(user); _validate_series(reference); _validate_policy(policy)
    bounds = []
    for series, times in ((user, user_bounds), (reference, reference_bounds)):
        b = np.asarray(times, dtype=float)
        if (b.shape != (4,) or not np.isfinite(b).all() or np.any(np.diff(b) <= 0)
                or b[0] < series.seconds[0] - 1e-9
                or b[-1] > series.seconds[-1] + policy.max_sample_gap_sec):
            raise ValueError('Need four increasing boundaries on the source clock')
        span = (series.seconds >= b[0]) & (series.seconds <= b[-1])
        if not span.any() or len(np.unique(series.segments[span])) != 1:
            raise ValueError('A repetition cannot cross a shot/track boundary')
        bounds.append(b)
    ub, rb = bounds
    uv, uq = _rep_coordinates(user, ub[0], ub[-1], policy.min_confidence)
    rv, rq = _rep_coordinates(reference, rb[0], rb[-1], policy.min_confidence)
    names = ('departure', 'turn', 'return')
    phases = []
    for phase, name in enumerate(names):
        selected = []
        for series, b, values, quality in ((user, ub, uv, uq), (reference, rb, rv, rq)):
            end_mask = series.seconds <= b[phase+1] + 1e-9 if phase == 2 else series.seconds < b[phase+1] - 1e-9
            indices = np.flatnonzero((series.seconds >= b[phase] - 1e-9) & end_mask)
            selected.append(_take(series, indices, values, quality) if len(indices) else None)
        aligned = align_phase(*selected, policy) if all(s is not None for s in selected) else dict(status='insufficient_phase_samples')
        item = dict(phase=name, user_duration_sec=float(ub[phase+1]-ub[phase]),
                    reference_duration_sec=float(rb[phase+1]-rb[phase]), **aligned)
        if aligned['status'] == 'matched':
            metrics, rows = _phase_metrics(*selected, aligned['reference_index_per_user'], ub[phase], ub[phase+1], policy)
            item.update(metrics=metrics, aligned_samples=rows)
        phases.append(item)
    return dict(status='compared' if all(p['status'] == 'matched' for p in phases) else 'partial_or_unavailable',
                mode='diagnostic_unrated' if diagnostic else 'approved_reference_deviation',
                interpretation='2d_reference_difference_not_form_safety',
                reference=asdict(reference_context), user=asdict(user_context), policy=asdict(policy),
                user_duration_sec=float(ub[-1]-ub[0]), reference_duration_sec=float(rb[-1]-rb[0]),
                duration_ratio=float((ub[-1]-ub[0])/(rb[-1]-rb[0])),
                overall_score=None, valid_form_reps=None, phases=phases)
