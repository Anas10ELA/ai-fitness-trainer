"""Stage 1: confidence-aware COCO-17 spatial and temporal normalization.

Inputs use image pixels after orientation/aspect correction. Missing outputs
are NaN with zero confidence, never raw pixels disguised as normalized data.
This module does not certify camera view, reference form, or movement safety.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class SpatialPose:
    seconds: np.ndarray
    segments: np.ndarray
    body_xy: np.ndarray
    trajectory_xy: np.ndarray
    confidence: np.ndarray
    hip_center_px: np.ndarray
    origin_px: np.ndarray
    scale_px: np.ndarray


@dataclass(frozen=True)
class ResampledSeries:
    seconds: np.ndarray
    segments: np.ndarray
    values: np.ndarray
    confidence: np.ndarray
    observed: np.ndarray
    filtered: np.ndarray
    filter_edge: np.ndarray
    left_source_row: np.ndarray
    right_source_row: np.ndarray


def _timeline(seconds, segments):
    t = np.asarray(seconds, dtype=np.float64)
    labels = np.asarray(segments)
    if (t.ndim != 1 or not len(t) or not np.isfinite(t).all() or
            np.any(t < 0) or np.any(np.diff(t) <= 0) or labels.shape != t.shape):
        raise ValueError("Need nonnegative increasing seconds and one segment ID per row")
    if labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Segment IDs must be nonnegative integers")
    # A returning track ID must not reconnect nonadjacent shots.
    runs = np.cumsum(np.r_[True, labels[1:] != labels[:-1]]) - 1
    return t, runs


def pixels_from_unit_xy(points, width, height):
    """Convert x/width, y/height to pixels BEFORE measuring lengths or angles."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape[-1:] != (2,) or not np.isfinite([width, height]).all() or min(width, height) <= 0:
        raise ValueError("Need XY coordinates and positive image dimensions")
    return p * np.array([width, height], dtype=np.float64)


def normalize_spatial(keypoints, scores, seconds, segments, *,
                      min_confidence=.3, min_torso_px=5., min_scale_frames=5):
    """Use a fixed median torso scale per continuous, fixed-camera segment.

    Both hips define the moving origin; both shoulders are also required for
    scale calibration. Insufficient calibration invalidates the whole segment.
    Anatomical proportions and out-of-plane perspective are NOT normalized.
    """
    t, runs = _timeline(seconds, segments)
    p = np.asarray(keypoints, dtype=np.float64)
    c = np.asarray(scores, dtype=np.float64)
    if p.shape != (len(t), 17, 2) or c.shape != (len(t), 17):
        raise ValueError("Expected COCO-17 pixels (T,17,2) and scores (T,17)")
    if not np.isfinite(c).all() or np.any((c < 0) | (c > 1)):
        raise ValueError("Scores must be finite in [0,1]")
    if (not 0 < min_confidence <= 1 or not np.isfinite(min_torso_px) or min_torso_px <= 0
            or not isinstance(min_scale_frames, int) or min_scale_frames < 1):
        raise ValueError("Invalid confidence or scale calibration parameters")
    good = (c >= min_confidence) & np.isfinite(p).all(axis=2) & np.any(p != 0, axis=2)
    hips = p[:, [11, 12]].mean(axis=1)
    shoulders = p[:, [5, 6]].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    anchors = good[:, [5, 6, 11, 12]].all(axis=1) & (torso >= min_torso_px)
    body = np.full_like(p, np.nan)
    trajectory = np.full_like(p, np.nan)
    confidence = np.zeros_like(c)
    origins = np.full((len(t), 2), np.nan)
    scales = np.full(len(t), np.nan)
    for segment in np.unique(runs):
        rows = np.flatnonzero(runs == segment)
        calibration = rows[anchors[rows]]
        if len(calibration) < min_scale_frames:
            continue
        scale = float(np.median(torso[calibration]))
        origin = hips[calibration[0]]
        valid = good[rows] & good[rows, 11, None] & good[rows, 12, None]
        centered = (p[rows] - hips[rows, None, :]) / scale
        stationary = (p[rows] - origin) / scale
        body[rows] = np.where(valid[..., None], centered, np.nan)
        trajectory[rows] = np.where(valid[..., None], stationary, np.nan)
        hip_confidence = np.minimum(c[rows, 11], c[rows, 12])
        confidence[rows] = np.where(valid, np.minimum(c[rows], hip_confidence[:, None]), 0.)
        origins[rows], scales[rows] = origin, scale
    visible_hips = good[:, 11] & good[:, 12]
    return SpatialPose(t.copy(), runs, body, trajectory, confidence,
                       np.where(visible_hips[:, None], hips, np.nan), origins, scales)


def _regularized_values(t, values, target_hz, native_hz):
    """VFR -> linear working grid -> antialiased rate conversion when reducing."""
    if native_hz <= target_hz * (1 + 1e-8):
        return t, values, False
    n = max(1, int(np.ceil((t[-1] - t[0]) * max(native_hz, target_hz))))
    work_t = np.linspace(t[0], t[-1], n + 1)
    work_hz = n / (t[-1] - t[0])
    work = np.column_stack([np.interp(work_t, t, values[:, d]) for d in range(values.shape[1])])
    if work_hz <= target_hz * (1 + 1e-8):
        return work_t, work, False
    ratio = Fraction(float(target_hz / work_hz)).limit_denominator(10000)
    if ratio.numerator == 0:
        raise ValueError("Unsupported extreme sampling-rate ratio")
    out = resample_poly(work, ratio.numerator, ratio.denominator, axis=0, padtype="line")
    out_hz = work_hz * ratio.numerator / ratio.denominator
    return t[0] + np.arange(len(out)) / out_hz, out, True


def resample_series(seconds, values, confidence, segments, *, target_hz=30.,
                    max_gap_sec=.1, interpolation_weight=.5, max_output_samples=100000):
    """Resample (T,J,D) signals without bridging long gaps or segment changes.

    observed means an exact, unfiltered input sample, NOT independent evidence
    after upsampling. filter_edge flags the approximate polyphase FIR support
    touching a block boundary; later matching must treat these as uncertain.
    Short-gap confidence uses the weaker bracket and an explicit discount.
    """
    t, runs = _timeline(seconds, segments)
    x, c = np.asarray(values, float), np.asarray(confidence, float)
    if x.ndim != 3 or x.shape[0] != len(t) or c.shape != x.shape[:2] or min(x.shape[1:]) < 1:
        raise ValueError("Expected values (T,J,D) and confidence (T,J)")
    if not np.isfinite(c).all() or np.any((c < 0) | (c > 1)):
        raise ValueError("Confidence must be finite in [0,1]")
    if (not np.isfinite([target_hz, max_gap_sec, interpolation_weight]).all()
            or not 0 < target_hz <= 240 or max_gap_sec <= 0
            or not 0 < interpolation_weight <= 1 or max_output_samples < 1):
        raise ValueError("Invalid resampling parameters")
    grids, ids = [], []
    for segment in np.unique(runs):
        rows = np.flatnonzero(runs == segment)
        size = int(np.floor((t[rows[-1]] - t[rows[0]]) * target_hz + 1e-8)) + 1
        if sum(len(g) for g in grids) + size > max_output_samples:
            raise ValueError("Output sample limit exceeded")
        grids.append(t[rows[0]] + np.arange(size) / target_hz)
        ids.append(np.full(size, segment, dtype=np.int64))
    grid, output_runs = np.concatenate(grids), np.concatenate(ids)
    shape = (len(grid), x.shape[1])
    out = np.full((*shape, x.shape[2]), np.nan)
    quality = np.zeros(shape)
    observed = np.zeros(shape, dtype=bool)
    filtered = np.zeros(shape, dtype=bool)
    edge = np.zeros(shape, dtype=bool)
    left_rows = np.full(shape, -1, dtype=np.int64)
    right_rows = np.full(shape, -1, dtype=np.int64)
    for segment in np.unique(runs):
        source_rows = np.flatnonzero(runs == segment)
        dest_rows = np.flatnonzero(output_runs == segment)
        native_hz = 1 / np.median(np.diff(t[source_rows])) if len(source_rows) > 1 else target_hz
        for joint in range(x.shape[1]):
            usable = source_rows[(c[source_rows, joint] > 0) & np.isfinite(x[source_rows, joint]).all(axis=1)]
            if not len(usable):
                continue
            breaks = np.flatnonzero(np.diff(t[usable]) > max_gap_sec + 1e-9) + 1
            for block in np.split(usable, breaks):
                bt = t[block]
                dest = dest_rows[(grid[dest_rows] >= bt[0] - 1e-9) & (grid[dest_rows] <= bt[-1] + 1e-9)]
                if not len(dest):
                    continue
                target = grid[dest]
                right = np.minimum(np.searchsorted(bt, target), len(bt) - 1)
                left = np.maximum(right - 1, 0)
                exact_right = np.isclose(target, bt[right], atol=1e-9, rtol=0)
                exact_left = np.isclose(target, bt[left], atol=1e-9, rtol=0)
                right = np.where(exact_left, left, right)
                left = np.where(exact_right, right, left)
                exact = exact_left | exact_right
                if len(block) == 1:
                    ft, fv, antialias = bt, x[block, joint], False
                else:
                    ft, fv, antialias = _regularized_values(bt, x[block, joint], target_hz, native_hz)
                # Do not extrapolate a filtered result past its supported clock.
                supported = (target >= ft[0] - 1e-9) & (target <= ft[-1] + 1e-9)
                dest, target, left, right, exact = (v[supported] for v in (dest, target, left, right, exact))
                if not len(dest):
                    continue
                out[dest, joint] = np.column_stack([np.interp(target, ft, fv[:, d]) for d in range(x.shape[2])])
                q = np.minimum(c[block[left], joint], c[block[right], joint])
                if antialias:
                    q = np.minimum(q, c[block, joint].min())
                observed[dest, joint] = exact & ~np.full(len(dest), antialias)
                quality[dest, joint] = q * np.where(observed[dest, joint], 1., interpolation_weight)
                filtered[dest, joint] = antialias
                if antialias:
                    edge[dest, joint] = np.minimum(target - bt[0], bt[-1] - target) < 10 / min(native_hz, target_hz)
                left_rows[dest, joint], right_rows[dest, joint] = block[left], block[right]
    return ResampledSeries(grid, output_runs, out, quality, observed, filtered, edge, left_rows, right_rows)
