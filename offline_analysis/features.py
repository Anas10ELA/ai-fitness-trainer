"""Visible 2-D joint angles and pelvis trajectories with explicit units."""
from dataclasses import dataclass

import numpy as np

from offline_analysis.normalization import _timeline


@dataclass(frozen=True)
class FeatureSeries:
    seconds: np.ndarray
    segments: np.ndarray
    values: np.ndarray
    confidence: np.ndarray
    names: tuple
    units: tuple


def joint_angle(points, confidence, triplet):
    a, b, c = (points[:, j] for j in triplet)
    u, v = a - b, c - b
    q = confidence[:, triplet].min(axis=1)
    good = (np.isfinite(u).all(1) & np.isfinite(v).all(1) & (q > 0)
            & (np.linalg.norm(u, axis=1) > 1e-8) & (np.linalg.norm(v, axis=1) > 1e-8))
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    angle = np.degrees(np.arctan2(np.abs(cross), np.sum(u * v, axis=1)))
    return np.where(good, angle, np.nan), np.where(good, q, 0.)


def upper_body_features(seconds, segments, body_xy, trajectory_xy, confidence, *, side, filter_edge=None):
    """Select ONE anatomical side for the whole comparison; never switch per frame."""
    t, runs = _timeline(seconds, segments)
    body, trajectory, q = (np.asarray(x, float) for x in (body_xy, trajectory_xy, confidence))
    if side not in ('left', 'right') or body.shape != (len(t), 17, 2) or trajectory.shape != body.shape or q.shape != body.shape[:2]:
        raise ValueError('Need a fixed side and aligned COCO-17 pose arrays')
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError('Invalid confidence')
    q = q.copy()
    if filter_edge is not None:
        edges = np.asarray(filter_edge)
        if edges.shape != q.shape or edges.dtype.kind != 'b':
            raise ValueError('filter_edge must be a boolean joint mask')
        q[edges] = 0.
    shoulder, elbow, wrist, hip, knee = (5, 7, 9, 11, 13) if side == 'left' else (6, 8, 10, 12, 14)
    angles = [joint_angle(body, q, triple) for triple in (
        (shoulder, elbow, wrist), (elbow, shoulder, hip), (shoulder, hip, knee))]
    pelvis = trajectory[:, [11, 12]].mean(axis=1)
    pq = q[:, [11, 12]].min(axis=1)
    valid = np.isfinite(pelvis).all(axis=1) & (pq > 0)
    values = np.column_stack([a for a, _ in angles] + [np.where(valid, pelvis[:, d], np.nan) for d in (0, 1)])
    scores = np.column_stack([c for _, c in angles] + [np.where(valid, pq, 0.)] * 2)
    return FeatureSeries(t, runs, values, scores,
                         ('elbow_deg', 'shoulder_deg', 'hip_deg', 'pelvis_x', 'pelvis_y'),
                         ('degrees', 'degrees', 'degrees', 'torso_lengths', 'torso_lengths'))
