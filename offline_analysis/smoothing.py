"""Offline two-pass (Rauch-Tung-Striebel) smoothing of raw COCO-17 keypoints.

The live Kalman filter is causal: it only knows the past, so its output lags a
moving joint and clips the turning points of a repetition. A recorded video
also offers the future. The RTS smoother runs the same constant-velocity model
forward, then backward, and returns the estimate given ALL samples: no lag.

Scope, on purpose:
  * Measurement and drawing only. The phase classifier keeps the causal
    keypoints it was trained on.
  * Positions are replaced only where the joint was actually observed. A
    missing joint stays missing; nothing is interpolated or invented.
  * Nothing crosses a segment boundary (track change, dropped frames).

Noise levels are expressed in torso lengths so one setting serves any
resolution. They are engineering values, not a calibrated sensor model.
"""
from dataclasses import asdict, dataclass

import numpy as np


CAUSAL, RTS = 'causal_kalman', 'rts_v1'


@dataclass(frozen=True)
class SmoothingPolicy:
    min_score: float = .15              # below this a sample is not an observation
    measurement_sigma: float = .02      # torso lengths, at score 1
    acceleration_sigma: float = 12.     # torso lengths / s^2 (white acceleration)
    initial_speed_sigma: float = 3.     # torso lengths / s
    gate_sigmas: float = 6.             # forward-pass outlier gate
    min_scale_frames: int = 5
    min_torso_px: float = 5.


POLICY = SmoothingPolicy()


def _torso_scale(points, valid, policy):
    anchors = valid[:, [5, 6, 11, 12]].all(axis=1)
    torso = np.linalg.norm(points[:, [5, 6]].mean(axis=1) - points[:, [11, 12]].mean(axis=1), axis=1)
    usable = anchors & (torso >= policy.min_torso_px)
    return float(np.median(torso[usable])) if usable.sum() >= policy.min_scale_frames else None


def _smooth_run(z, weight, t, scale, policy):
    """One continuous run. z (T,J,2), weight (T,J) in (0,1] or 0 for missing."""
    T, J = weight.shape
    r_base = (policy.measurement_sigma*scale)**2
    qa = (policy.acceleration_sigma*scale)**2
    v0 = (policy.initial_speed_sigma*scale)**2
    # The two image axes share one model, so they share one covariance.
    x_f, x_p = np.zeros((T, J, 2, 2)), np.zeros((T, J, 2, 2))      # [..., axis, (pos, vel)]
    P_f, P_p = np.zeros((T, J, 2, 2)), np.zeros((T, J, 2, 2))
    started = np.zeros((T, J), bool)
    accepted = np.zeros((T, J), bool)
    x, P, on = np.zeros((J, 2, 2)), np.zeros((J, 2, 2)), np.zeros(J, bool)
    F_all = np.zeros((T, 2, 2))
    for i in range(T):
        seen = weight[i] > 0
        R = r_base / np.where(seen, weight[i], 1.)
        if i:
            dt = t[i] - t[i-1]
            F = np.array([[1., dt], [0., 1.]])
            Q = qa*np.array([[dt**4/4, dt**3/2], [dt**3/2, dt**2]])
            F_all[i] = F
            x = np.where(on[:, None, None], x @ F.T, x)
            P = np.where(on[:, None, None], F @ P @ F.T + Q, P)
        x_p[i], P_p[i] = x, P
        # Joints seen for the first time in this run start at their measurement.
        fresh = seen & ~on
        x[fresh, :, 0], x[fresh, :, 1] = z[i, fresh], 0.
        P[fresh] = 0.
        P[fresh, 0, 0], P[fresh, 1, 1] = R[fresh], v0
        accepted[i, fresh] = True
        update = seen & on
        if update.any():
            S = P[:, 0, 0] + R
            innovation = z[i] - x[:, :, 0]                                 # (J, 2)
            inside = (innovation**2).sum(axis=1) <= policy.gate_sigmas**2 * S * 2
            update &= inside
            K = P[:, :, 0] / S[:, None]                                    # (J, 2)
            x = np.where(update[:, None, None], x + innovation[:, :, None]*K[:, None, :], x)
            # Joseph form keeps P symmetric positive for the backward pass.
            A = np.eye(2) - K[:, :, None]*np.array([1., 0.])
            joseph = A @ P @ A.transpose(0, 2, 1) + R[:, None, None]*(K[:, :, None]*K[:, None, :])
            P = np.where(update[:, None, None], joseph, P)
            accepted[i] |= update
        on = on | fresh
        x_f[i], P_f[i], started[i] = x, P, on
    x_s = x_f.copy()
    for i in range(T-2, -1, -1):
        both = started[i]                       # started is monotone inside a run
        if not both.any():
            break
        F = F_all[i+1]
        Pp = P_p[i+1]
        det = Pp[:, 0, 0]*Pp[:, 1, 1] - Pp[:, 0, 1]*Pp[:, 1, 0]
        det = np.where(both & (det > 0), det, 1.)
        inverse = np.stack([np.stack([Pp[:, 1, 1], -Pp[:, 0, 1]], -1),
                            np.stack([-Pp[:, 1, 0], Pp[:, 0, 0]], -1)], -2) / det[:, None, None]
        C = P_f[i] @ F.T @ inverse                                          # (J, 2, 2)
        correction = (x_s[i+1] - x_p[i+1]) @ C.transpose(0, 2, 1)
        x_s[i] = np.where(both[:, None, None], x_f[i] + correction, x_f[i])
    return x_s[..., 0], accepted


def rts_smooth(keypoints, scores, seconds, segments, *, policy=POLICY):
    """Return dict(keypoints, observed, rejected, torso_px, policy) or None.

    None means the torso scale could not be established; callers must then
    fall back to the causal keypoints rather than guess a noise level.
    """
    raw = np.asarray(keypoints, dtype=np.float64)
    c = np.asarray(scores, dtype=np.float64)
    t = np.asarray(seconds, dtype=np.float64)
    runs = np.asarray(segments)
    if (raw.ndim != 3 or raw.shape[1:] != (17, 2) or c.shape != raw.shape[:2] or t.shape != (len(raw),)
            or runs.shape != t.shape or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError('Expected COCO-17 pixels (T,17,2), scores (T,17), increasing seconds and segments')
    valid = (np.isfinite(raw).all(axis=2) & np.any(raw != 0, axis=2) & np.isfinite(c)
             & (c >= policy.min_score))
    scale = _torso_scale(raw, valid, policy)
    if scale is None:
        return None
    weight = np.where(valid, np.clip(c, policy.min_score, 1.), 0.)
    out = raw.copy()
    rejected = np.zeros(valid.shape, bool)
    boundaries = np.flatnonzero(np.r_[True, runs[1:] != runs[:-1]])
    for start, stop in zip(boundaries, np.r_[boundaries[1:], len(t)]):
        rows = slice(start, stop)
        smoothed, accepted = _smooth_run(np.where(valid[rows, :, None], raw[rows], 0.), weight[rows],
                                         t[rows], scale, policy)
        out[rows] = np.where(valid[rows, :, None], smoothed, raw[rows])
        rejected[rows] = valid[rows] & ~accepted
    return dict(keypoints=out.astype(np.float32), observed=valid, rejected=rejected,
                torso_px=scale, policy=asdict(policy))


def add_rts_to_pose(pose, *, cfr_fps, policy=POLICY):
    """Extractor output -> same dict plus 'rts_keypoints' when it can be computed.

    The causal 'keypoints' are left untouched for the phase classifier.
    """
    if 'raw_keypoints' not in pose:
        return dict(pose)
    frames, tracks = np.asarray(pose['frame_ids']), np.asarray(pose['track_ids'])
    step = np.diff(frames)
    cut = (tracks[1:] != tracks[:-1]) | (step != (np.min(step) if len(step) else 1))
    segments = np.cumsum(np.r_[True, cut]) - 1
    result = rts_smooth(np.asarray(pose['raw_keypoints'])[..., :2], pose['scores'],
                        frames / float(cfr_fps), segments, policy=policy)
    if result is None:
        return dict(pose)
    return dict(pose, rts_keypoints=result['keypoints'], rts_rejected=result['rejected'],
                rts_torso_px=np.array(result['torso_px']))


def stored_smoothing(pose_path):
    with np.load(pose_path, allow_pickle=False) as saved:
        return RTS if 'rts_keypoints' in saved.files else CAUSAL


def measurement_keypoints(saved):
    """Best stored keypoints for measuring and drawing (never for the classifier)."""
    return saved['rts_keypoints'] if 'rts_keypoints' in saved.files else saved['keypoints']
