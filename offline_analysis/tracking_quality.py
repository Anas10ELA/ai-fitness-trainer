"""Is the pose tracking good enough to count and judge push-ups?

The count and the form verdict both come from keypoints. When the pose model
loses the athlete, the app used to give a number anyway. Two failures were
found on the labelled side-view clips (docs/upload_first_ar.md, 2026-11-12):

  * a hidden far arm drawn straight with high confidence, plus 2-3-frame drops
    of the elbow to ~40 deg (subject 003: ~15 reps seen, 8 counted);
  * a second person moving right behind the athlete, so the tracked body
    jumps between people (subject 002: ~20 reps seen, 4 counted).

Both leave PHYSICALLY IMPOSSIBLE motion in the keypoints, so the check uses
motion limits, not learned thresholds:

  * the elbow angle of the counted arm changing faster than 900 deg/s
    (60 deg between two 15 fps frames; a fast push-up turns the elbow at
    roughly 100-300 deg/s);
  * the body centre (mean of shoulders and hips) moving faster than 7.5
    torso lengths per second (half a torso length between two 15 fps frames).

A clip is unreliable when more than 1% of its frame steps break either limit.
The limits and the 1% were fixed before the three other clips that cross them
were looked at (017 front, 019 and 003 diagonal); all three show real tracking
trouble or no counted push-up (see the log). On the 10 side clips the other
eight stay at or below 0.5%. NOT detected: tracking that is wrong but smooth
(a steady wrong arm). This is a refusal rule, not a calibrated accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from offline_analysis.features import joint_angle

ARMS = {'left': (5, 7, 9), 'right': (6, 8, 10)}
TORSO = {'left': (5, 11), 'right': (6, 12)}


@dataclass(frozen=True)
class TrackingPolicy:
    min_pose_score: float = .3
    max_elbow_speed_deg_s: float = 900.
    max_centre_speed_torso_s: float = 7.5
    max_bad_step_share: float = .01
    max_step_gap_factor: float = 2.      # steps longer than this x the median step are gaps, not motion
    min_steps: int = 20


POLICY = TrackingPolicy()
VERSION = 'tracking_motion_limits_v1'
MESSAGE = ('Pose tracking was unstable in this video (impossible jumps of the arm or body), so the '
           'repetition count may be wrong and form was not judged. Film side-on, with no one moving '
           'behind you and both arms visible.')


def tracking_quality(keypoints, scores, seconds, side, *, policy=POLICY) -> dict:
    """dict(status 'ok' / 'unreliable' / 'not_enough_data', shares, steps, reasons, version, policy)."""
    kp = np.asarray(keypoints, dtype=np.float64)
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64))
    t = np.asarray(seconds, dtype=np.float64)
    ok = np.isfinite(kp).all(axis=2) & np.any(kp != 0, axis=2) & (sc >= policy.min_pose_score)
    result = dict(version=VERSION, side=side, policy=asdict(policy))
    if len(t) < 2:
        return dict(result, status='not_enough_data', reasons=[])
    dt = np.diff(t)
    positive = dt[dt > 0]
    step = float(np.median(positive)) if len(positive) else np.inf
    regular = (dt > 0) & (dt <= policy.max_step_gap_factor * step)

    elbow = joint_angle(kp, ok.astype(np.float64), ARMS[side])[0]
    d_elbow = np.abs(np.diff(elbow))
    e_ok = regular & np.isfinite(d_elbow)
    e_bad = np.zeros(len(dt), dtype=bool)
    e_bad[e_ok] = d_elbow[e_ok] / dt[e_ok] > policy.max_elbow_speed_deg_s

    s, h = TORSO[side]
    torso = np.linalg.norm(kp[:, s] - kp[:, h], axis=1)
    torso = float(np.nanmedian(np.where(ok[:, s] & ok[:, h], torso, np.nan))) if (ok[:, s] & ok[:, h]).any() else np.nan
    centre = kp[:, [5, 6, 11, 12]].mean(axis=1)
    c_seen = ok[:, [5, 6, 11, 12]].all(axis=1)
    c_ok = regular & c_seen[1:] & c_seen[:-1]
    c_bad = np.zeros(len(dt), dtype=bool)
    if np.isfinite(torso) and torso > 0:
        speed = np.linalg.norm(np.diff(centre, axis=0), axis=1) / torso
        c_bad[c_ok] = speed[c_ok] / dt[c_ok] > policy.max_centre_speed_torso_s
    else:
        c_ok[:] = False

    steps = dict(elbow=int(e_ok.sum()), centre=int(c_ok.sum()))
    if max(steps.values()) < policy.min_steps:
        return dict(result, status='not_enough_data', steps=steps, reasons=[])
    share = dict(elbow=float(e_bad.sum() / steps['elbow']) if steps['elbow'] else None,
                 centre=float(c_bad.sum() / steps['centre']) if steps['centre'] else None)
    reasons = [name for name, value in share.items() if value is not None and value > policy.max_bad_step_share]
    labels = dict(elbow='elbow_angle_jumps', centre='body_jumps_between_frames')
    return dict(result, status='unreliable' if reasons else 'ok', bad_step_share=share, steps=steps,
                bad_steps=int((e_bad | c_bad).sum()), reasons=[labels[r] for r in reasons],
                bad_times_sec=[round(float(x), 2) for x in t[1:][e_bad | c_bad]][:50],
                message=MESSAGE if reasons else '')


def apply_to_report(result, folder, *, policy=POLICY):
    """Push-up review report: add tracking_quality; when unreliable, say so in summary and warnings.

    The count is still shown (it is evidence), but flagged; assess_report then refuses to judge form.
    """
    from pathlib import Path
    from offline_analysis.smoothing import measurement_keypoints
    try:
        with np.load(Path(folder)/'pose.npz', allow_pickle=False) as saved:
            keypoints, scores, ids = measurement_keypoints(saved), saved['scores'], saved['frame_ids']
    except (OSError, KeyError, ValueError):
        return result
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    side = result.get('arm') or max(ARMS, key=lambda s: int((scores[:, list(ARMS[s])] >= policy.min_pose_score).all(axis=1).sum()))
    quality = tracking_quality(keypoints, scores, ids / 15., side, policy=policy)
    result = dict(result, tracking_quality=quality)
    if quality['status'] == 'unreliable':
        result['summary'] = 'Count may be wrong: pose tracking was unstable. ' + result.get('summary', '')
        result['warnings'] = list(result.get('warnings', [])) + [MESSAGE]
    return result
