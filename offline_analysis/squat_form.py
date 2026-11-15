"""Squat phases and form checks, by camera view.

Phases come from HIP HEIGHT above the ankles in torso lengths (x100), not from
the knee angle: from the front the thigh moves toward the camera and the 2D
knee angle barely changes, while hip height drops in every view. The valley
segmenter is the push-up one (pushup_phases.label_signal).

Checks were chosen per view BEFORE any bad-form clip was measured:

    side   depth          lowest knee angle (hip-knee-ankle)   too open   -> not deep enough
    side   lockout        highest knee angle                   too closed -> not standing fully
    side   forward_lean   largest torso angle from vertical    too large  -> excessive forward lean
    front  knee_valgus    knee inside the hip-ankle line, as a share of hip width -> knees caving in

Norms, thresholds and the clip rule are those of form_norms.py; evaluation in
scripts/evaluate_form_norms.py --exercise squat.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from offline_analysis.features import joint_angle
from offline_analysis.form_norms import POLICY, _valid, near_side
from offline_analysis.normalization import _timeline
from offline_analysis.pushup_phases import POLICY as PHASE_POLICY, label_signal


VERSION = 'squat_form_v1'
LEG = {'left': (5, 11, 13, 15), 'right': (6, 12, 14, 16)}       # shoulder hip knee ankle

SQUAT_CHECKS = {
    'depth': dict(unit='degrees', error='high', message='Not deep enough: the knee stayed at {value:.0f} deg; correct reps reached {low:.0f}-{high:.0f} deg.'),
    'lockout': dict(unit='degrees', error='low', message='Not standing fully: the knee opened to {value:.0f} deg; correct reps reached {low:.0f}-{high:.0f} deg.'),
    'forward_lean': dict(unit='degrees', error='high', message='Excessive forward lean: the torso tilted {value:.0f} deg from vertical; correct reps stayed within {high:.0f} deg.'),
    'knee_valgus': dict(unit='hip_width', error='high', message='Knees caving in: a knee moved {value_pct:.0f}% of hip width inside the hip-ankle line; correct reps stayed within {high_pct:.0f}%.'),
    # Needs Halpe-26 foot keypoints (feet.npz); COCO-17 has no heel or toe.
    'heel_lift': dict(unit='degrees', error='high', message='Heels lifting: the heel rose {value:.0f} deg above the toe line; correct reps stayed within {high:.0f} deg.'),
}
VIEW_CHECKS = {'side': ('depth', 'lockout', 'forward_lean'), 'front': ('knee_valgus',)}
ISSUE_LABELS = {'depth': 'not deep enough', 'lockout': 'not standing fully',
                'forward_lean': 'excessive forward lean', 'knee_valgus': 'knees caving in',
                'heel_lift': 'heels lifting'}
FOOT = {'left': dict(heel=24, toe=20), 'right': dict(heel=25, toe=21)}     # Halpe-26 indices


def checks_for(view, names=None):
    return {name: SQUAT_CHECKS[name] for name in (names or VIEW_CHECKS[view])}


def foot_pitch(feet_keypoints, feet_scores, side, policy=POLICY):
    """Per sample: angle of the heel->big-toe line from horizontal, + when the heel is higher.

    Side view only: from the front the heel is hidden behind the foot. NaN where
    either point is below the confidence gate or the foot is seen end-on.
    """
    p = np.asarray(feet_keypoints, dtype=np.float64)
    c = np.asarray(feet_scores, dtype=np.float64)
    heel, toe = FOOT[side]['heel'], FOOT[side]['toe']
    d = p[:, toe] - p[:, heel]
    seen = (c[:, heel] >= policy.min_pose_score) & (c[:, toe] >= policy.min_pose_score) & (np.abs(d[:, 0]) > 1e-6)
    pitch = np.degrees(np.arctan2(d[:, 1], np.abs(d[:, 0])))        # image y down: toe lower = heel up
    return np.where(seen, pitch, np.nan)


def heel_lift(feet, frame_ids, side, policy=POLICY):
    """P95 foot pitch over the samples of one rep (by source frame id), or None."""
    rows = np.flatnonzero(np.isin(feet['frame_ids'], frame_ids))
    if not len(rows):
        return None
    pitch = foot_pitch(feet['keypoints'][rows], feet['scores'][rows], side, policy)
    seen = np.isfinite(pitch)
    if seen.sum() < policy.min_samples or seen.sum() / len(frame_ids) < policy.min_visible:
        return None
    return float(np.percentile(pitch[seen], 95))


@dataclass(frozen=True)
class SquatPhasePolicy:
    min_hip_drop: float = 25.        # x100 torso lengths: a valley shallower than 0.25 torso is not a rep


def hip_height(keypoints, scores, policy=POLICY):
    """Per sample: (ankle y - hip y) / median torso length x 100. NaN where unseen."""
    p, ok = _valid(keypoints, scores, policy)
    hips = np.where(ok[:, [11, 12], None], p[:, [11, 12]], np.nan)
    ankles = np.where(ok[:, [15, 16], None], p[:, [15, 16]], np.nan)
    shoulders = np.where(ok[:, [5, 6], None], p[:, [5, 6]], np.nan)
    with np.errstate(invalid='ignore'), np.testing.suppress_warnings() as s:
        s.filter(RuntimeWarning)
        hip_y, ankle_y = np.nanmean(hips[..., 1], axis=1), np.nanmean(ankles[..., 1], axis=1)
        torso = np.linalg.norm(np.nanmean(shoulders, axis=1) - np.nanmean(hips, axis=1), axis=1)
    scale = np.nanmedian(torso) if np.isfinite(torso).sum() >= policy.min_samples else np.nan
    return 100 * (ankle_y - hip_y) / scale


def squat_phases(keypoints, scores, seconds, segments, *, policy=POLICY):
    t, runs = _timeline(seconds, segments)
    signal = hip_height(keypoints, scores, policy)
    phase_policy = PHASE_POLICY.__class__(**{**PHASE_POLICY.__dict__,
                                            'min_amplitude_deg': SquatPhasePolicy.min_hip_drop})
    states, smoothed, bridged = label_signal(signal, t, runs, phase_policy)
    return dict(states=states, hip_height=smoothed, bridged=bridged, version=VERSION)


def view_of(ratio, policy=None):
    """'side' / 'front' / None from shoulder width / torso length (calibrated; see SquatViewPolicy)."""
    policy = policy or VIEW_POLICY
    if ratio is None:
        return None
    if ratio <= policy.side_max:
        return 'side'
    if ratio >= policy.front_min:
        return 'front'
    return None


@dataclass(frozen=True)
class SquatViewPolicy:
    # Calibrated on the dataset's squat view labels (2026-11-10): side 0.06-0.18,
    # diagonal 0.40-0.73, front 0.60-0.95. Side/diagonal separate cleanly (0.29 =
    # midpoint). Front and diagonal OVERLAP; 0.74 sits above every diagonal clip,
    # so it refuses 6 of 10 genuine front clips rather than misread a diagonal one.
    side_max: float = .29
    front_min: float = .74


VIEW_POLICY = SquatViewPolicy()


def _percentile(values, q):
    good = values[np.isfinite(values)]
    return float(np.percentile(good, q)), float(np.isfinite(values).mean())


def rep_features(keypoints, scores, rows, view, side, policy=POLICY):
    p, ok = _valid(keypoints, scores, policy)
    p, ok = p[rows], ok[rows]
    out = dict(view=view, side=side, samples=int(len(rows)))
    if view == 'side':
        shoulder, hip, knee, ankle = LEG[side]
        knee_deg, _ = joint_angle(p, np.where(ok, 1., 0.), (hip, knee, ankle))
        torso = p[:, shoulder] - p[:, hip]
        lean = np.degrees(np.arctan2(np.abs(torso[:, 0]), -torso[:, 1]))     # 0 = upright
        lean = np.where(ok[:, shoulder] & ok[:, hip], lean, np.nan)
        for name, series, q in (('depth', knee_deg, 5), ('lockout', knee_deg, 95), ('forward_lean', lean, 95)):
            seen = np.isfinite(series)
            out[name] = (float(np.percentile(series[seen], q))
                         if seen.mean() >= policy.min_visible and seen.sum() >= policy.min_samples else None)
    elif view == 'front':
        mid = (p[:, 11, 0] + p[:, 12, 0]) / 2
        width = np.abs(p[:, 11, 0] - p[:, 12, 0])
        inward = []
        for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
            seen = ok[:, [11, 12, hip, knee, ankle]].all(axis=1) & (width > 1e-6)
            dy = p[:, ankle, 1] - p[:, hip, 1]
            line_x = p[:, hip, 0] + (p[:, ankle, 0] - p[:, hip, 0]) * (p[:, knee, 1] - p[:, hip, 1]) / np.where(np.abs(dy) > 1e-6, dy, np.nan)
            toward_mid = np.sign(p[:, hip, 0] - mid)
            inward.append(np.where(seen, (line_x - p[:, knee, 0]) * toward_mid / np.maximum(width, 1e-6), np.nan))
        both = np.fmax(*inward)                     # the worse knee in each sample
        seen = np.isfinite(both)
        out['knee_valgus'] = (float(np.percentile(both[seen], 95))
                              if seen.mean() >= policy.min_visible and seen.sum() >= policy.min_samples else None)
    return out


def analyse_pose_file(pose_path, *, cfr_fps=15., view=None, policy=POLICY):
    """Segment a stored pose file like a squat upload, classify the view, measure each rep."""
    from offline_analysis.form_norms import shoulder_ratio
    from offline_analysis.pushup_phases import posture_gate
    from offline_analysis.segmentation import segment_repetitions
    from offline_analysis.smoothing import measurement_keypoints
    from scripts.prepare_offline_pose import load_pose_input
    _, scores, seconds, segments, ids, _ = load_pose_input(pose_path, cfr_fps=cfr_fps)
    with np.load(pose_path, allow_pickle=False) as saved:
        keypoints = measurement_keypoints(saved)
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)]) - 1
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    phases = squat_phases(keypoints, scores, seconds, segments, policy=policy)
    reps, _ = segment_repetitions(seconds, phases['states'], segments)
    side = near_side(scores)
    reps, _, _ = posture_gate(keypoints, scores, reps, side)
    ratio = shoulder_ratio(keypoints, scores, policy)
    measured_view = view or view_of(ratio)
    feet = None
    feet_path = Path(pose_path).with_name('feet.npz')
    if feet_path.exists():
        with np.load(feet_path, allow_pickle=False) as saved:
            feet = dict(keypoints=saved['keypoints'], scores=saved['scores'], frame_ids=saved['frame_ids'])
    rows = []
    for r in reps:
        features = (rep_features(keypoints, scores, np.arange(r.start, r.end + 1), measured_view, side, policy)
                    if measured_view else {})
        if measured_view == 'side' and feet is not None:
            features['heel_lift'] = heel_lift(feet, ids[r.start:r.end + 1], side, policy)
        rows.append(dict(start_sec=float(seconds[r.start]), end_sec=float(seconds[r.end]), **features))
    return dict(side=side, shoulder_ratio=ratio, view=measured_view, reps=rows)
