"""Push-up form checks against ranges measured from correct-form repetitions.

Not a learned score. Each repetition gets four explicit checks, each compared
with the distribution of the same measurement over repetitions that a public
dataset labels as correct form (built by scripts/build_form_norms.py):

    depth     lowest elbow angle in the rep        too open   -> "not deep enough"
    lockout   highest elbow angle in the rep       too closed -> "arms not fully extended"
    hip_sag   hip below the shoulder-ankle line    too far    -> "hips sagging"
    hip_pike  hip above the shoulder-ankle line    too far    -> "hips piked"

hip_sag / hip_pike come from ONE signed perpendicular offset (fraction of the
shoulder-ankle length), oriented with the image floor, so they are mirror
invariant and, unlike the unsigned body-line angle, tell a sag from a pike.

A check fires when the value is more than `threshold` robust standard
deviations past the correct-form median in its error direction. The threshold
and the clip rule were fixed BEFORE looking at the bad-form clips; see
scripts/evaluate_form_norms.py for how well this separates the dataset labels.
All measurements are 2D and side-view only: the view is checked, not assumed.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from offline_analysis.features import joint_angle


VERSION = 'pushup_form_norms_v1'
# v2 (2026-11-12): same values as v1; its evaluation refuses clips with unstable tracking
# (offline_analysis/tracking_quality.py), as the app does. v1 is kept for the record.
# v3 (2026-11-13): rebuilt after POSEFIX-3 (pose model honours the person box); v1/v2 were
# built from poses that could follow a bystander. Kept for the record.
# v4 (2026-11-13): final poses (box honoured, person locked, tight per-frame box, no extra
# padding). v3 was an intermediate build on static-box poses and is not used.
# v5 (2026-11-13): as v4, plus the hands-planted gate in rep segmentation.
# v6 (2026-11-14): as v5, plus the squat rules (wrists below the hips, knees still).
NORMS_PATH = Path(__file__).resolve().parents[1]/'results/form_norms/pushup_side_v6.json'
NEAR = {'left': (5, 7, 9, 11, 13, 15), 'right': (6, 8, 10, 12, 14, 16)}   # shoulder elbow wrist hip knee ankle

CHECKS = {
    'depth': dict(unit='degrees', error='high', message='Not deep enough: the elbow stayed at {value:.0f} deg; correct reps reached {low:.0f}-{high:.0f} deg.'),
    'lockout': dict(unit='degrees', error='low', message='Arms not fully extended: the elbow opened to {value:.0f} deg; correct reps reached {low:.0f}-{high:.0f} deg.'),
    'hip_sag': dict(unit='body_length', error='high', message='Hips sagging: {value_pct:.0f}% of body length below the shoulder-ankle line; correct reps stayed within {high_pct:.0f}%.'),
    'hip_pike': dict(unit='body_length', error='high', message='Hips piked: {value_pct:.0f}% of body length above the shoulder-ankle line; correct reps stayed within {high_pct:.0f}%.'),
}


@dataclass(frozen=True)
class FormPolicy:
    min_pose_score: float = .3
    min_visible: float = .8              # share of a rep's samples where a check's joints are seen
    min_samples: int = 5
    threshold: float = 2.                # robust z beyond the correct-form median (fixed a priori)
    floor_degrees: float = 4.            # smallest sigma for angle checks (pose noise)
    floor_fraction: float = .015         # smallest sigma for hip offsets
    # Shoulder width / torso length above this = not side-on. Calibrated on the
    # dataset's view labels (2026-11-10): side 0.09-0.33, diagonal 0.45-1.26,
    # front 0.85-4.66; 0.39 is the midpoint of the side/diagonal gap.
    max_shoulder_ratio: float = .39
    min_body_horizontal: float = .5      # |dx| / |shoulder-ankle| below this = body not horizontal
    clip_flag_share: float = .5          # a clip is "flagged" when at least this share of reps fail


POLICY = FormPolicy()


def _valid(keypoints, scores, policy):
    p, c = np.asarray(keypoints, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    return p, (np.isfinite(p).all(axis=2) & np.any(p != 0, axis=2) & np.isfinite(c) & (c >= policy.min_pose_score))


def near_side(scores):
    """The body side facing the camera: higher mean confidence over its six joints.

    In a side view the pose model still returns the far side, but with lower
    confidence. One side is used for the whole clip.
    """
    c = np.nan_to_num(np.asarray(scores, dtype=np.float64))
    return max(NEAR, key=lambda side: float(c[:, list(NEAR[side])].mean()))


def shoulder_ratio(keypoints, scores, policy=POLICY):
    """Median shoulder width / torso length: small side-on, large facing the camera."""
    p, ok = _valid(keypoints, scores, policy)
    both = ok[:, [5, 6, 11, 12]].all(axis=1)
    if both.sum() < policy.min_samples:
        return None
    width = np.linalg.norm(p[both, 5] - p[both, 6], axis=1)
    torso = np.linalg.norm(p[both][:, [5, 6]].mean(axis=1) - p[both][:, [11, 12]].mean(axis=1), axis=1)
    keep = torso > 1e-6
    return float(np.median(width[keep] / torso[keep])) if keep.sum() >= policy.min_samples else None


def signed_hip_offset(points, ok, side, policy=POLICY):
    """Per sample: hip distance from the shoulder-ankle line / that line's length.

    Positive = hip below the line (toward the image floor) = sag; negative = pike.
    NaN where the three joints are not all visible or the body is not horizontal.
    """
    s, _, _, h, _, a = NEAR[side]
    seen = ok[:, [s, h, a]].all(axis=1)
    d = points[:, a] - points[:, s]
    v = points[:, h] - points[:, s]
    length = np.linalg.norm(d, axis=1)
    horizontal = np.abs(d[:, 0]) >= policy.min_body_horizontal * np.maximum(length, 1e-9)
    cross = d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]
    offset = cross / np.maximum(length, 1e-9) ** 2 * np.sign(d[:, 0])
    return np.where(seen & horizontal & (length > 1e-6), offset, np.nan)


def rep_features(keypoints, scores, rows, side, policy=POLICY):
    """Measurements for one repetition given its source rows (start..end inclusive)."""
    p, ok = _valid(keypoints, scores, policy)
    p, ok = p[rows], ok[rows]
    shoulder, elbow, wrist = NEAR[side][:3]
    elbow_deg, _ = joint_angle(p, np.where(ok, 1., 0.), (shoulder, elbow, wrist))
    offset = signed_hip_offset(p, ok, side, policy)
    out = dict(side=side, samples=int(len(rows)))
    arm_seen, hip_seen = np.isfinite(elbow_deg), np.isfinite(offset)
    out['arm_visible'], out['hip_visible'] = float(arm_seen.mean()), float(hip_seen.mean())
    arm_ok = arm_seen.mean() >= policy.min_visible and arm_seen.sum() >= policy.min_samples
    hip_ok = hip_seen.mean() >= policy.min_visible and hip_seen.sum() >= policy.min_samples
    low, high = np.percentile(elbow_deg[arm_seen], [5, 95]) if arm_ok else (None, None)
    out['depth'] = float(low) if arm_ok else None
    out['lockout'] = float(high) if arm_ok else None
    out['hip_sag'] = float(np.percentile(offset[hip_seen], 95)) if hip_ok else None
    out['hip_pike'] = float(np.percentile(-offset[hip_seen], 95)) if hip_ok else None
    return out


def analyse_pose_file(pose_path, *, cfr_fps=15., policy=POLICY):
    """Segment a stored pose file exactly like a push-up upload, then measure each rep."""
    from offline_analysis.pushup_phases import hands_planted_gate, posture_gate, pushup_phases
    from offline_analysis.segmentation import segment_repetitions
    from offline_analysis.smoothing import measurement_keypoints
    from scripts.prepare_offline_pose import load_pose_input
    _, scores, seconds, segments, ids, _ = load_pose_input(pose_path, cfr_fps=cfr_fps)
    with np.load(pose_path, allow_pickle=False) as saved:
        keypoints = measurement_keypoints(saved)
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)]) - 1
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    states = pushup_phases(keypoints, scores, seconds, segments)
    reps, _ = segment_repetitions(seconds, states['states'], segments)
    reps, _, _ = posture_gate(keypoints, scores, reps, states['side'])
    reps, _ = hands_planted_gate(keypoints, scores, reps, states['side'])
    side = near_side(scores)
    from offline_analysis.tracking_quality import tracking_quality
    tracking = tracking_quality(keypoints, scores, seconds, states['side'])['status']
    return dict(side=side, shoulder_ratio=shoulder_ratio(keypoints, scores, policy), tracking=tracking,
                reps=[dict(start_sec=float(seconds[r.start]), end_sec=float(seconds[r.end]),
                           **rep_features(keypoints, scores, np.arange(r.start, r.end + 1), side, policy))
                      for r in reps])


def build_norms(rep_rows, provenance, *, view='side', policy=POLICY, checks=None, exercise='pushup'):
    """rep_rows: feature dicts of CORRECT-form reps (each with a 'subject' key)."""
    norms = {}
    for name, spec in (checks or CHECKS).items():
        values = np.array([r[name] for r in rep_rows if r.get(name) is not None], dtype=float)
        subjects = sorted({r['subject'] for r in rep_rows if r.get(name) is not None})
        if len(values) < policy.min_samples or len(subjects) < 2:
            norms[name] = dict(status='insufficient_data', reps=int(len(values)), subjects=len(subjects))
            continue
        median = float(np.median(values))
        mad_sigma = float(1.4826 * np.median(np.abs(values - median)))
        floor = policy.floor_degrees if spec['unit'] == 'degrees' else policy.floor_fraction
        sigma = max(mad_sigma, floor)
        norms[name] = dict(status='measured', unit=spec['unit'], error_direction=spec['error'],
                           median=median, sigma=sigma, floor_applied=bool(mad_sigma < floor),
                           p05=float(np.percentile(values, 5)), p95=float(np.percentile(values, 95)),
                           reps=int(len(values)), subjects=len(subjects))
    return dict(version=VERSION, exercise=exercise, view=view, policy=asdict(policy), checks=norms,
                provenance=provenance,
                interpretation='range_of_correct_form_reps_in_one_public_dataset_not_a_medical_standard')


def check_rep(features, norms, policy=POLICY, checks=None):
    """Compare one rep's measurements with the norms. Never invents a value."""
    specs = checks or CHECKS
    checks, issues = [], []
    for name, spec in specs.items():
        norm, value = norms['checks'].get(name, {}), features.get(name)
        item = dict(check=name, value=value, unit=spec['unit'])
        if norm.get('status') != 'measured':
            item.update(status='no_reference_data')
        elif value is None:
            item.update(status='not_measured', reason='joints_not_visible_enough')
        else:
            z = (value - norm['median']) / norm['sigma']
            past = z if spec['error'] == 'high' else -z
            low = norm['median'] - policy.threshold * norm['sigma']
            high = norm['median'] + policy.threshold * norm['sigma']
            item.update(z=float(z), correct_median=norm['median'],
                        correct_limit=float(high if spec['error'] == 'high' else low),
                        status='outside_correct_range' if past > policy.threshold else 'within_correct_range')
            if item['status'] == 'outside_correct_range':
                # Angles: show the observed P5-P95 of correct reps. Offsets: the limit.
                item['message'] = spec['message'].format(
                    value=value, low=norm['p05'], high=norm['p95'],
                    value_pct=100 * value, high_pct=100 * high)
                issues.append(name)
        checks.append(item)
    measured = [c for c in checks if c['status'] in ('within_correct_range', 'outside_correct_range')]
    status = ('not_assessed' if not measured else 'issues_found' if issues else
              'within_correct_range' if len(measured) == len(checks) else 'partly_within_correct_range')
    return dict(status=status, issues=issues, checks=checks)


def load_norms(path, exercise='pushup'):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('version') != VERSION or data.get('exercise') != exercise:
        raise ValueError('Unsupported form norms file')
    return data


ISSUE_LABELS = {'depth': 'not deep enough', 'lockout': 'arms not fully extended',
                'hip_sag': 'hips sagging', 'hip_pike': 'hips piked'}


def _setup(exercise, keypoints, scores, ratio, policy, norms_path):
    """What to check for this exercise and camera view; None when the view is refused.

    Returns dict(view, norms_path, checks, labels, side, features(rows), joints)
    where joints maps each check to the (joint, neighbour, neighbour) triplets
    coloured on the video.
    """
    side = near_side(scores)
    near = NEAR[side]                                        # shoulder elbow wrist hip knee ankle
    if exercise == 'pushup':
        if ratio is None or ratio > policy.max_shoulder_ratio:
            return None
        elbow, hip = (near[1], near[0], near[2]), (near[3], near[0], near[4])
        return dict(view='side', norms_path=norms_path or NORMS_PATH, checks=CHECKS, labels=ISSUE_LABELS,
                    side=side, features=lambda rows: rep_features(keypoints, scores, rows, side, policy),
                    joints={'depth': [elbow], 'lockout': [elbow], 'hip_sag': [hip], 'hip_pike': [hip]})
    from offline_analysis import squat_form
    view = squat_form.view_of(ratio)
    if view is None:
        return None
    paths = norms_path if isinstance(norms_path, dict) else {}
    knee, hip = (near[4], near[3], near[5]), (near[3], near[0], near[4])
    both_knees = [(13, 11, 15), (14, 12, 16)]
    return dict(view=view, norms_path=paths.get(view, NORMS_PATH.parent/f'squat_{view}_v1.json'),
                checks=squat_form.checks_for(view), labels=squat_form.ISSUE_LABELS, side=side,
                features=lambda rows: squat_form.rep_features(keypoints, scores, rows, view, side, policy),
                joints={'depth': [knee], 'lockout': [knee], 'forward_lean': [hip], 'knee_valgus': both_knees,
                        'heel_lift': [(near[5], near[4], -1)]})


REFUSED_VIEW = {
    'pushup': ('Form is judged only from a side-on camera: in testing, the same checks were worse than '
               'chance from a diagonal view. Film from the side to get a form check.'),
    'squat': ('Squat form is judged from a side-on or front-on camera only; this video looks diagonal. '
              'Film from the side (depth, lean) or from the front (knees) to get a form check.'),
}


# Exercises whose form check separated the dataset's good and bad clips well
# enough to show. Squats were evaluated on 2026-11-10 and did NOT (balanced
# accuracy 0.575 side, 0.40 front, 0.40 diagonal): the dataset's bad squats are
# mostly heel lifts (no foot keypoints in COCO-17) and hands-on-knees collapse,
# not the depth / lean / knee-tracking errors that were checked. A heel-lift
# check on Halpe-26 foot keypoints also failed (0.475 alone, 0.55 combined):
# the absolute heel->toe pitch carries a per-camera offset of -5 to +9 degrees.
# Re-run on 2026-11-13 after the pose fix (box honoured, tight per-frame box): still not
# separated (side 0.475, front 0.40, diagonal 0.40, heel 0.575, heel + side 0.55).
ENABLED = frozenset({'pushup'})
NOT_VALIDATED = {
    'squat': dict(message=('Squat form is not judged yet. In testing, the squat checks (depth, standing up, '
                           'forward lean, knee tracking) did not tell good from bad squats: they flagged 1 of 5 '
                           'bad side-view clips and 0 of 5 bad front-view clips. A heel-lift check with foot keypoints '
                           'was also tested and flagged only 2 of 5 bad clips: camera angle shifts the measured '
                           'heel line by up to 14 degrees between videos.'),
                  # Re-run 2026-11-13 on the fixed poses (the 2026-11-10/11 numbers were 0.575 / 0.40 /
                  # 0.40 / 0.475 / 0.55 on poses that could follow a bystander).
                  evaluation=dict(side=dict(balanced_accuracy=.475, bad_flagged=1, bad_total=5, good_passed=3, good_total=4),
                                  front=dict(balanced_accuracy=.4, bad_flagged=0, bad_total=5, good_passed=4, good_total=5),
                                  diagonal=dict(balanced_accuracy=.4, bad_flagged=2, bad_total=5, good_passed=2, good_total=5),
                                  heel_lift=dict(balanced_accuracy=.575, bad_flagged=2, bad_total=5, good_passed=3, good_total=4),
                                  heel_lift_plus_side_checks=dict(balanced_accuracy=.55, bad_flagged=3, bad_total=5, good_passed=2, good_total=4),
                                  # Independent CC BY 4.0 tests, 2026-11-11 (see results/form_norms/zenodo_*):
                                  zenodo_18859797_keypoints=dict(error_flagged=.818, standard_passed=.881, shallow_flagged=.739,
                                                                 people=17, note='MediaPipe keypoints; good-morning is 1 person'),
                                  zenodo_17558630_images=dict(bad_heel_flagged=1.0, bad_back_flagged=.596, good_passed=1.0,
                                                              criterion_passed=False, note='test = 2 people, video frames'),
                                  files=['squat_side_rejected_evaluation.json', 'squat_front_rejected_evaluation.json',
                                         'squat_diagonal_rejected_evaluation.json', 'squat_side_heel_rejected_evaluation.json',
                                         'squat_side_heel_combined_rejected_evaluation.json'])),
}


def assess_report(report, folder, *, norms_path=None, policy=POLICY, enabled=ENABLED):
    """Add form_check to a review report (in memory). Never raises for missing evidence.

    norms_path: one file (push-ups) or {view: file} (squats); default: results/form_norms.
    """
    result = dict(report, reps=[dict(rep) for rep in report.get('reps', [])])
    exercise = report.get('exercise', 'pullup')
    if exercise in NOT_VALIDATED and exercise not in enabled:
        result['form_check'] = dict(status='not_validated', exercise=exercise, **NOT_VALIDATED[exercise])
        return result
    if (report.get('tracking_quality') or {}).get('status') == 'unreliable':
        result['form_check'] = dict(status='tracking_unreliable', exercise=exercise,
                                    reasons=report['tracking_quality']['reasons'],
                                    message=report['tracking_quality']['message'])
        return result
    if exercise not in REFUSED_VIEW:
        result['form_check'] = dict(status='no_reference_data', exercise=exercise,
            message='No validated correct-form data for this exercise yet, so form is not judged.')
        return result
    try:
        from offline_analysis.smoothing import measurement_keypoints
        with np.load(Path(folder)/'pose.npz', allow_pickle=False) as saved:
            keypoints, scores, ids = measurement_keypoints(saved), saved['scores'], saved['frame_ids']
    except (OSError, KeyError, ValueError):
        result['form_check'] = dict(status='unavailable', exercise=exercise, message='Pose data for this review is unavailable.')
        return result
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    ratio = shoulder_ratio(keypoints, scores, policy)
    setup = _setup(exercise, keypoints, scores, ratio, policy, norms_path)
    if setup is None:
        result['form_check'] = dict(status='view_not_supported', exercise=exercise, shoulder_ratio=ratio,
                                    message=REFUSED_VIEW[exercise])
        return result
    try:
        norms = load_norms(setup['norms_path'], exercise)
    except (OSError, ValueError, KeyError):
        result['form_check'] = dict(status='no_reference_data', exercise=exercise, view=setup['view'],
            message=f'Correct-form reference data for this camera view ({setup["view"]}) is not installed.')
        return result
    if norms.get('view') != setup['view']:
        result['form_check'] = dict(status='no_reference_data', exercise=exercise, view=setup['view'],
                                    message='Installed reference data is for another camera view.')
        return result
    summary = dict(exercise=exercise, view=setup['view'], shoulder_ratio=ratio, threshold=policy.threshold,
                   reference=dict(version=norms['version'], dataset=norms['provenance'].get('dataset'),
                                  subjects=len(norms['provenance'].get('subjects', [])),
                                  reps=max(c.get('reps', 0) for c in norms['checks'].values())),
                   evaluation=norms.get('evaluation'))
    seconds = ids / 15.
    counts, within, assessed = {}, 0, 0
    for rep in result['reps']:
        rows = np.flatnonzero((seconds >= rep['start_sec'] - 1e-6) & (seconds <= rep['end_sec'] + 1e-6))
        verdict = check_rep(setup['features'](rows), norms, policy, checks=setup['checks'])
        rep['form_check'] = dict(verdict, side=setup['side'], view=setup['view'],
                                 issue_labels=[setup['labels'][i] for i in verdict['issues']])
        if verdict['status'] != 'not_assessed':
            assessed += 1
            within += not verdict['issues']
        for issue in verdict['issues']:
            counts[issue] = counts.get(issue, 0) + 1
    if not assessed:
        result['form_check'] = dict(summary, status='not_assessed', side=setup['side'],
                                    message='Joints were not visible enough in any repetition to check form.')
        return result
    parts = [f'{n} {"rep" if n == 1 else "reps"} {setup["labels"][k]}' for k, n in sorted(counts.items(), key=lambda kv: -kv[1])]
    result['form_check'] = dict(summary, status='assessed', side=setup['side'], reps_assessed=assessed,
        reps_within=within, issue_counts=counts, issue_labels={k: setup['labels'][k] for k in counts},
        joints={k: [list(t) for t in v] for k, v in setup['joints'].items() if k in setup['checks']},
        message=(f'{within} of {assessed} reps within the correct-form range'
                 + ('.' if not parts else ': ' + ', '.join(parts) + '.')))
    return result


def write_form_overlay(report, folder, path):
    """Per-sample joint codes for the review video, in the joint-band overlay format.

    One channel per check; its joints (from form_check['joints']) are green while
    the check passes and red during a rep where it fails. Nothing is drawn
    outside assessed reps.
    """
    check = report.get('form_check', {})
    if check.get('status') != 'assessed':
        return False
    with np.load(Path(folder)/'pose.npz', allow_pickle=False) as saved:
        seconds = saved['frame_ids'] / 15.
    names = list(check['joints'])
    codes = np.full((len(seconds), len(names)), -1, dtype=np.int8)
    for rep in report['reps']:
        verdict = rep.get('form_check')
        if not verdict:
            continue
        rows = (seconds >= rep['start_sec'] - 1e-6) & (seconds <= rep['end_sec'] + 1e-6)
        status = {c['check']: c['status'] for c in verdict['checks']}
        for k, name in enumerate(names):
            if status.get(name) == 'outside_correct_range':
                codes[rows, k] = 2
            elif status.get(name) == 'within_correct_range':
                codes[rows, k] = 0
    if not (codes >= 0).any():
        return False
    width = max(len(v) for v in check['joints'].values())
    joints = np.full((len(names), width, 3), -1, dtype=np.int16)
    for k, name in enumerate(names):
        for j, triplet in enumerate(check['joints'][name]):
            joints[k, j] = triplet
    reference = check['reference']
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, version='joint_bands_v1', seconds=seconds, codes=codes,
                            channels=tuple(names), channel_joints=joints, side=check['side'], diagnostic=False,
                            legend_words=('CORRECT RANGE', '', 'OUTSIDE CORRECT RANGE'),
                            legend_note=f'vs correct-form reps of {reference["subjects"]} people ({check["view"]} view) | 2D estimate')
    return True