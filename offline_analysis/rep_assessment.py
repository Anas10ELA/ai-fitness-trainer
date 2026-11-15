"""Descriptive per-cycle measurements, never a form grade or fatigue diagnosis."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from offline_analysis.features import joint_angle
from offline_analysis.smoothing import CAUSAL, RTS, measurement_keypoints


@dataclass(frozen=True)
class MeasurementPolicy:
    min_pose_score: float = .15
    min_phase_coverage: float = .8
    max_sample_gap_sec: float = .1
    min_unique_samples: int = 5
    min_set_cycles: int = 3


POLICY = MeasurementPolicy()
VERSION = 'descriptive_rep_v3'


def _load_geometry(folder):
    with np.load(folder/'pose.npz', allow_pickle=False) as pose, \
            np.load(folder/'prediction.npz', allow_pickle=False) as prediction, \
            np.load(folder/'sessions.npz', allow_pickle=False) as sessions:
        # Two-pass smoothed keypoints when stored: the causal ones lag and clip
        # the turning points this module measures.
        xy, scores, ids = measurement_keypoints(pose), pose['scores'], pose['frame_ids']
        smoothing = RTS if 'rts_keypoints' in pose.files else CAUSAL
        tracks = pose['track_ids']
        times, rows = prediction['grid_seconds'], prediction['source_rows']
        segments = prediction['grid_segments']
        if (xy.shape != (len(ids), 17, 2) or scores.shape != xy.shape[:2]
                or tracks.shape != ids.shape or not np.isfinite(tracks).all()
                or times.ndim != 1 or not len(times)
                or rows.shape != times.shape or rows.dtype.kind not in 'iu'
                or np.any(np.diff(rows) < 0)
                or segments.shape != times.shape or np.any(rows < 0)
                or np.any(rows >= len(ids)) or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
                or not np.array_equal(times, sessions['grid_seconds'])
                or not np.array_equal(ids[rows], prediction['source_frame_ids'])):
            raise ValueError('Pose, prediction and session alignment mismatch')
        xy, scores = xy[rows], scores[rows]
        valid = (np.isfinite(xy).all(axis=2) & np.any(xy != 0, axis=2)
                 & np.isfinite(scores) & (scores >= POLICY.min_pose_score))
        confidence = np.where(valid, np.clip(scores, 0, 1), 0.)
        angles = {}
        for side, triplet in (('left', (5, 7, 9)), ('right', (6, 8, 10))):
            angles[side], _ = joint_angle(xy, confidence, triplet)
        return times, rows, segments, tracks[rows], angles, smoothing, xy, confidence


def phase_durations(rep):
    """(leaving rest, turn) durations in seconds, whatever the exercise calls them.

    New reports store departure_sec / turn_sec; stored pull-up reports only have
    ascent_sec / top_interval_sec.
    """
    return (rep['departure_sec'] if 'departure_sec' in rep else rep['ascent_sec'],
            rep['turn_sec'] if 'turn_sec' in rep else rep['top_interval_sec'])


def _elbow_measurement(rep, side, geometry):
    times, rows, segments, tracks, angles = geometry[:5]
    start, end = rep['start_sec'], rep['end_sec']
    departure, turn = phase_durations(rep)
    b = np.array([start, start + departure, start + departure + turn, end])
    result = dict(status='unavailable', side=side, coverage_fraction=None,
                  p05_deg=None, p95_deg=None, span_deg=None, reason='invalid_boundaries')
    if not np.isfinite(b).all() or np.any(np.diff(b) <= 0):
        return result
    selected = np.flatnonzero((times >= start-1e-8) & (times <= end+1e-8))
    if len(selected) < POLICY.min_unique_samples:
        result['reason'] = 'insufficient_samples'
        return result
    t, values = times[selected], angles[side][selected]
    if (abs(t[0]-start) > 1e-8 or abs(t[-1]-end) > 1e-8
            or np.max(np.diff(t)) > POLICY.max_sample_gap_sec + 1e-8
            or len(np.unique(segments[selected])) != 1
            or len(np.unique(tracks[selected])) != 1
            or len(np.unique(rows[selected])) != len(selected)):
        result['reason'] = 'discontinuous_tracking'
        return result
    good = np.isfinite(values)
    # Voronoi time weights clipped to each phase: missing points are never filled.
    edges = np.r_[start, (t[:-1]+t[1:])/2, end]
    weights = np.diff(edges)
    result['coverage_fraction'] = float(weights[good].sum()/(end-start))
    for a, z in zip(b[:-1], b[1:]):
        phase_weights = np.maximum(0, np.minimum(edges[1:], z)-np.maximum(edges[:-1], a))
        if phase_weights[good].sum()/(z-a) < POLICY.min_phase_coverage - 1e-8:
            result['reason'] = 'insufficient_phase_visibility'
            return result
    if not good[0] or not good[-1] or good.sum() < POLICY.min_unique_samples:
        result['reason'] = 'missing_boundary_or_samples'
        return result
    low, high = np.percentile(values[good], [5, 95])
    result.update(status='measured', p05_deg=float(low), p95_deg=float(high),
                  span_deg=float(high-low), reason=None)
    return result


def _percentiles(values):
    low, high = np.percentile(values, [5, 95])
    return float(low), float(high)


def _movement_measurement(rep, geometry):
    """Whole-body descriptive measurements of one pull-up cycle, in torso lengths.

    The hands stand in for the bar: COCO-17 has no bar and no chin. Image y
    grows downward, so a smaller shoulder-to-hands distance is a higher pull.
    Horizontal sway is in the image plane: side-to-side from behind or in
    front, forward-back swing from the side. None of this grades the cycle.
    """
    times, rows, segments, tracks = geometry[:4]
    angles, xy, confidence = geometry[4], geometry[6], geometry[7]
    start, end = rep['start_sec'], rep['end_sec']
    empty = dict(status='unavailable', reason='insufficient_samples', visible_fraction=None,
                 shoulder_to_hands_hang=None, shoulder_to_hands_top=None, pull_height=None,
                 nose_to_hands_top=None, hip_sway=None, hip_angle_span_deg=None,
                 arms=None, top_elbow_difference_deg=None, unit='torso_lengths')
    selected = np.flatnonzero((times >= start-1e-8) & (times <= end+1e-8))
    if len(selected) < POLICY.min_unique_samples:
        return empty
    t = times[selected]
    if (np.max(np.diff(t)) > POLICY.max_sample_gap_sec + 1e-8
            or len(np.unique(segments[selected])) != 1 or len(np.unique(tracks[selected])) != 1
            or len(np.unique(rows[selected])) != len(selected)):
        return dict(empty, reason='discontinuous_tracking')
    p, seen = xy[selected], confidence[selected] > 0
    wrists = seen[:, [9, 10]]
    usable = seen[:, [5, 6, 11, 12]].all(axis=1) & wrists.any(axis=1)
    visible = float(usable.mean())
    if visible < POLICY.min_phase_coverage or usable.sum() < POLICY.min_unique_samples:
        return dict(empty, reason='insufficient_visibility', visible_fraction=visible)
    p, wrists = p[usable], wrists[usable]
    shoulders, hips = p[:, [5, 6]].mean(axis=1), p[:, [11, 12]].mean(axis=1)
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=1)))
    if not torso > 0:
        return dict(empty, reason='degenerate_torso', visible_fraction=visible)
    # Mean of the visible wrists only: an occluded wrist is never substituted.
    hands = (p[:, [9, 10]]*wrists[:, :, None]).sum(axis=1) / wrists.sum(axis=1)[:, None]
    top, hang = _percentiles((shoulders[:, 1] - hands[:, 1]) / torso)
    sway_low, sway_high = _percentiles((hips[:, 0] - hands[:, 0]) / torso)
    result = dict(empty, status='measured', reason=None, visible_fraction=visible,
                  shoulder_to_hands_hang=hang, shoulder_to_hands_top=top, pull_height=hang - top,
                  hip_sway=sway_high - sway_low)
    nose = confidence[selected][usable, 0] > 0
    if nose.mean() >= POLICY.min_phase_coverage:
        # Negative: the nose keypoint rose above the wrist line. From behind the
        # face is hidden and this keypoint is the pose model's guess.
        result['nose_to_hands_top'] = _percentiles((p[nose, 0, 1] - hands[nose, 1]) / torso)[0]
    legs = {}
    for side, triplet in (('left', (5, 11, 13)), ('right', (6, 12, 14))):
        angle, _ = joint_angle(xy[selected][usable], confidence[selected][usable], triplet)
        if np.isfinite(angle).mean() >= POLICY.min_phase_coverage:
            low, high = _percentiles(angle[np.isfinite(angle)])
            legs[side] = high - low
    if legs:
        result['hip_angle_span_deg'] = float(max(legs.values()))
    arms = {}
    for side in ('left', 'right'):
        values = angles[side][selected]
        if np.isfinite(values).mean() >= POLICY.min_phase_coverage:
            low, high = _percentiles(values[np.isfinite(values)])
            arms[side] = dict(top_deg=low, bottom_deg=high)
    result['arms'] = arms or None
    if len(arms) == 2:
        result['top_elbow_difference_deg'] = arms['left']['top_deg'] - arms['right']['top_deg']
    return result


def _pushup_movement(rep, side, geometry):
    """Body-line description of one push-up cycle on the measured side, in degrees.

    body_line = shoulder-hip-ankle angle: 180 is a straight line. It falls when
    the hips sag OR pike; the 2D angle alone does not say which, and from an
    oblique camera a straight body does not read 180. knee = hip-knee-ankle,
    reported so a knee-supported push-up can be recognised by the reader.
    """
    times, rows, segments, tracks = geometry[:4]
    xy, confidence = geometry[6], geometry[7]
    start, end = rep['start_sec'], rep['end_sec']
    empty = dict(status='unavailable', reason='insufficient_samples', kind='pushup_body_line', side=side,
                 visible_fraction=None, body_line_min_deg=None, body_line_max_deg=None,
                 body_line_span_deg=None, knee_median_deg=None, unit='degrees')
    selected = np.flatnonzero((times >= start-1e-8) & (times <= end+1e-8))
    if len(selected) < POLICY.min_unique_samples:
        return empty
    t = times[selected]
    if (np.max(np.diff(t)) > POLICY.max_sample_gap_sec + 1e-8
            or len(np.unique(segments[selected])) != 1 or len(np.unique(tracks[selected])) != 1
            or len(np.unique(rows[selected])) != len(selected)):
        return dict(empty, reason='discontinuous_tracking')
    shoulder, hip, knee, ankle = (5, 11, 13, 15) if side == 'left' else (6, 12, 14, 16)
    line, _ = joint_angle(xy[selected], confidence[selected], (shoulder, hip, ankle))
    seen = np.isfinite(line)
    visible = float(seen.mean())
    if visible < POLICY.min_phase_coverage or seen.sum() < POLICY.min_unique_samples:
        return dict(empty, reason='insufficient_visibility', visible_fraction=visible)
    low, high = _percentiles(line[seen])
    result = dict(empty, status='measured', reason=None, visible_fraction=visible,
                  body_line_min_deg=low, body_line_max_deg=high, body_line_span_deg=high - low)
    bend, _ = joint_angle(xy[selected], confidence[selected], (hip, knee, ankle))
    if np.isfinite(bend).mean() >= POLICY.min_phase_coverage:
        result['knee_median_deg'] = float(np.median(bend[np.isfinite(bend)]))
    return result


def add_repetition_assessments(report, folder):
    """Also enrich historical reports in memory; never rewrite their artifacts."""
    if report.get('measurement_version') == VERSION:
        return report
    result = dict(report)
    exercise = report.get('exercise', 'pullup')
    reps = [dict(rep) for rep in report.get('reps', [])]
    result.update(reps=reps, measurement_version=VERSION, measurement_policy=asdict(POLICY))
    try:
        geometry = _load_geometry(Path(folder)) if reps else None
    except (OSError, ValueError, KeyError, IndexError):
        geometry = None
    for set_id in {r['set_id'] for r in reps}:
        group = [r for r in reps if r['set_id'] == set_id]
        durations = np.array([r['duration_sec'] for r in group], float)
        baseline = (float(np.median(durations)) if len(group) >= POLICY.min_set_cycles
                    and np.isfinite(durations).all() and np.all(durations > 0) else None)
        side = None
        if geometry is not None:
            times, angles = geometry[0], geometry[4]
            mask = np.zeros(len(times), bool)
            for rep in group:
                mask |= (times >= rep['start_sec']-1e-8) & (times <= rep['end_sec']+1e-8)
            # One anatomical side per entire set, not whichever arm looks best per frame.
            side = max(('left', 'right'), key=lambda name: np.isfinite(angles[name][mask]).sum())
        for rep in group:
            if exercise == 'squat':
                # Arms do not define a squat; its measurements live in form_check.
                elbow = dict(status='not_applicable', side=None, coverage_fraction=None,
                             p05_deg=None, p95_deg=None, span_deg=None, reason='not_measured_for_this_exercise')
            else:
                elbow = (_elbow_measurement(rep, side, geometry) if geometry is not None else
                         dict(status='unavailable', side=None, coverage_fraction=None,
                              p05_deg=None, p95_deg=None, span_deg=None, reason='missing_or_misaligned_pose'))
            delta = (100*(rep['duration_sec']/baseline-1)) if baseline is not None else None
            tempo = dict(status='compared' if delta is not None else 'insufficient_set_cycles',
                         baseline='same_set_median_including_this_cycle', median_sec=baseline,
                         delta_percent=delta, set_cycles=len(group))
            observation = (f'Observed 2D elbow span: {elbow["span_deg"]:.0f} degrees.'
                           if elbow['status'] == 'measured' else
                           '' if elbow['status'] == 'not_applicable' else 'Elbow measurement unavailable.')
            if delta is not None and abs(delta) < .05:
                observation += ' Duration matches the set median at displayed precision.'
            elif delta is not None:
                observation += (f' Duration {abs(delta):.1f}% '
                                f'{"longer" if delta >= 0 else "shorter"} than the set median.')
            observation = observation.strip()
            if exercise == 'squat':
                movement = dict(status='not_applicable', reason='see_form_check')
            elif geometry is None:
                movement = dict(status='unavailable', reason='missing_or_misaligned_pose')
            elif exercise == 'pushup':
                movement = _pushup_movement(rep, side, geometry)
            else:
                movement = _movement_measurement(rep, geometry)
            rep['assessment'] = dict(elbow=elbow, tempo=tempo, movement=movement, observation=observation,
                                     interpretation='descriptive_not_form_grade')
    result['measurement_pose_smoothing'] = geometry[5] if geometry is not None else None
    measured = sum(r['assessment']['elbow']['status'] == 'measured' for r in reps)
    if reps:
        result['assessment_status'] = 'movement_measured' if measured else 'timing_only'
        mean = float(np.mean([r['duration_sec'] for r in reps]))
        result['summary'] = (f'{len(reps)} complete movement cycles. Average duration: {mean:.2f} s. '
                             + ('' if exercise == 'squat' else
                                f'Elbow measurements available for {measured}/{len(reps)} cycles. ')
                             + 'Form quality not graded.')
    extra = ([] if exercise == 'squat' else [
        'Elbow angles are image-plane P5-P95 measurements, affected by camera view; not anatomical range of motion.']) + [
        'Visibility gates are engineering checks, not calibrated accuracy or safety thresholds.',
        'Tempo compares cycles in the same set, including the selected cycle; not an ideal pace or fatigue diagnosis.',
        {'pushup': 'Body line is the 2D shoulder-hip-ankle angle: it cannot tell a sag from a pike and depends on the camera angle.',
         'squat': 'Squat depth, lockout and lean are 2D angles judged from a side view; knee tracking only from a front view.'}.get(
            exercise, 'Pull height and sway are measured against the wrist line, in torso lengths: the bar and chin are not detected.')]
    existing = list(report.get('warnings', []))
    result['warnings'] = existing + [w for w in extra if w not in existing]
    # Form check against correct-form norms (push-ups, side view). It is kept
    # apart from the descriptive measurements above: it is a judgement, and it
    # carries its own evidence (reference data and evaluation) in form_check.
    from offline_analysis.form_norms import assess_report
    if exercise == 'pushup':
        # Impossible arm / body jumps: the count is flagged and form is not judged.
        from offline_analysis.tracking_quality import apply_to_report
        result = apply_to_report(result, folder)
    result = assess_report(result, folder)
    if result['form_check'].get('status') == 'assessed':
        result['summary'] += ' ' + result['form_check']['message']
        result['summary'] = result['summary'].replace(' Form quality not graded.', '')
    return result
