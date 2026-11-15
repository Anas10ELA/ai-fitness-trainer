"""Push-up phases, cycles and sets for an uploaded clip, in the pull-up artifact layout.

Writes prediction.npz/.json and sessions.npz/.json with the same keys the
renderer, report builder and measurements already read for pull-ups, so the
rest of the review pipeline is shared. No learned model is involved: phases
come from offline_analysis.pushup_phases.
"""
import json
from pathlib import Path

import numpy as np

from offline_analysis.pushup_phases import VERSION, posture_gate, pushup_phases
from offline_analysis.segmentation import PHASE_VOCAB, segment_repetitions
from offline_analysis.smoothing import measurement_keypoints, stored_smoothing
from scripts.audit_exercise_collection import sha256
from scripts.prepare_offline_pose import load_pose_input


ROOT = Path(__file__).resolve().parents[1]
SET_REST_SEC = 5.     # a longer pause between two cycles starts a new set (engineering value)


def _sets(seconds, bounds):
    """Per-sample set id and state, plus start/end events, from cycle boundaries."""
    set_ids = np.ones(len(seconds), dtype=np.int64)
    states = np.full(len(seconds), 'ready', dtype='<U8')
    events, groups = [], []
    for start, _, _, end in bounds:
        if groups and seconds[start] - seconds[groups[-1][-1][1]] <= SET_REST_SEC:
            groups[-1].append((start, end))
        else:
            groups.append([(start, end)])
    for number, group in enumerate(groups, 1):
        first, last = group[0][0], group[-1][1]
        set_ids[first:] = number
        states[first:last+1] = 'active'
        events.append(dict(kind='set_started', set_id=number, seconds=float(seconds[first])))
        events.append(dict(kind='set_ended', set_id=number, seconds=float(seconds[last])))
    return set_ids, states, events


LIMITATIONS = {
    'pushup': ['Phases follow one elbow angle in the image plane; body line and depth are not judged',
               'Thresholds are fractions of each cycle amplitude: engineering values, not form standards',
               'A cycle cut by the start or end of the clip is not counted',
               'A cycle is dropped when knee angle or body line differ between its two ends; with hidden legs this is not checked',
               'Standard and knee-supported push-ups are not told apart'],
    'squat': ['Phases follow hip height above the ankles (torso lengths); form is judged separately',
              'Thresholds are fractions of each cycle amplitude: engineering values, not form standards',
              'A cycle cut by the start or end of the clip is not counted',
              'A cycle is dropped when knee angle or body line differ between its two ends'],
}


def analyse(pose_path, prediction_path, sessions_path, *, cfr_fps, side=None, exercise='pushup'):
    """Rule-based phases for a push-up or squat upload (no learned model)."""
    if exercise not in LIMITATIONS:
        raise ValueError('Unsupported exercise')
    pose_path, prediction_path, sessions_path = map(Path, (pose_path, prediction_path, sessions_path))
    for path in (prediction_path, sessions_path):
        if path.suffix != '.npz' or path.exists() or path.with_suffix('.json').exists():
            raise ValueError('Choose new .npz outputs; existing files are never overwritten')
    _, scores, seconds, segments, ids, clock = load_pose_input(pose_path, cfr_fps=cfr_fps)
    with np.load(pose_path, allow_pickle=False) as saved:
        # Offline and model-free, so the two-pass smoothed keypoints are used
        # directly when stored (there is no classifier input contract to keep).
        keypoints = measurement_keypoints(saved)
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)]) - 1
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    if exercise == 'squat':
        from offline_analysis.form_norms import near_side
        from offline_analysis.squat_form import squat_phases
        result = squat_phases(keypoints, scores, seconds, segments)
        result.update(side=side or near_side(scores), signal_name='hip_height', signal=result['hip_height'],
                      policy=dict(signal='hip height above ankles, x100 torso lengths'))
    else:
        result = pushup_phases(keypoints, scores, seconds, segments, side=side)
        result.update(signal_name='elbow_deg', signal=result['elbow_deg'])
    states = result['states'].copy()
    reps, rejected = segment_repetitions(seconds, states, segments)
    # Elbow cycles made while changing posture (dropping to the knees, getting
    # up) are not push-ups: remove them and show their samples as unknown.
    reps, not_pushups, posture = posture_gate(keypoints, scores, reps, result['side'])
    if exercise == 'pushup':
        from offline_analysis.pushup_phases import hands_planted_gate
        reps, not_planted = hands_planted_gate(keypoints, scores, reps, result['side'])
        not_pushups = not_pushups + not_planted
    for item in not_pushups:
        states[item['start_row']:item['end_row']] = -1
    rejected = rejected + not_pushups
    bounds = np.asarray([r.boundaries() for r in reps], dtype=int).reshape(-1, 4)
    names = list(PHASE_VOCAB[exercise])
    implementation = sha256(ROOT/('offline_analysis/squat_form.py' if exercise == 'squat'
                                  else 'offline_analysis/pushup_phases.py'))
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, version=f'{exercise}_phases_v1', automatic_phase_prediction=True,
        reference_approved=False, state_names=names, grid_seconds=seconds, grid_segments=segments,
        source_rows=np.arange(len(seconds)), source_frame_ids=ids, valid_pose=states >= 0,
        raw_states=result['states'], smoothed_states=states, bridged=result['bridged'],
        **{result['signal_name']: result['signal']}, side=result['side'],
        predicted_rep_rows=bounds, predicted_rep_seconds=seconds[bounds])
    prediction = dict(status='rule_based_phases_not_reviewed_labels', automatic_phase_prediction=True,
        segmenter=result.get('version', VERSION), exercise=exercise, input=str(pose_path.resolve()), input_sha256=sha256(pose_path),
        # Same key as the pull-up report; here it fingerprints the segmenter source.
        model_sha256=implementation, clock=clock, state_names=names, arm=result['side'],
        pose_smoothing=stored_smoothing(pose_path), policy=result['policy'],
        grid_samples=len(seconds), pose_coverage=float((states >= 0).mean()),
        bridged_samples=int(result['bridged'].sum()),
        posture_checks=posture, posture_unverified_cycles=sum(p['status'] == 'unverified' for p in posture),
        predicted_complete_cycles=len(reps), rejected_cycles=rejected,
        limitations=LIMITATIONS[exercise])
    prediction_path.with_suffix('.json').write_text(json.dumps(prediction, indent=2, allow_nan=False), encoding='utf-8')
    set_ids, session_states, events = _sets(seconds, bounds)
    np.savez_compressed(sessions_path, version=f'{exercise}_sets_v1', grid_seconds=seconds,
        session_states=session_states, set_ids=set_ids, gated_states=states,
        predicted_rep_rows=bounds, predicted_rep_seconds=seconds[bounds])
    sessions = dict(status='rest_gap_rule_not_a_trained_session_model', set_rest_sec=SET_REST_SEC,
        pose_sha256=sha256(pose_path), prediction_sha256=sha256(prediction_path),
        phase_model_sha256=implementation, events=events, complete_cycles=len(reps),
        completion_seconds=seconds[bounds[:, -1]].tolist(), rejected_cycles=rejected,
        limitations=['Sets are split only by a pause longer than set_rest_sec between counted cycles'])
    sessions_path.with_suffix('.json').write_text(json.dumps(sessions, indent=2, allow_nan=False), encoding='utf-8')
    return prediction, sessions
