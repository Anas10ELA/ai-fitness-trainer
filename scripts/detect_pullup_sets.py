"""Replay the causal set detector on existing pose and frozen phase predictions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from offline_analysis.pullup_session import PullupSessionDetector, SessionConfig, arm_posture
from offline_analysis.segmentation import segment_repetitions
from scripts.audit_exercise_collection import sha256


def detect(pose_path, prediction_path, output_path):
    pose_path, prediction_path, output_path = map(Path, (pose_path, prediction_path, output_path))
    if output_path.suffix != '.npz' or output_path.exists() or output_path.with_suffix('.json').exists():
        raise ValueError('Choose a new .npz and .json output')
    provenance = json.loads(prediction_path.with_suffix('.json').read_text())
    if provenance['input_sha256'] != sha256(pose_path):
        raise ValueError('Prediction/pose provenance mismatch')
    with np.load(pose_path, allow_pickle=False) as p:
        kp, scores, ids = p['keypoints'], p['scores'], p['frame_ids']
        tracks = p.get('track_ids', np.zeros(len(ids), int))
    with np.load(prediction_path, allow_pickle=False) as p:
        times, rows, phases = p['grid_seconds'], p['source_rows'], p['smoothed_states']
        source_segments = p['grid_segments']
        if (times.ndim != 1 or not len(times) or rows.shape != times.shape
                or phases.shape != times.shape or source_segments.shape != times.shape
                or rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= len(ids))
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError('Invalid or misaligned phase prediction arrays')
        if not np.array_equal(ids[rows], p['source_frame_ids']):
            raise ValueError('Source frame alignment mismatch')
    config = SessionConfig()
    detector = PullupSessionDetector(config)
    states, epochs, allowed, set_ids, evidence, reasons, events = [], [], [], [], [], [], []
    for i, (now, row, phase) in enumerate(zip(times, rows, phases)):
        posture = arm_posture(kp[row], scores[row], config)
        continuous = i == 0 or source_segments[i] == source_segments[i-1]
        result = detector.update(float(now), int(phase), posture, track_id=int(tracks[row]), tracking=continuous)
        states.append(result.state); epochs.append(result.epoch); allowed.append(result.allow_counting)
        set_ids.append(result.set_id); evidence.append(posture); reasons.append(result.reason)
        events.extend(result.events)
    gated = np.where(allowed, phases, -1)
    reps, rejected = segment_repetitions(times, gated, np.asarray(epochs))
    bounds = np.asarray([r.boundaries() for r in reps], int).reshape(-1, 4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, version='experimental_pullup_sets_v1', grid_seconds=times,
        session_states=states, context_epochs=epochs, set_ids=set_ids, allow_counting=allowed,
        arm_posture=evidence, reasons=reasons, gated_states=gated,
        predicted_rep_rows=bounds, predicted_rep_seconds=times[bounds])
    report = dict(status='experimental_rules_over_learned_poses_and_phases_not_trained_session_model',
        parameters=asdict(config), pose_sha256=sha256(pose_path), prediction_sha256=sha256(prediction_path),
        phase_model_sha256=provenance['model_sha256'],
        implementation_sha256=sha256(Path(__file__).resolve().parents[1]/'offline_analysis/pullup_session.py'),
        events=events, complete_cycles=len(reps), completion_seconds=times[bounds[:, -1]].tolist(),
        blocked_samples=int(np.sum(~np.asarray(allowed))), samples=len(times),
        rejected_cycles=rejected, production_enabled=False,
        limitations=['Upright COCO17 only; raised/lowered arms do not prove bar contact',
                     'Engineering dwell times are not validated biomechanical thresholds',
                     'No new learned session checkpoint or per-rep quality score',
                     'Missing evidence pauses rather than inferring the set ended',
                     'Replay on a diagnosed clip is a regression check, not an independent benchmark'])
    output_path.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pose')
    parser.add_argument('predictions')
    parser.add_argument('output')
    args = parser.parse_args()
    print(json.dumps(detect(args.pose, args.predictions, args.output), indent=2))
