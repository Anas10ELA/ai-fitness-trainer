"""Predict four pull-up phases from pose data without reading human phase labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from offline_analysis.phase_model import PullupPhaseClassifier
from offline_analysis.segmentation import PHASE_VOCAB
from scripts.audit_exercise_collection import sha256
from scripts.prepare_offline_pose import load_pose_input


def predict_file(pose_path, checkpoint_path, output_path, *, cfr_fps=None, cut_rows=()):
    output_path = Path(output_path)
    report_path = output_path.with_suffix('.json')
    if output_path.suffix.lower() != '.npz' or output_path.exists() or report_path.exists():
        raise ValueError('Choose a new .npz output; existing files are never overwritten')
    kp, scores, seconds, segments, ids, clock = load_pose_input(pose_path, cfr_fps=cfr_fps, cut_rows=cut_rows)
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)]) - 1
    torch.set_num_threads(1)
    model = PullupPhaseClassifier(checkpoint_path)
    batch, probabilities, decoded = model.predict(kp, scores, seconds, segments)
    reps = decoded['complete_reps']
    bounds = np.asarray([r.boundaries() for r in reps], dtype=int).reshape(-1,4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, version='predicted_pullup_phases_v1', automatic_phase_prediction=True,
        reference_approved=False, state_names=PHASE_VOCAB['pullup'], grid_seconds=batch.seconds,
        grid_segments=batch.segments, source_rows=batch.source_rows, source_frame_ids=ids[batch.source_rows],
        valid_pose=batch.valid_pose, probabilities=probabilities, raw_states=decoded['raw_states'],
        smoothed_states=decoded['smoothed_states'], confidence=decoded['confidence'],
        predicted_rep_rows=bounds, predicted_rep_seconds=batch.seconds[bounds])
    report = dict(status='experimental_model_predictions_not_reviewed_labels', automatic_phase_prediction=True,
        input=str(Path(pose_path).resolve()), input_sha256=sha256(Path(pose_path)),
        model_sha256=sha256(Path(checkpoint_path)), clock=clock,
        state_names=list(PHASE_VOCAB['pullup']), grid_samples=len(batch.seconds),
        pose_coverage=float(batch.valid_pose.mean()), predicted_complete_cycles=len(reps),
        rejected_cycles=decoded['rejected_cycles'],
        limitations=['Uncalibrated phase confidence, not form quality or injury risk',
                     'Four-phase transition counting is conservative and may miss phases/reps',
                     'Experimental checkpoint has not replaced the live application',
                     'Scene cuts and identity errors still require caller-supplied segment boundaries'])
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pose',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--checkpoint',type=Path,default=Path('results/pullup_phase_v1/model.pt'))
    p.add_argument('--assume-cfr-fps',type=float)
    p.add_argument('--cut-row',type=int,action='append',default=[])
    args=p.parse_args()
    print(json.dumps(predict_file(args.pose,args.checkpoint,args.output,cfr_fps=args.assume_cfr_fps,
                                  cut_rows=args.cut_row),indent=2))


if __name__=='__main__':
    main()
