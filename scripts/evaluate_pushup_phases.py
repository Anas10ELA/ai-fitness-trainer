"""Evaluate the model-free push-up segmenter on the reviewed label clips.

Nothing here was fitted to these clips' labels beyond choosing the documented
policy defaults, but the defaults WERE chosen while looking at this set, so the
numbers are a development check, not a held-out accuracy. The labels are
assistant visual reviews, not coach-approved.

    python -m scripts.evaluate_pushup_phases --output results/pushup_phases_v1/evaluation.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from offline_analysis.pushup_phases import VERSION, hands_planted_gate, posture_gate, pushup_phases
from offline_analysis.segmentation import canonical_phases, segment_repetitions
from scripts.audit_exercise_collection import sha256


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT/'results/upper_body_review'
ASSUMED_FPS = 15.     # legacy clips carry no frame rate; only the external clip states 15


def match(predicted, reference, tolerance):
    """Greedy one-to-one matching of (start, end) row pairs by midpoint."""
    used, pairs = set(), []
    for i, (a, b) in enumerate(predicted):
        best = None
        for j, (c, d) in enumerate(reference):
            if j in used:
                continue
            gap = abs((a+b)/2 - (c+d)/2)
            if gap <= tolerance and (best is None or gap < best[0]):
                best = (gap, j)
        if best:
            used.add(best[1]); pairs.append((i, best[1]))
    return pairs


def evaluate_file(path):
    with np.load(path, allow_pickle=False) as z:
        kp, scores, ids = z['keypoints'], z['scores'], z['frame_ids']
        truth = canonical_phases(z['frame_states'], z['state_names'], 'pushup')
        fps = float(z['nominal_fps']) if 'nominal_fps' in z.files else ASSUMED_FPS
        reference = list(zip(z['rep_starts'].tolist(), z['rep_ends'].tolist()))
        variant, origin = str(z['exercise_variant']), str(z['label_origin'])
    seconds = (ids - ids[0]) / fps
    segments = np.zeros(len(ids), dtype=np.int64)
    result = pushup_phases(kp, np.clip(scores, 0, 1), seconds, segments)
    reps, rejected = segment_repetitions(seconds, result['states'], segments)
    reps, not_pushups, posture = posture_gate(kp, np.clip(scores, 0, 1), reps, result['side'])
    reps, not_planted = hands_planted_gate(kp, np.clip(scores, 0, 1), reps, result['side'])
    not_pushups = not_pushups + not_planted
    rejected = rejected + not_pushups
    predicted = [(r.start, r.end) for r in reps]
    pairs = match(predicted, reference, tolerance=.5*fps)
    start_error = [abs(predicted[i][0] - reference[j][0]) / fps for i, j in pairs]
    end_error = [abs(predicted[i][1] - reference[j][1]) / fps for i, j in pairs]
    known = result['states'] >= 0
    return dict(file=path.name, variant=variant, label_origin=origin, frames=len(ids),
                fps=fps, fps_assumed='nominal_fps' not in np.load(path).files, arm=result['side'],
                reference_cycles=len(reference), predicted_cycles=len(predicted), matched=len(pairs),
                rejected=[r['reason'] for r in rejected],
                posture_unverified=sum(p['status'] == 'unverified' for p in posture),
                frame_agreement=float((result['states'][known] == truth[known]).mean()) if known.any() else None,
                unknown_fraction=float(1 - known.mean()),
                start_error_sec=start_error, end_error_sec=end_error)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    files = sorted((LABELS/'development_labels/pushup').glob('*.npz')) + \
        sorted((LABELS/'evaluation_labels/pushup').glob('*.npz'))
    rows = [evaluate_file(path) for path in files]
    reference = sum(r['reference_cycles'] for r in rows)
    predicted = sum(r['predicted_cycles'] for r in rows)
    matched = sum(r['matched'] for r in rows)
    starts = [e for r in rows for e in r['start_error_sec']]
    ends = [e for r in rows for e in r['end_error_sec']]
    frames = sum(r['frames'] for r in rows)
    summary = dict(
        version=VERSION, status='development_check_not_held_out_accuracy', files=len(rows), frames=frames,
        reference_cycles=reference, predicted_cycles=predicted, matched_cycles=matched,
        recall=matched/reference if reference else None, precision=matched/predicted if predicted else None,
        files_with_exact_count=sum(r['reference_cycles'] == r['predicted_cycles'] for r in rows),
        median_start_error_sec=float(np.median(starts)) if starts else None,
        median_end_error_sec=float(np.median(ends)) if ends else None,
        max_boundary_error_sec=float(max(starts + ends)) if starts else None,
        frame_agreement=float(np.average([r['frame_agreement'] for r in rows], weights=[r['frames'] for r in rows])),
        caveats=['Labels are assistant visual reviews, not coach-approved',
                 'Legacy clips have no stored frame rate; 15 fps is assumed, so their errors in seconds scale with that assumption',
                 'Policy defaults were chosen while looking at this set',
                 'Frame agreement compares phase conventions that differ at boundaries by design'],
        implementation_sha256=sha256(ROOT/'offline_analysis/pushup_phases.py'))
    report = dict(summary=summary, files=rows)
    for r in rows:
        print('%-46s %-24s ref %d pred %d matched %d  agree %.2f  %s' % (
            r['file'][:46], r['variant'], r['reference_cycles'], r['predicted_cycles'], r['matched'],
            r['frame_agreement'], ','.join(r['rejected'])))
    print(json.dumps(summary, indent=2))
    if args.output:
        if args.output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
