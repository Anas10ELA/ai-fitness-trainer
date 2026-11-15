"""Stage-2 CLI: reviewed phase boundaries + normalized poses -> diagnostic DTW."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from offline_analysis.features import upper_body_features
from offline_analysis.matching import ComparisonContext, compare_repetition, validate_context
from offline_analysis.segmentation import canonical_phases, segment_repetitions
from scripts.audit_exercise_collection import sha256


def load_reviewed(normalized_path, labels_path, context):
    normalized_path, labels_path = Path(normalized_path), Path(labels_path)
    manifest = json.loads(normalized_path.with_suffix('.json').read_text(encoding='utf-8'))
    source_path = Path(manifest['input'])
    if sha256(source_path) != manifest['input_sha256']:
        raise ValueError('Stage-1 source changed since normalization')
    with np.load(normalized_path, allow_pickle=False) as normalized, np.load(labels_path, allow_pickle=False) as labels:
        if str(normalized['version']) != 'offline_normalization_v1':
            raise ValueError('Unsupported normalization version')
        if str(labels['exercise']) != context.exercise or str(labels['source_video']) != context.source_id:
            raise ValueError('Context does not identify the reviewed label source')
        if 'exercise_variant' not in labels or str(labels['exercise_variant']) != context.variant:
            raise ValueError('Declared variant disagrees with reviewed labels')
        if context.source_id != source_path.stem:
            raise ValueError('Context does not identify the normalized pose source')
        if not np.array_equal(labels['frame_ids'], normalized['source_frame_ids']):
            raise ValueError('Reviewed labels must cover exactly the normalized source rows')
        with np.load(source_path, allow_pickle=False) as source:
            if (not np.array_equal(labels['keypoints'], source['keypoints'], equal_nan=True)
                    or not np.array_equal(labels['scores'], source['scores'], equal_nan=True)):
                raise ValueError('Labels and normalized input refer to different pose data')
        states = canonical_phases(labels['frame_states'], labels['state_names'], context.exercise)
        times = normalized['source_seconds']
        reps, rejected = segment_repetitions(times, states, normalized['source_segments'])
        if ([r.start for r in reps] != labels['rep_starts'].tolist()
                or [r.end for r in reps] != labels['rep_ends'].tolist()):
            raise ValueError('Phase-derived boundaries disagree with the reviewed repetition list')
        features = upper_body_features(normalized['grid_seconds'], normalized['grid_segments'],
            normalized['grid_body_xy'], normalized['grid_trajectory_xy'], normalized['grid_confidence'],
            side=context.side, filter_edge=normalized['filter_edge'])
        info = dict(timing_status=str(normalized['timing_status']),
                    label_origin=str(labels['label_origin']), coach_approved=bool(labels['coach_approved']),
                    complete_reps=len(reps), rejected_cycles=rejected,
                    reps=[dict(source_rows=asdict(r), boundaries_seconds=times[list(r.boundaries())].tolist(),
                               durations=r.durations(times, context.exercise)) for r in reps])
    return features, info


def compare_files(user_path, reference_path, user_labels, reference_labels, context_path, output_path,
                  *, reference_rep=1, diagnostic=False):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError('Choose a new report path; previous results are not overwritten')
    contexts = json.loads(Path(context_path).read_text(encoding='utf-8'))
    user_context, reference_context = [ComparisonContext(**contexts[k]) for k in ('user', 'reference')]
    validate_context(user_context, reference_context, diagnostic)
    user, ui = load_reviewed(user_path, user_labels, user_context)
    reference, ri = load_reviewed(reference_path, reference_labels, reference_context)
    if not diagnostic and not ri['coach_approved']:
        raise ValueError('The reference labels have not been coach approved')
    if not 1 <= reference_rep <= ri['complete_reps']:
        raise ValueError('Reference repetition number is out of range')
    ref_bounds = ri['reps'][reference_rep - 1]['boundaries_seconds']
    comparisons = [compare_repetition(user, reference, r['boundaries_seconds'], ref_bounds,
                                     user_context, reference_context, diagnostic=diagnostic) for r in ui['reps']]
    inputs = dict(user_normalized=user_path, reference_normalized=reference_path,
                  user_labels=user_labels, reference_labels=reference_labels, context=context_path)
    root = Path(__file__).resolve().parents[1]
    report = dict(stage='reviewed_phase_reference_comparison', automatic_rep_detection=False,
        independent_evaluation=False, reference_rep=reference_rep,
        library_versions={name:version(name) for name in ('numpy', 'scipy', 'tslearn', 'numba')},
        inputs={key:dict(path=str(Path(path).resolve()), sha256=sha256(Path(path))) for key, path in inputs.items()},
        code_sha256={name:sha256(root / name) for name in ('offline_analysis/features.py',
            'offline_analysis/segmentation.py', 'offline_analysis/matching.py', 'scripts/compare_offline_reps.py')},
        user_boundaries=ui, reference_boundaries=ri, repetitions=comparisons,
        limitations=['Reviewed phase labels, not automatic segmentation from uploaded RGB',
                     'One fixed reference repetition; no selection of the closest reference per user rep',
                     'Declared view/side/facing, not automatic camera calibration or viewpoint validation',
                     'No calibrated similarity percentage, valid-form count, fatigue or injury assessment',
                     'Pelvis displacement is relative to each rep start, not bar path or center of mass',
                     'Development diagnostics are not independent held-out accuracy'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('user', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('--user-labels', required=True, type=Path)
    p.add_argument('--reference-labels', required=True, type=Path)
    p.add_argument('--context', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--reference-rep', type=int, default=1)
    p.add_argument('--diagnostic', action='store_true')
    args = p.parse_args()
    report = compare_files(args.user, args.reference, args.user_labels, args.reference_labels,
                           args.context, args.output, reference_rep=args.reference_rep, diagnostic=args.diagnostic)
    print(json.dumps(dict(output=str(args.output), complete_reps=report['user_boundaries']['complete_reps'],
                          comparison_status=[r['status'] for r in report['repetitions']]), indent=2))


if __name__ == '__main__':
    main()
