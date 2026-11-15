"""Validate a review-only annotation recipe against its inspected frame evidence."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def validate(recipe, *, root=ROOT, verify_source=False):
    data = json.loads(Path(recipe).read_text(encoding='utf-8'))
    if (data['version'] != 'reference_visual_screening_v1'
            or data['frame_convention'] != 'zero_based_half_open'
            or data['coach_approved'] is not False or data['training_eligible'] is not False):
        raise ValueError('This validator only accepts unapproved, review-only proposals')
    fps, frame_count = data['nominal_fps'], data['frame_count']
    if (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0
            or type(frame_count) is not int or frame_count <= 0):
        raise ValueError('Invalid source frame count or FPS')
    evidence = (Path(root)/data['evidence_root']).resolve()
    if not evidence.is_relative_to(Path(root).resolve()):
        raise ValueError('Evidence path escaped the workspace')
    observed = {}
    count = 0
    for name in data['evidence_manifests']:
        path = (evidence/name).resolve()
        if not path.is_relative_to(evidence):
            raise ValueError('Manifest escaped evidence root')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if (manifest['source_sha256'] != data['source_sha256']
                or manifest['frame_count'] != frame_count
                or not math.isclose(manifest['nominal_fps'], fps, rel_tol=1e-6)):
            raise ValueError('Evidence belongs to another video')
        for sample in manifest['samples']:
            frame_id, seconds = sample['frame_id'], sample['decoder_seconds']
            if (type(frame_id) is not int or not 0 <= frame_id < frame_count
                    or type(seconds) not in (int, float) or not math.isfinite(seconds)
                    or seconds < 0):
                raise ValueError('Invalid evidence frame or timestamp')
            if frame_id in observed and not math.isclose(observed[frame_id], seconds, abs_tol=1e-6):
                raise ValueError('Conflicting timestamps for the same source frame')
            observed[frame_id] = seconds
            count += 1
    ordered_times = [observed[key] for key in sorted(observed)]
    if any(b <= a for a, b in zip(ordered_times, ordered_times[1:])):
        raise ValueError('Evidence timestamps must increase with source frames')
    previous_end, identifiers = 0, set()
    windows = []
    for segment in data['segments']:
        a, b = segment['frames']
        if (any(type(x) is not int for x in (a, b)) or not previous_end <= a < b <= data['frame_count']
                or segment['id'] in identifiers or a not in observed or b-1 not in observed):
            raise ValueError('Invalid, overlapping, duplicate or unsupported window')
        if segment['proposed_form_label'] not in ('correct', 'incorrect', 'uncertain', 'excluded'):
            raise ValueError('Invalid proposal label')
        if segment['error_types_confirmed']:
            raise ValueError('Screening proposals must not claim confirmed error labels')
        identifiers.add(segment['id'])
        previous_end = b
        windows.append(dict(id=segment['id'], start_sec=observed[a],
                            end_sec_exclusive=observed[b-1]+1/data['nominal_fps'],
                            label=segment['proposed_form_label']))
    if verify_source:
        h = hashlib.sha256()
        with Path(data['source_path']).open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                h.update(block)
        if h.hexdigest() != data['source_sha256']:
            raise ValueError('Source video changed')
    return dict(windows=windows, label_counts=dict(Counter(w['label'] for w in windows)),
                inspected_samples=count, distinct_sampled_frames=len(observed),
                training_eligible=False, coach_approved=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('--verify-source', action='store_true')
    args = parser.parse_args()
    print(json.dumps(validate(args.recipe, verify_source=args.verify_source), indent=2))
