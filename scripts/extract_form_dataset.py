"""Extract poses for the labelled good/bad form clips under UPLOAD conditions.

Each clip goes through the same steps as an uploaded review (FFmpeg 15 fps,
960 px, YOLO + RTMPose, two-pass RTS), so norms built from these poses describe
what the review pipeline will actually see. Outputs, never overwritten:

    results/form_dataset/<exercise>/<clip id>/pose.npz
    results/form_dataset/<exercise>/<clip id>/meta.json   (label, view, subject, licence, hashes)

    python -m scripts.extract_form_dataset --exercise pushup
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT/'data/external/fitness_batch'
OUT = ROOT/'results/form_dataset'
VIEW_ORDER = {'side': 0, 'diagonal': 1, 'front': 2}


def clips(exercise):
    items = []
    for path in sorted((BATCH/'metadata').glob('mv_subject_*.json')):
        meta = json.loads(path.read_text(encoding='utf-8'))
        if meta.get('exercise') == exercise and meta.get('clip_form') in ('good', 'bad'):
            items.append(meta)
    return sorted(items, key=lambda m: (VIEW_ORDER.get(m['view'], 9), m['id']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exercise', default='pushup')
    p.add_argument('--views', default='side,diagonal,front')
    args = p.parse_args()
    from offline_analysis.smoothing import add_rts_to_pose
    from scripts.audit_exercise_collection import sha256
    from scripts.extract_keypoints import KeypointExtractor
    from scripts.review_uploaded_video import normalize
    extractor = KeypointExtractor(skip=1)
    wanted = args.views.split(',')
    for meta in clips(args.exercise):
        if meta['view'] not in wanted:
            continue
        folder = OUT/args.exercise/meta['id']
        if (folder/'meta.json').exists():
            print('skip (done)', meta['id'], flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        source = ROOT/meta['local_path']
        started = time.perf_counter()
        normalized = folder/'normalized.mp4'
        if normalized.exists():
            normalized.unlink()               # a half-written file from an interrupted run
        frames = normalize(source, normalized, 'auto')
        pose = extractor.extract(str(normalized), refine=True)
        if pose is None:
            print('NO POSE', meta['id'], flush=True)
            (folder/'meta.json').write_text(json.dumps(dict(meta, pose='unavailable')), encoding='utf-8')
            continue
        pose = add_rts_to_pose(pose, cfr_fps=15)
        np.savez_compressed(folder/'pose.npz', **pose)
        record = dict(id=meta['id'], exercise=meta['exercise'], label=meta['clip_form'], view=meta['view'],
                      subject=meta['subject_group'], source=meta['source'], landing=meta['landing'],
                      license=meta['license'], author=meta['author'], source_sha256=meta['sha256'],
                      pose='available', normalized_frames=frames, pose_frames=int(len(pose['frame_ids'])),
                      rts='rts_keypoints' in pose, pose_sha256=sha256(folder/'pose.npz'),
                      conditions='upload pipeline: ffmpeg 15 fps, 960 px, YOLO + RTMPose, RTS')
        (folder/'meta.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        print('done %-40s %-5s %-8s %4d frames %5.1f s' % (meta['id'], meta['clip_form'], meta['view'],
              record['pose_frames'], time.perf_counter() - started), flush=True)


if __name__ == '__main__':
    main()
