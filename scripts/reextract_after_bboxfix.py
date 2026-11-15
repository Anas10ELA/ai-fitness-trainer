"""Re-extract stored form-dataset poses after POSEFIX-3 (pose model now honours the person box).

For every Mendeley clip folder (mv_*) of push-ups and squats: back up pose.npz / feet.npz /
meta.json to results/pre_bboxfix/, then extract again from the SAME normalized.mp4 with the
same detector lock (then a tight per-frame box), RTS and settings. External YouTube clips are left alone.

    python -m scripts.reextract_after_bboxfix [--exercise pushup|squat|all] [--feet]
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/form_dataset'
BACKUP = ROOT/'results/pre_bboxfix/form_dataset'
# posefix3_refine: box honoured, person locked once then a tight detector box per frame, no extra padding
MARK = 'posefix3_refine'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exercise', default='all', choices=('pushup', 'squat', 'all'))
    p.add_argument('--feet', action='store_true', help='also redo feet.npz (Halpe-26) where it exists')
    args = p.parse_args()
    from offline_analysis.smoothing import add_rts_to_pose
    from scripts.audit_exercise_collection import sha256
    from scripts.extract_keypoints import KeypointExtractor
    extractor = KeypointExtractor(skip=1)
    feet_extractor = None
    if args.feet:
        from scripts.extract_feet import WEIGHTS, build_extractor
        feet_extractor = build_extractor()
    exercises = ('pushup', 'squat') if args.exercise == 'all' else (args.exercise,)
    for exercise in exercises:
        for folder in sorted((DATA/exercise).glob('mv_*')):
            meta_path = folder/'meta.json'
            if not (folder/'normalized.mp4').exists() or not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if meta.get('pose_extraction') == MARK:
                print('skip (done)', folder.name, flush=True)
                continue
            backup = BACKUP/exercise/folder.name
            backup.mkdir(parents=True, exist_ok=True)
            for name in ('pose.npz', 'feet.npz', 'meta.json'):
                if (folder/name).exists() and not (backup/name).exists():
                    shutil.copy2(folder/name, backup/name)
            started = time.perf_counter()
            pose = extractor.extract(str(folder/'normalized.mp4'), refine=True)
            if pose is None:
                print('NO POSE', folder.name, flush=True)
                continue
            pose = add_rts_to_pose(pose, cfr_fps=15)
            tmp = folder/'pose.partial.npz'
            np.savez_compressed(tmp, **pose)
            tmp.replace(folder/'pose.npz')
            if feet_extractor is not None and (backup/'feet.npz').exists():
                feet = feet_extractor.extract(str(folder/'normalized.mp4'), refine=True)
                if feet is not None and feet['keypoints'].shape[1:] == (26, 2):
                    tmp = folder/'feet.partial.npz'
                    np.savez_compressed(tmp, version='halpe26_raw_v1', keypoints=feet['keypoints'],
                                        scores=feet['scores'], frame_ids=feet['frame_ids'],
                                        weights=WEIGHTS.name, layout='halpe26')
                    tmp.replace(folder/'feet.npz')
            meta.update(pose_frames=int(len(pose['frame_ids'])), pose_sha256=sha256(folder/'pose.npz'),
                        pose_extraction=MARK)
            meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            print('done %-40s %4d frames %5.1f s' % (folder.name, len(pose['frame_ids']), time.perf_counter() - started), flush=True)


if __name__ == '__main__':
    main()
