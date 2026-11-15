"""Add Halpe-26 foot keypoints (heels, toes) to already-extracted form-dataset clips.

Runs on each clip's own normalized.mp4 (upload conditions), with the SAME
largest-person lock and YOLO detector as the COCO-17 extraction; only the pose
model changes to RTMPose-s body8-Halpe26. Writes feet.npz next to pose.npz,
never overwriting. Keypoints are raw (no Kalman, no RTS): the 26-point layout is
not supported by those filters.

Halpe-26 order (mmpose configs/_base_/datasets/halpe26.py): 0-16 = COCO-17,
17 head, 18 neck, 19 hip, 20/21 big toe L/R, 22/23 small toe L/R, 24/25 heel L/R.

    python -m scripts.extract_feet --exercise squat [--view side] [--only <clip id>]
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get('USERPROFILE', Path.home()))/'.cache/torch/hub/checkpoints' / \
    'rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth'
WEIGHTS_SHA256_PREFIX = '7f134165'
FOOT = dict(big_toe=(20, 21), small_toe=(22, 23), heel=(24, 25))


def halpe26_config():
    import mmpose
    return str(Path(mmpose.__file__).parent/'.mim/configs/body_2d_keypoint/rtmpose/body8' /
               'rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py')


def build_extractor():
    from pose import PoseEstimator
    from scripts.audit_exercise_collection import sha256
    from scripts.extract_keypoints import KeypointExtractor
    if not WEIGHTS.exists() or not sha256(WEIGHTS).startswith(WEIGHTS_SHA256_PREFIX):
        raise SystemExit(f'Missing or modified Halpe-26 weights: {WEIGHTS}')
    extractor = KeypointExtractor(skip=1, smooth=False)
    extractor.pose = PoseEstimator(config=halpe26_config(), checkpoint=str(WEIGHTS))
    return extractor


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exercise', default='squat')
    p.add_argument('--only')
    p.add_argument('--view', help='Only clips with this labelled camera view')
    args = p.parse_args()
    extractor = build_extractor()
    for meta_path in sorted((ROOT/'results/form_dataset'/args.exercise).glob('*/meta.json')):
        folder = meta_path.parent
        if args.only and folder.name != args.only:
            continue
        if args.view and json.loads(meta_path.read_text(encoding='utf-8')).get('view') != args.view:
            continue
        if (folder/'feet.npz').exists() or not (folder/'normalized.mp4').exists():
            print('skip', folder.name, flush=True)
            continue
        started = time.perf_counter()
        pose = extractor.extract(str(folder/'normalized.mp4'), refine=True)
        if pose is None or pose['keypoints'].shape[1:] != (26, 2):
            print('NO FEET', folder.name, flush=True)
            continue
        with (folder/'feet.npz').open('xb') as stream:
            np.savez_compressed(stream, version='halpe26_raw_v1', keypoints=pose['keypoints'],
                                scores=pose['scores'], frame_ids=pose['frame_ids'],
                                weights=WEIGHTS.name, layout='halpe26')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        print('done %-40s %-5s %-8s %4d frames %5.1f s' % (folder.name, meta['label'], meta['view'],
              len(pose['frame_ids']), time.perf_counter() - started), flush=True)


if __name__ == '__main__':
    main()
