"""Halpe-26 poses for the Zenodo 17558630 side-view squat images (CC BY 4.0).

Same detector and pose model as the app's foot extraction (YOLO + RTMPose-s
Halpe-26): the largest person in each image. Writes one npz, never overwriting:
results/form_dataset/zenodo_17558630/poses.npz with keypoints (N,26,2), scores,
and the split / class / file of each image.

    python -m scripts.extract_image_dataset
"""
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/external/zenodo/17558630/extracted/Dataset'
OUT = ROOT/'results/form_dataset/zenodo_17558630/poses.npz'


def main():
    from scripts.extract_feet import build_extractor
    from utils import select_largest_bbox
    if OUT.exists():
        raise SystemExit('Output exists; previous results are not overwritten')
    extractor = build_extractor()
    files = sorted(DATA.rglob('*.jpg'))
    keypoints, scores, meta, missing = [], [], [], 0
    started = time.perf_counter()
    for i, path in enumerate(files, 1):
        image = cv2.imread(str(path))
        if image is not None and max(image.shape[:2]) > 1280:          # same working size as uploads
            scale = 1280 / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = extractor.detector.detect(image) if image is not None else []
        result = extractor.pose.estimate_with_scores(image, select_largest_bbox(boxes)) if boxes else None
        if result is None or result[0].shape != (26, 2):
            missing += 1
            continue
        rel = path.relative_to(DATA).parts
        keypoints.append(result[0]); scores.append(result[1])
        meta.append((rel[0], rel[1].lower(), path.name))
        if i % 250 == 0:
            print(f'{i}/{len(files)} images, {missing} without a person, {time.perf_counter() - started:.0f} s', flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    partial = OUT.with_suffix('.partial')
    # Write to a temporary name first: a failed save must not leave an empty
    # OUT that blocks the next run (this happened on 2026-11-11).
    with partial.open('wb') as stream:
        np.savez_compressed(stream, keypoints=np.array(keypoints, np.float32), scores=np.array(scores, np.float32),
                            split=np.array([m[0] for m in meta]), label=np.array([m[1] for m in meta]),
                            files=np.array([m[2] for m in meta]), layout='halpe26',   # not 'file': savez's own argument
                            source='zenodo 17558630 (CC BY 4.0), Teng, Christopher')
    partial.rename(OUT)
    print(f'done: {len(meta)} images with a person, {missing} without, {time.perf_counter() - started:.0f} s', flush=True)


if __name__ == '__main__':
    main()
