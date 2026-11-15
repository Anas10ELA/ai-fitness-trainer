"""Frame-level test of the heel-lift and forward-lean checks on Zenodo 17558630.

Images: side-view squat frames labelled Good / Bad back / Bad heel (CC BY 4.0,
Teng, Christopher). Poses: the app's own RTMPose-s Halpe-26 (extract_image_dataset).
The published train/test split appears to separate people (about 5 in train,
2 in test, checked by eye on 2026-11-11); person ids are not published, so the
given split is used as is and no leave-one-person-out is possible.

Fixed before running:
  * norms (robust median, MAD sigma, same floors as form_norms) from TRAIN Good frames;
  * mapping: Bad heel -> heel_lift (heel above toe line), Bad back -> forward_lean;
  * a frame fails when a check is past z > 2; criterion on TEST frames: >= 80% of
    bad frames flagged AND >= 75% of good frames passed, plus the right-check share.
Frames are video frames: many are near duplicates, so counts overstate independence.

    python -m scripts.evaluate_image_squat [--output results/form_norms/zenodo_17558630_image_evaluation.json]
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from offline_analysis.form_norms import POLICY
from offline_analysis.squat_form import FOOT

ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT/'results/form_dataset/zenodo_17558630/poses.npz'
NEAR = {'left': (5, 11, 13, 15), 'right': (6, 12, 14, 16)}
EXPECTED = {'bad heel': 'heel_lift', 'bad back': 'forward_lean'}
FLOORS = {'heel_lift': POLICY.floor_degrees, 'forward_lean': POLICY.floor_degrees}


def features(kp, sc):
    """Per image: near side, heel pitch (deg, + = heel up), torso lean from vertical (deg)."""
    out = []
    for p, c in zip(kp, sc):
        side = max(NEAR, key=lambda s: c[list(NEAR[s])].mean() + c[[FOOT[s]['heel'], FOOT[s]['toe']]].mean())
        shoulder, hip = NEAR[side][:2]
        heel, toe = FOOT[side]['heel'], FOOT[side]['toe']
        ok = lambda *j: all(c[i] >= POLICY.min_pose_score for i in j)
        d = p[toe] - p[heel]
        pitch = float(np.degrees(np.arctan2(d[1], abs(d[0])))) if ok(heel, toe) and abs(d[0]) > 1e-6 else None
        t = p[shoulder] - p[hip]
        lean = float(np.degrees(np.arctan2(abs(t[0]), -t[1]))) if ok(shoulder, hip) else None
        out.append(dict(side=side, heel_lift=pitch, forward_lean=lean))
    return out


def norms(rows):
    result = {}
    for name in ('heel_lift', 'forward_lean'):
        v = np.array([r[name] for r in rows if r[name] is not None])
        median = float(np.median(v))
        sigma = max(float(1.4826 * np.median(np.abs(v - median))), FLOORS[name])
        result[name] = dict(median=median, sigma=sigma, limit=median + POLICY.threshold * sigma, frames=int(len(v)))
    return result


def evaluate():
    with np.load(POSES, allow_pickle=False) as z:
        kp, sc, split, label = z['keypoints'], z['scores'], z['split'], z['label']
    rows = [dict(f, split=s, label=l) for f, s, l in zip(features(kp, sc), split, label)]
    ref = norms([r for r in rows if r['split'] == 'train' and r['label'] == 'good'])
    test = [r for r in rows if r['split'] == 'test']
    for r in test:
        r['issues'] = [n for n in ref if r[n] is not None and r[n] > ref[n]['limit']]
        r['measured'] = any(r[n] is not None for n in ref)
    by_label = {}
    for name in sorted({r['label'] for r in test}):
        items = [r for r in test if r['label'] == name and r['measured']]
        flagged = [r for r in items if r['issues']]
        by_label[name] = dict(frames=len(items), flagged=len(flagged), flagged_share=len(flagged) / len(items),
                              issues=dict(Counter(i for r in flagged for i in r['issues'])),
                              right_check_share=(sum(EXPECTED[name] in r['issues'] for r in flagged) / len(flagged))
                              if flagged and name in EXPECTED else None,
                              median=dict(heel_lift=float(np.median([r['heel_lift'] for r in items if r['heel_lift'] is not None])),
                                          forward_lean=float(np.median([r['forward_lean'] for r in items if r['forward_lean'] is not None]))))
    bad = [r for r in test if r['label'] != 'good' and r['measured']]
    good = [r for r in test if r['label'] == 'good' and r['measured']]
    sens = sum(bool(r['issues']) for r in bad) / len(bad)
    spec = sum(not r['issues'] for r in good) / len(good)
    return dict(norms_from_train_good=ref, test_by_label=by_label, bad_frames_flagged=sens, good_frames_passed=spec,
                balanced_accuracy=(sens + spec) / 2,
                criterion=dict(bad_flagged_min=.8, good_passed_min=.75, passed=bool(sens >= .8 and spec >= .75)),
                caveats=['About 7 people in total; test = 2 people', 'Frames from videos: near duplicates inflate counts',
                         'Bad back may be spinal rounding, which COCO/Halpe keypoints cannot measure directly'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    report = evaluate()
    print(json.dumps(report, indent=2))
    if args.output:
        if args.output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
