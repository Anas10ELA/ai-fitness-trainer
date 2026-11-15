"""Independent test of the side-view squat checks on Zenodo 18859797 (CC BY 4.0).

Dataset: "Dataset for: Non-standard Squat Posture Detection Method Using Human
Skeleton" (dai, zhiqiang), https://zenodo.org/records/18859797. One CSV per
squat: MediaPipe-33 landmarks, x/y normalised to image width/height, visibility.
Verified 2026-11-11: 193 standard squats (17 people), 23 shallow (4 people),
10 good-morning (1 person); the 02 archive repeats the 00/01 files (counted once).

Tests the METHOD, not cross-model transfer: norms come from this dataset's own
standard squats, leaving the tested person out, because MediaPipe and RTMPose
place hips and knees differently. Criterion fixed before running: at least 80%
of error squats flagged AND at least 75% of standard squats passed. Also reports
whether the RIGHT check fired (depth for shallow, forward_lean for good-morning).

Limits: the image size is not published, so angles use normalised coordinates
(consistent within the dataset, distorted versus true degrees). Good-morning is
one person: its result is an anecdote, not a measurement.

    python -m scripts.evaluate_zenodo_squat [--output results/form_norms/zenodo_squat_evaluation.json]
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from offline_analysis.form_norms import build_norms, check_rep
from offline_analysis.squat_form import checks_for, rep_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/external/zenodo/18859797/extracted'
# MediaPipe-33 -> COCO-17 positions used by the squat checks.
MP_TO_COCO = {0: 0, 2: 1, 5: 2, 7: 3, 8: 4, 11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
              23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16}
CLASS = {'Standard': 'good', 'Shallow': 'bad', 'GM': 'bad'}
EXPECTED = {'Shallow': 'depth', 'GM': 'forward_lean'}
CHECKS = checks_for('side')


def load(path):
    with path.open(encoding='utf-8') as f:
        rows = [list(map(float, r[1:])) for r in csv.reader(f) if r and r[0] != 'Frame']
    a = np.asarray(rows).reshape(len(rows), 33, 4)
    kp, scores = np.zeros((len(a), 17, 2)), np.zeros((len(a), 17))
    for mp, coco in MP_TO_COCO.items():
        kp[:, coco], scores[:, coco] = a[:, mp, :2], a[:, mp, 3]
    return kp, scores


def squats():
    seen = {}
    for path in sorted(DATA.rglob('*.csv')):
        seen.setdefault(path.name, path)                      # the 02 archive repeats 00/01
    out = []
    for name, path in sorted(seen.items()):
        person, kind = path.stem.split('_')[:2]
        kp, scores = load(path)
        # Near side = the leg with higher mean visibility, one choice per file.
        side = max(('left', 'right'), key=lambda s: scores[:, [11, 13, 15] if s == 'left' else [12, 14, 16]].mean())
        features = rep_features(kp, scores, np.arange(len(kp)), 'side', side)
        out.append(dict(file=name, person=person, kind=kind, label=CLASS[kind], **features))   # features carries side
    return out


def evaluate():
    reps = squats()
    results = []
    for rep in reps:
        donors = [r for r in reps if r['label'] == 'good' and r['person'] != rep['person']]
        norms = build_norms([dict(r, subject=r['person']) for r in donors], dict(clips=[], subjects=sorted({r['person'] for r in donors})),
                            view='side', checks=CHECKS, exercise='squat')
        verdict = check_rep(rep, norms, checks=CHECKS)
        results.append(dict(file=rep['file'], person=rep['person'], kind=rep['kind'], label=rep['label'],
                            status=verdict['status'], issues=verdict['issues'],
                            values={k: rep.get(k) for k in CHECKS}))
    by_kind = defaultdict(list)
    for r in results:
        by_kind[r['kind']].append(r)
    summary = {}
    for kind, items in by_kind.items():
        measured = [r for r in items if r['status'] != 'not_assessed']
        flagged = [r for r in measured if r['issues']]
        right = [r for r in flagged if EXPECTED.get(kind) in r['issues']]
        summary[kind] = dict(squats=len(items), people=len({r['person'] for r in items}), measured=len(measured),
                             flagged=len(flagged), flagged_share=len(flagged) / len(measured) if measured else None,
                             right_check_share=(len(right) / len(flagged)) if flagged and kind in EXPECTED else None,
                             issues=dict(Counter(i for r in flagged for i in r['issues'])))
    bad = [r for r in results if r['label'] == 'bad' and r['status'] != 'not_assessed']
    good = [r for r in results if r['label'] == 'good' and r['status'] != 'not_assessed']
    sens = sum(bool(r['issues']) for r in bad) / len(bad)
    spec = sum(not r['issues'] for r in good) / len(good)
    shallow_people = {}
    for r in results:
        if r['kind'] == 'Shallow' and r['status'] != 'not_assessed':
            shallow_people.setdefault(r['person'], []).append(bool(r['issues']))
    return dict(summary=dict(by_kind=summary, error_squats_flagged=sens, standard_squats_passed=spec,
                             balanced_accuracy=(sens + spec) / 2,
                             criterion=dict(error_flagged_min=.8, standard_passed_min=.75,
                                            passed=bool(sens >= .8 and spec >= .75)),
                             shallow_flagged_per_person={p: sum(v) / len(v) for p, v in shallow_people.items()},
                             caveats=['Norms from this dataset (MediaPipe), leaving the tested person out; not the app\'s RTMPose norms',
                                      'Normalised image coordinates: angles are consistent within the dataset, not true degrees',
                                      'Shallow squats come from 4 people, good-morning from 1: the latter is an anecdote']),
                results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    report = evaluate()
    print(json.dumps(report['summary'], indent=2))
    if args.output:
        if args.output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
