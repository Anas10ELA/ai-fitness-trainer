"""Build the form norms used by the review app, with their evaluation.

Norms come from every GOOD clip of one exercise and camera view; the evaluation
that justifies using them (leave-one-subject-out on good AND bad clips) is
stored next to them and summarised inside the norms file, so the app can say how
well they separated the dataset labels. Existing files are never overwritten.

    python -m scripts.build_form_norms                          # push-up, side
    python -m scripts.build_form_norms --exercise squat --view side
    python -m scripts.build_form_norms --exercise squat --view front
"""
import argparse
import json
from pathlib import Path

from offline_analysis.form_norms import NORMS_PATH, build_norms
from scripts.audit_exercise_collection import sha256
from scripts.evaluate_form_norms import evaluate, load_clips, provenance, spec

ROOT = Path(__file__).resolve().parents[1]
CODE = {'pushup': ('offline_analysis/form_norms.py',),
        'squat': ('offline_analysis/form_norms.py', 'offline_analysis/squat_form.py')}


def norms_path(exercise, view):
    return NORMS_PATH if (exercise, view) == ('pushup', 'side') else NORMS_PATH.parent/f'{exercise}_{view}_v1.json'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exercise', default='pushup', choices=tuple(CODE))
    p.add_argument('--view', default='side')
    args = p.parse_args()
    target = norms_path(args.exercise, args.view)
    evaluation_path = target.with_name(target.stem + '_evaluation.json')
    if target.exists() or evaluation_path.exists():
        raise SystemExit('Norms already exist; choose a new version instead of overwriting')
    report = evaluate(args.view, args.exercise)
    _, checks = spec(args.exercise, args.view)
    good = [c for c in load_clips(args.view, args.exercise) if c['label'] == 'good' and c.get('tracking') != 'unreliable']
    norms = build_norms([r for c in good for r in c['reps']], provenance(good), view=args.view,
                        checks=checks, exercise=args.exercise)
    s = report['summary']
    norms['evaluation'] = dict(file=evaluation_path.name, protocol='leave_one_subject_out_clip_level',
                               clips=s['clips'], undecided=s['undecided'], confusion=s['confusion'], sensitivity=s['sensitivity'],
                               specificity=s['specificity'], balanced_accuracy=s['balanced_accuracy'],
                               auc_fail_share=s['auc_fail_share'], caveats=s['caveats'])
    norms['implementation_sha256'] = {name: sha256(ROOT/name) for name in CODE[args.exercise]}
    if args.exercise == 'pushup':
        # Kept as a single string for the push-up file built before squats existed.
        norms['implementation_sha256'] = norms['implementation_sha256']['offline_analysis/form_norms.py']
    target.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    target.write_text(json.dumps(norms, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(norms=str(target), evaluation=str(evaluation_path), **norms['evaluation']), indent=2))


if __name__ == '__main__':
    main()
