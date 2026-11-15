"""Do the form checks separate the dataset's good and bad clips?

Protocol, fixed before the bad clips were measured:
  * norms come only from GOOD clips of the same camera view;
  * leave-one-subject-out: a good clip is checked against norms built WITHOUT its
    subject (subjects 005 and 006 are the same person and are one group); bad
    clips are checked against norms from all good clips of that view;
  * a rep "fails" when any check is outside the correct range (z > 2);
  * a clip is "flagged" when at least half of its measured reps fail.

The dataset labels a whole CLIP good or bad, not each rep, and does not say
which error a bad clip contains, so rep-level accuracy cannot be measured here.
Checks use the LABELLED view here; the app's own view classifier is evaluated
separately (view_check in the output).

    python -m scripts.evaluate_form_norms --exercise pushup --view side
    python -m scripts.evaluate_form_norms --exercise squat --view front
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from offline_analysis.external_clips import usable
from offline_analysis.form_norms import CHECKS, POLICY, build_norms, check_rep

ROOT = Path(__file__).resolve().parents[1]
SAME_PERSON = {'mv:006': 'mv:005'}          # identical files in another exercise; see data collection notes
# Byte-identical to mv_subject_005_squat_good_side: counting it would put one
# person's one clip twice into the squat norms and the evaluation.
DUPLICATES = {'mv_subject_006_squat_good_side'}


def spec(exercise, view, names=None):
    """(analyse(pose_path) -> dict, checks) for an exercise and labelled view."""
    if exercise == 'pushup':
        from offline_analysis.form_norms import analyse_pose_file
        return analyse_pose_file, CHECKS
    if exercise == 'squat':
        from offline_analysis.squat_form import analyse_pose_file, checks_for
        # Diagonal has no squat checks of its own: it is tested with the side ones.
        used = view if view in ('side', 'front') else 'side'
        return (lambda path: analyse_pose_file(path, view=used)), checks_for(used, names)
    raise ValueError('Unsupported exercise')


def load_clips(view, exercise='pushup'):
    analyse, _ = spec(exercise, view)   # measures every check; the evaluated subset is chosen in evaluate()
    clips = []
    for meta_path in sorted((ROOT/'results/form_dataset'/exercise).glob('*/meta.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        # Only reviewed good/bad clips count: dataset labels for Mendeley, a named
        # human review for external clips (see offline_analysis/external_clips.py).
        if meta.get('view') != view or not usable(meta) or meta['id'] in DUPLICATES:
            continue
        analysis = analyse(meta_path.parent/'pose.npz')
        excluded = set((meta.get('review') or {}).get('excluded_reps', []))
        analysis['reps'] = [r for n, r in enumerate(analysis['reps'], 1) if n not in excluded]
        group = SAME_PERSON.get(meta['subject'], meta['subject'])
        for rep in analysis['reps']:
            rep['subject'] = group
        clips.append(dict(id=meta['id'], label=meta['label'], subject=group, **analysis))
    return clips


def provenance(clips):
    return dict(dataset='Mendeley Data kgbb3yn47p v3 (CC BY 4.0)', landing='https://doi.org/10.17632/kgbb3yn47p.3',
                clips=[c['id'] for c in clips], subjects=sorted({c['subject'] for c in clips}),
                pose_conditions='upload pipeline: ffmpeg 15 fps, 960 px, YOLO + RTMPose, RTS')


def evaluate(view, exercise='pushup', names=None):
    _, checks = spec(exercise, view, names)
    clips = load_clips(view, exercise)
    # As in the app: a clip with unreliable tracking is refused (undecided), never a donor.
    good = [c for c in clips if c['label'] == 'good' and c.get('tracking') != 'unreliable']
    rows = []
    for clip in clips:
        donors = [c for c in good if c['subject'] != clip['subject']]
        norms = build_norms([r for c in donors for r in c['reps']], provenance(donors), view=view,
                            checks=checks, exercise=exercise)
        results = [check_rep(r, norms, checks=checks) for r in clip['reps']]
        measured = [r for r in results if r['status'] != 'not_assessed']
        failed = [r for r in measured if r['issues']]
        share = len(failed) / len(measured) if measured and clip.get('tracking') != 'unreliable' else None
        rows.append(dict(id=clip['id'], label=clip['label'], subject=clip['subject'], side=clip['side'],
                         shoulder_ratio=clip['shoulder_ratio'], tracking=clip.get('tracking'), reps=len(clip['reps']), measured_reps=len(measured),
                         failed_reps=len(failed), fail_share=share,
                         flagged=None if share is None else share >= POLICY.clip_flag_share,
                         issues=dict(Counter(i for r in failed for i in r['issues'])),
                         norm_donor_subjects=sorted({c['subject'] for c in donors}),
                         rep_values=[{k: r.get(k) for k in checks} for r in clip['reps']]))
    decided = [r for r in rows if r['flagged'] is not None]
    tp = sum(r['flagged'] and r['label'] == 'bad' for r in decided)
    fn = sum(not r['flagged'] and r['label'] == 'bad' for r in decided)
    tn = sum(not r['flagged'] and r['label'] == 'good' for r in decided)
    fp = sum(r['flagged'] and r['label'] == 'good' for r in decided)
    bad_n, good_n = tp + fn, tn + fp
    # Rank measure free of the 0.5 cut: probability a bad clip has a higher fail share than a good one.
    pairs = [(b['fail_share'], g['fail_share']) for b in decided if b['label'] == 'bad'
             for g in decided if g['label'] == 'good']
    auc = (sum(1. if b > g else .5 if b == g else 0. for b, g in pairs) / len(pairs)) if pairs else None
    all_good_norms = build_norms([r for c in good for r in c['reps']], provenance(good), view=view,
                                 checks=checks, exercise=exercise)
    summary = dict(exercise=exercise, view=view, checks=list(checks), clips=len(rows), undecided=len(rows) - len(decided),
                   confusion=dict(bad_flagged=tp, bad_passed=fn, good_passed=tn, good_flagged=fp),
                   sensitivity=tp / bad_n if bad_n else None, specificity=tn / good_n if good_n else None,
                   balanced_accuracy=(tp / bad_n + tn / good_n) / 2 if bad_n and good_n else None,
                   auc_fail_share=auc, rule=dict(threshold=POLICY.threshold, clip_flag_share=POLICY.clip_flag_share),
                   caveats=['Clip-level labels from the dataset; which error a bad clip has is not labelled',
                            f'{len(rows)} clips from about {len({r["subject"] for r in rows})} people: an interval on these numbers is wide',
                            'Single dataset, single recording setup; not validated on other cameras or people'])
    return dict(summary=summary, clips=rows, norms_all_good=all_good_norms)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exercise', default='pushup', choices=('pushup', 'squat'))
    p.add_argument('--view', default='side')
    p.add_argument('--checks', help='Comma-separated subset of checks to evaluate (squat only)')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    report = evaluate(args.view, args.exercise, args.checks.split(',') if args.checks else None)
    for r in report['clips']:
        print('%-40s %-4s %-7s side=%-5s ratio=%s reps %2d measured %2d failed %2d %s' % (
            r['id'], r['label'], r['subject'], r['side'],
            '%.2f' % r['shoulder_ratio'] if r['shoulder_ratio'] is not None else '-',
            r['reps'], r['measured_reps'], r['failed_reps'], r['issues']))
    print(json.dumps(report['summary'], indent=2))
    for name, norm in report['norms_all_good']['checks'].items():
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in norm.items()})
    if args.output:
        if args.output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
