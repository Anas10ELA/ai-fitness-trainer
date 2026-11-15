"""Register one cycle of a finished upload review as an UNREVIEWED diagnostic reference.

Local operator tool. It grants no approval: comparisons against the bundle are
labelled diagnostic and never produce a form score.

    python -m scripts.register_diagnostic_reference --review <32-hex id> --rep 2 \
        --id my_side_left --title "My clean set" --variant strict_overhand \
        --view side --side left --facing right

Filmed from behind: --view back --side left --facing away
"""
import argparse
import json

from offline_analysis.upload_reference import register_diagnostic_from_review
from server.review_store import REVIEWS, job_path, read_status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--review', required=True, help='Completed review id (the ?review= value in the page URL)')
    p.add_argument('--rep', required=True, help='Cycle number as shown in the review table, or three or more '
                   'separated by commas (e.g. 2,3,4) to also measure the spread between reference cycles')
    p.add_argument('--id', required=True, help='New bundle id: lowercase letters, digits, _ or -')
    p.add_argument('--title', required=True)
    p.add_argument('--variant', required=True, help='Your own label for the variant, e.g. strict_overhand')
    p.add_argument('--view', required=True, choices=('side', 'side_oblique', 'back', 'front'),
                   help='Camera position relative to the athlete')
    p.add_argument('--side', required=True, choices=('left', 'right'),
                   help="The athlete's own arm to measure (side views: the one nearest the camera)")
    p.add_argument('--facing', required=True, choices=('left', 'right', 'away', 'camera'),
                   help='Side views: direction faced in the image. Use "away" with --view back, "camera" with --view front')
    args = p.parse_args()
    folder = job_path(REVIEWS, args.review)
    if read_status(folder).get('status') != 'completed':
        raise SystemExit('That review is not completed.')
    # The exercise is whatever the review analysed; it is not re-declared here.
    exercise = json.loads((folder/'report.json').read_text(encoding='utf-8')).get('exercise', 'pullup')
    declared = dict(exercise=exercise, variant=args.variant, view=args.view, side=args.side, facing=args.facing)
    try:
        reps = [int(x) for x in args.rep.split(',')]
        data = register_diagnostic_from_review(folder, reps[0] if len(reps) == 1 else reps,
                                               declared, args.id, args.title)
    except FileExistsError:
        raise SystemExit('A reference with that id already exists; choose a new id.')
    except ValueError as exc:
        raise SystemExit(f'Not registered: {exc}')
    print(json.dumps(dict(id=data['id'], mode='diagnostic_unrated', template_cycle=data['reference_rep'],
                          cycles=data['reference_reps'], context=data['context'],
                          spread='measured on load when 3 or more cycles are comparable'), indent=2))


if __name__ == '__main__':
    main()
