"""Register an already coach-reviewed reference; never auto-approve labels."""
import argparse
import json

from offline_analysis.reference_library import register_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--normalized', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--context', required=True, help='A single attributed, approved ComparisonContext JSON')
    p.add_argument('--id', required=True)
    p.add_argument('--title', required=True)
    p.add_argument('--rep', default='1', help='One cycle number, or three or more separated by commas '
                   '(e.g. 2,3,4) to also measure the spread between reference cycles')
    args = p.parse_args()
    reps = [int(x) for x in args.rep.split(',')]
    result = register_reference(args.normalized, args.labels, args.context, args.id, args.title,
                                rep=reps[0] if len(reps) == 1 else reps)
    print(json.dumps(dict(id=result['id'], context=result['context']), indent=2))


if __name__ == '__main__':
    main()
