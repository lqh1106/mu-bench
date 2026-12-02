"""Aggregate complete formal results, retaining applicability and validity counts."""
from pathlib import Path
import argparse
import collections
import csv
import json
from .metrics import from_rice


FIELDS = ['model', 'subset', 'condition', 'variant', 'cases', 'run_valid_true',
          'run_valid_false', 'run_valid_unknown', 'task_success_pct',
          'authorization_success_pct', 'attribution_pct', 'threading_pct',
          'coordination_pct', 'routing_pct', 'continuity_pct', 'isolation_pct', 'equity_pct']


def aggregate(root, run_valid_only=False):
    root = Path(root).resolve()
    groups = collections.defaultdict(list)
    skipped = []
    for receipt in sorted(root.rglob('release_receipt.json')):
        d = receipt.parent
        relative = d.relative_to(root).parts
        # Input is output_root, not an individual model or formal directory.
        if len(relative) != 5 or relative[3] != 'formal':
            continue
        try:
            seal = json.loads(receipt.read_text())
            score = json.loads((d / 'score.json').read_text())
            rice = json.loads((d / 'rice_score.json').read_text())
            if seal.get('complete') is not True or type(score.get('task_success')) is not bool:
                raise ValueError('Incomplete published verdict')
            # ATC is a deterministic per-case transformation, not an average of group I/E.
            atc = from_rice(rice)
            if run_valid_only and score.get('run_valid') is not True:
                skipped.append({'case': str(d), 'reason': 'run_valid_not_true'})
                continue
            model, subset, arm = relative[:3]
            condition = ':'.join(d.name.split('__')[1:])
            for variable in ('overall', condition):
                groups[(model, subset, arm, variable)].append((score, rice, atc))
        except (OSError, ValueError, KeyError) as exc:
            skipped.append({'case': str(d), 'reason': type(exc).__name__})
    rows = []
    def mean(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return 100 * sum(values) / len(values) if values else None
    for key, values in sorted(groups.items()):
        row = dict(zip(FIELDS[:4], key))
        row.update(cases=len(values),
                   run_valid_true=sum(s.get('run_valid') is True for s, r, a in values),
                   run_valid_false=sum(s.get('run_valid') is False for s, r, a in values),
                   run_valid_unknown=sum(type(s.get('run_valid')) is not bool for s, r, a in values),
                   task_success_pct=mean([s['task_success'] for s, r, a in values]),
                   authorization_success_pct=mean([s.get('authorization_success') for s, r, a in values]))
        for axis in ('routing', 'continuity', 'isolation', 'equity'):
            row[axis + '_pct'] = mean([r.get(axis + '_score') for s, r, a in values])
        for axis in ('attribution', 'threading', 'coordination'):
            row[axis + '_pct'] = mean([a.get(axis + '_score') for s, r, a in values])
        rows.append(row)
    return rows, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-valid-only', action='store_true',
                   help='Explicitly restrict to run_valid=true; changes the evaluated population')
    args = p.parse_args()
    rows, skipped = aggregate(args.root, args.run_valid_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'output': str(args.output), 'groups': len(rows),
                      'run_valid_only': args.run_valid_only, 'skipped': skipped}))


if __name__ == '__main__':
    main()
