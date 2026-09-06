"""Summarize paired optimization experiment outputs without rerunning schedules."""
import argparse
import csv
import statistics as s
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    with (args.run / 'results.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    methods = sorted({r['method'] for r in rows})
    lines = ['# Insertion Optimization Results', '',
             'Runtime is solver-only wall time in milliseconds; audit and PPO initial scheduling are excluded.',
             'All methods optimize 0.5 MK + 0.5 TD. Old assignments/order stay fixed.', '',
             '| Group | Method | N | MK | TD | Time ms |',
             '|---|---|---:|---:|---:|---:|']
    means = {}
    for group in ['all', 'urgent', 'normal', 'new1', 'new3', 'new5']:
        for method in methods:
            subset = [r for r in rows if r['method'] == method and
                      (group == 'all' or r['due'] == group or 'new' + r['new_jobs'] == group)]
            if not subset:
                continue
            values = [s.mean(float(r[c]) for r in subset) for c in ['mk', 'td', 'runtime_ms']]
            lines.append(f'| {group} | {method} | {len(subset)} | ' + ' | '.join(f'{v:.2f}' for v in values) + ' |')
            if group == 'all':
                means[method] = values
    frontier = [m for m, v in means.items() if not any(
        o != m and w[1] <= v[1] and w[2] <= v[2] and (w[1] < v[1] or w[2] < v[2])
        for o, w in means.items())]
    lines += ['', '## TD / Runtime Pareto Frontier', '', ', '.join(frontier), '',
              'These are aggregate tradeoffs, not proof of superiority on every case.']
    baseline = {(r['seed'], r['new_jobs'], r['due']): r for r in rows if r['method'] == 'legacy_all'}
    if baseline:
        lines += ['', '## Paired TD Differences vs Legacy All Slots', '',
                  '| Method | Pairs | Better / Equal / Worse | Mean TD delta |',
                  '|---|---:|---|---:|']
        for method in methods:
            pairs = [(r, baseline[(r['seed'], r['new_jobs'], r['due'])]) for r in rows
                     if r['method'] == method and (r['seed'], r['new_jobs'], r['due']) in baseline]
            differences = [float(a['td']) - float(b['td']) for a, b in pairs]
            counts = [sum(d < -1e-7 for d in differences), sum(abs(d) <= 1e-7 for d in differences),
                      sum(d > 1e-7 for d in differences)]
            lines.append(f'| {method} | {len(pairs)} | {counts} | {s.mean(differences):.2f} |')
    text = '\n'.join(lines) + '\n'
    (args.run / 'report.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
