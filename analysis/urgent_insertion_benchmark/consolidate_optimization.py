"""Keep completed paired experiments discoverable in a single comparison report."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'analysis_results/insertion_optimization'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row['seed']), int(row['new_jobs']), row['due']


def main():
    chosen = {}
    for directory in sorted(BASE.iterdir()):
        if not directory.is_dir() or not (directory / 'audit.json').exists():
            continue
        rows = read(directory / 'results.csv')
        groups = {}
        for row in rows:
            groups.setdefault(row['method'], []).append(row)
        for method, values in groups.items():
            keys = {key(r) for r in values}
            expected = {(seed, n, due) for seed in range(1, 11) for n in [1, 3, 5] for due in ['urgent', 'normal']}
            holdout = {(seed, n, due) for seed in range(11, 16) for n in [1, 3, 5] for due in ['urgent', 'normal']}
            if keys == expected or keys == holdout:
                split = 'development' if keys == expected else 'holdout'
                chosen[split, method] = [dict(r, split=split, source=directory.name) for r in values]
    rows = [r for values in chosen.values() for r in values]
    for split in ['development', 'holdout']:
        reference = {key(r): r for r in chosen.get((split, 'legacy_all'), [])}
        for method in ['fast_all', 'inc_all']:
            for row in chosen.get((split, method), []):
                for metric in ['mk', 'td', 'old_td', 'new_td']:
                    assert abs(float(row[metric]) - float(reference[key(row)][metric])) < 1e-6, (method, key(row), metric)
    with (BASE / 'comparison_all.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Insertion Optimization Experiment Report', '',
             '## Protocol', '',
             '- Initial jobs: 50; new jobs: 1 / 3 / 5; urgent k in [-1, 1], normal k in [1, 3].',
             '- Cut fraction: uniform 10%-80%. Same deterministic paired cases as the historical benchmark.',
             '- Objective unchanged: 0.5 MK + 0.5 TD. Thus a local objective improvement can trade a small TD increase for MK.',
             '- Fixed old machine assignment and relative order; started operations frozen; future old operations never advanced.',
             '- Wall times exclude case generation, file output and correctness audit. No concurrent benchmark processes launched.',
             '- Results retain only complete 60-case development or 30-case holdout sweeps per method, latest version per split.',
             '- Each completed run has source snapshots, model hash, candidate differential audit and final backbone checks.',
             '- Development seeds 1-10 were used for method design; holdout seeds 11-15 are not used for tuning.', '',
             '## Aggregate Results', '', '| Split | Method | Cases | MK | TD | Mean ms | P90 ms | Source |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for (split, method), values in sorted(chosen.items()):
        means = [statistics.mean(float(r[c]) for r in values) for c in ['mk', 'td', 'runtime_ms']]
        p90 = statistics.quantiles([float(r['runtime_ms']) for r in values], n=10)[8]
        lines.append(f'| {split} | {method} | {len(values)} | ' + ' | '.join(f'{v:.2f}' for v in means)
                     + f' | {p90:.2f} | {values[0]["source"]} |')
    lines += ['', '## Paired Differences', '',
              '| Split | Method | TD better / equal / worse | Mean TD delta | Objective worse cases |',
              '|---|---|---|---:|---:|']
    for (split, method), values in sorted(chosen.items()):
        baseline = chosen.get((split, 'legacy_all'), chosen.get((split, 'inc_all'), []))
        base = {key(r): r for r in baseline}
        if not base:
            continue
        for r in values:
            assert abs(float(r['k']) - float(base[key(r)]['k'])) < 1e-8
            assert abs(float(r['tcut_ratio']) - float(base[key(r)]['tcut_ratio'])) < 1e-8
        delta = [float(r['td']) - float(base[key(r)]['td']) for r in values]
        counts = [sum(d < -1e-7 for d in delta), sum(abs(d) <= 1e-7 for d in delta), sum(d > 1e-7 for d in delta)]
        obj_worse = sum(float(r['objective']) > float(base[key(r)]['objective']) + 1e-7 for r in values)
        lines.append(f'| {split} | {method} | {counts} | {statistics.mean(delta):.2f} | {obj_worse} |')
    lines += ['', '## Due and Insert Count', '',
              '| Split | Due | New jobs | Method | MK | TD | ms |', '|---|---|---:|---|---:|---:|---:|']
    for (split, method), values in sorted(chosen.items()):
        for due in ['urgent', 'normal']:
            for count in [1, 3, 5]:
                subset = [r for r in values if r['due'] == due and int(r['new_jobs']) == count]
                means = [statistics.mean(float(r[c]) for r in subset) for c in ['mk', 'td', 'runtime_ms']]
                lines.append(f'| {split} | {due} | {count} | {method} | ' + ' | '.join(f'{v:.2f}' for v in means) + ' |')
    lines += ['', '## Methods', '',
              '- `legacy_all`: historical full-graph Greedy, all future slots.',
              '- `fast_all`: identical decisions using a streamlined complete DAG evaluator.',
              '- `inc_all`: identical decision rule using exact downstream delay propagation.',
              '- `screen12`: proxy-ranked 12 positions plus best position on each eligible machine; not exhaustive.',
              '- `_look`: minimum remaining-work suffix estimate for partial new jobs.',
              '- `multistart`: distinct due-priority, reversed, and shuffled job orders.',
              '- `beam3`: retains three distinct full machine queues, fixing historical gap-collision deduplication.',
              '- `portfolio`: choose the best weighted objective across screened Greedy, multistart and Beam.',
              '- `_local`: up to two shuffled sweeps relocating only new operations.',
              '- `_escape`: six seeded new-job destroy/repair iterations with decaying-temperature uphill acceptance; best solution retained.',
              '- `inc_dual_local`: exhaustive incremental Greedy with and without lookahead, followed by local relocation.',
              '- `inc_multistart_local`: exhaustive incremental multi-start plus local relocation.',
              '- `frontier2`: two-state beam choosing the next operation across all incomplete new jobs, rather than a fixed whole-job order.', '',
              '## Caveats', '',
              '- Historical Beam results had an incomplete deduplication key. Corrected runs are separate, not silently substituted.',
              '- This does not yet integrate insertion into the dynamic high-level environment or change trained PPO models.',
              '- Full-rescheduling PPO results are not fixed-backbone competitors; lower TD alone is not an equal-constraint comparison.',
              '- Mean performance does not imply dominance on every case, and runtime varies with machine load.', '']
    (BASE / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Completed model/split groups: {len(chosen)}; paired result rows: {len(rows)}')
    print(BASE / 'optimization_report.md')


if __name__ == '__main__':
    main()
