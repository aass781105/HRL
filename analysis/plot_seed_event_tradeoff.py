"""Plot saved release-event production/stability outcomes, without rerunning simulation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / 'analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015'
METHODS = ('s100p000', 's070p030', 's050p050', 's030p070', 'slack0', 'c01', 'c05', 'c10', 'c15', 'c20')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    if not math.isclose(float(a), float(b), abs_tol=2e-5, rel_tol=1e-8):
        raise ValueError(f'Inconsistent source value: {a} != {b}')


def load(root, seed):
    finals = [row for row in read_csv(root / 'all_seed_results.csv')
              if int(row['Seed']) == seed and row['Method_Key'] in METHODS]
    if Counter(row['Method_Key'] for row in finals) != Counter(METHODS):
        raise ValueError('Expected one saved result per requested method')
    if len({row['Environment_SHA256'] for row in finals}) != 1:
        raise ValueError('Methods used different environments')
    sources, groups = {}, {}
    for final in finals:
        key = final['Method_Key']
        logs = list(Path(final['Output_Dir']).glob('*_ppo_release_log.csv'))
        if len(logs) != 1:
            raise ValueError(f'Expected one release log for {key}')
        records = read_csv(logs[0])
        steps = [r for r in records if r['Record_Type'] == 'STEP']
        if [int(r['Event_ID']) for r in steps] != list(range(1, int(final['Action_Total']) + 1)):
            raise ValueError(f'Missing or duplicate events for {key}')
        ends = [r for r in records if r['Record_Type'] == 'END']
        if len(ends) != 1:
            raise ValueError('Missing final summary')
        for log_field, final_field in [('Makespan', 'Makespan'), ('Total_Tardiness', 'Tardiness'),
                                       ('Stability_Cost_Total', 'Stability_Cost')]:
            close(ends[0][log_field], final[final_field])
        points = []
        for row in records:
            if row['Record_Type'] not in ('STEP', 'FLUSH'):
                continue
            close(row['Stability_Cost_Total'], .001 * float(row['ASD_Total'])
                  + .1 * float(row['Flip_Total']) + 2 * float(row['Machine_Change_Total']))
            if not int(row['Released'] or 0):
                continue
            action = int(row['Action_Executed'])
            if action not in (1, 2):
                raise ValueError(f'Released event has unexpected action: {row}')
            if key not in METHODS[:4] and action != 1:
                raise ValueError('PPO-only comparison unexpectedly used Greedy')
            mk, td = float(row['Makespan']), float(row['Total_Tardiness'])
            points.append({'event': int(row['Event_ID']), 'record_type': row['Record_Type'],
                           'action': action, 'p': .5 * (mk + td),
                           's': float(row['Stability_Cost_Total']),
                           'forced_last': bool(int(row['Forced_Last_Release'] or 0))})
        step_counts = Counter(int(r['Action_Executed']) for r in steps)
        for action, field in [(1, 'Executed_PPO_Count'), (2, 'Executed_Greedy_Count')]:
            if step_counts[action] != int(final[field]):
                raise ValueError('Executed action counts differ from source summary')
        if not points:
            raise ValueError(f'No release events for {key}')
        close(points[-1]['p'], final['Performance_Cost'])
        close(points[-1]['s'], final['Stability_Cost'])
        groups[key] = {'label': final['Method'], 'points': points}
        sources[key] = {'path': str(logs[0]), 'sha256': hashlib.sha256(logs[0].read_bytes()).hexdigest()}
    return groups, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    groups, sources = load(args.results_root.resolve(), args.seed)
    for key in METHODS:
        points = groups[key]['points']
        print(json.dumps({'method': key, 'events': len(points),
                          'ppo': sum(p['action'] == 1 for p in points),
                          'greedy': sum(p['action'] == 2 for p in points),
                          'flush': sum(p['record_type'] == 'FLUSH' for p in points),
                          'p_range': [min(p['p'] for p in points), max(p['p'] for p in points)],
                          's_range': [min(p['s'] for p in points), max(p['s'] for p in points)]}))
    if args.inspect:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    output = args.results_root.resolve() / 'event_analysis' / f'baseline_seed_{args.seed:02d}_tradeoff'
    output.mkdir(parents=True, exist_ok=True)
    stem = f'performance_stability_tradeoff_seed{args.seed}_events'
    if any((output / f'{stem}.{extension}').exists() for extension in ('png', 'svg')):
        raise FileExistsError(f'Preserve existing output: {output / stem}')
    colors = dict(zip(METHODS, plt.get_cmap('tab10').colors))
    labels = {
        's100p000': 'HRL S100/P0', 's070p030': 'HRL S70/P30',
        's050p050': 'HRL S50/P50', 's030p070': 'HRL S30/P70',
        'slack0': 'Conditional PPO',
        **{f'c{n:02d}': f'Periodic PPO ({n})' for n in (1, 5, 10, 15, 20)},
    }
    plt.rcParams.update({'font.size': 11, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(13.6, 7.6))
    fig.subplots_adjust(left=.085, right=.745, bottom=.16, top=.9)
    zoom = ax.inset_axes([.51, .43, .455, .5])

    def draw(axis, detail=False):
        for key in (*METHODS[4:], *METHODS[:4]):
            points = groups[key]['points']
            if detail:
                points = [p for p in points if 650 <= p['p'] <= 4250 and 0 <= p['s'] <= 550]
            if key in METHODS[:4]:
                for action in (1, 2):
                    selected = [p for p in points if p['action'] == action]
                    if not selected:
                        continue
                    axis.scatter([p['p'] for p in selected], [p['s'] for p in selected],
                                 marker='o', s=(40 if detail else 64),
                                 facecolors='none' if action == 2 else [colors[key]],
                                 edgecolors=[colors[key]], linewidths=1.5,
                                 alpha=.95, zorder=4 if action == 2 else 3)
            elif points:
                axis.scatter([p['p'] for p in points], [p['s'] for p in points],
                             color=colors[key], marker='x', s=18 if detail else 26,
                             linewidths=1.1, alpha=.58, zorder=2)
        axis.grid(alpha=.18)
        axis.ticklabel_format(style='plain', axis='both', useOffset=False)

    draw(ax)
    draw(zoom, detail=True)
    all_points = [p for g in groups.values() for p in g['points']]
    ax.set_xlim(500, max(p['p'] for p in all_points) * 1.045)
    ax.set_ylim(-250, max(p['s'] for p in all_points) * 1.07)
    ax.set_xlabel(r'Production cost $P = 0.5\,MK + 0.5\,TD$', labelpad=9)
    ax.set_ylabel(r'Cumulative stability cost $S$')
    ax.set_title(f'Baseline seed {args.seed}: event-level production and stability trade-off', pad=14, fontsize=15)
    zoom.set_xlim(650, 4250)
    zoom.set_ylim(-15, 550)
    zoom.set_title('Low-stability-cost detail', fontsize=10, pad=6)
    zoom.tick_params(labelsize=9)
    zoom.xaxis.set_major_locator(MaxNLocator(4))
    zoom.yaxis.set_major_locator(MaxNLocator(4))
    for spine in zoom.spines.values():
        spine.set_color('#777777')
    handles = [Line2D([], [], marker='o' if key in METHODS[:4] else 'x',
                      color=colors[key], linestyle='none', markersize=7,
                      label=labels[key]) for key in METHODS]
    legend = ax.legend(handles=handles, title='Methods', loc='upper left',
                       bbox_to_anchor=(1.02, 1), fontsize=10, title_fontsize=11,
                       framealpha=1, borderaxespad=0)
    ax.add_artist(legend)
    styles = [
        Line2D([], [], marker='o', markerfacecolor='none', markeredgecolor='#333333',
               linestyle='none', markersize=8, markeredgewidth=1.5, label='HRL: executed Greedy'),
        Line2D([], [], marker='o', color='#333333', linestyle='none', markersize=7,
               label='HRL: executed PPO'),
        Line2D([], [], marker='x', color='#333333', linestyle='none', markersize=7,
               label='Comparisons: executed PPO'),
    ]
    ax.legend(handles=styles, title='Event markers', loc='upper left',
              bbox_to_anchor=(1.02, .39), fontsize=10, title_fontsize=11,
              framealpha=1, borderaxespad=0)
    fig.text(.085, .065,
             'Each point is a post-release event, not a final-method mean. HOLD events are omitted.\n'
             'S is cumulative through the event. P describes scheduled jobs; buffer jobs enter on release.\n'
             'Markers follow the executed action, including forced final PPO releases.',
             fontsize=9, color='#444444', va='center')
    fig.savefig(output / f'{stem}.png', dpi=180, facecolor='white')
    fig.savefig(output / f'{stem}.svg', facecolor='white')
    plt.close(fig)
    provenance = {
        'seed': args.seed, 'sources': sources, 'simulations_rerun': 0,
        'point_granularity': 'post-release STEP events (and FLUSH if present)',
        'x': '0.5 * Makespan + 0.5 * Total_Tardiness',
        'y': 'Stability_Cost_Total = cumulative 0.001 ASD + 0.1 Flip + 2 Machine_Change',
        'marker_source': 'Action_Executed, not Action_Requested',
        'excluded_records': ['INIT', 'HOLD', 'END'],
        'points': groups,
    }
    (output / 'sources_and_points.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(f'[PLOT] {output / (stem + ".png")}')
    print(f'[CHECK] {len(all_points)} release points; '
          f'{sum(p["action"] == 2 for key in METHODS[:4] for p in groups[key]["points"])} hollow Greedy markers')


if __name__ == '__main__':
    main()
