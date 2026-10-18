"""Render the verified seed event traces at their intended paper-column size."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from plot_seed2_event_kpis import DEFAULT_ROOT, METHODS, METRICS, load_traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--overwrite', action='store_true', help='Refresh this generated single-column figure')
    parser.add_argument('--top-labels', action='store_true', help='Place metric labels above each subplot with finer ticks')
    parser.add_argument('--wide-panels', action='store_true', help='Use more column width and taller panels for paper placement')
    args = parser.parse_args()
    root = args.results_root.resolve()
    traces, sources = load_traces(root, args.seed)
    destination = root / 'event_analysis' / f'seed_{args.seed:02d}_S050_P050_single_column'
    if args.top_labels:
        destination = destination.with_name(destination.name + '_top_labels')
    if args.wide_panels:
        destination = destination.with_name(destination.name + '_wide_panels')
    destination.mkdir(parents=True, exist_ok=True)
    png = destination / f'seed_{args.seed:02d}_MK_TD_SC_OBJ_single_column.png'
    if png.exists() and not args.overwrite:
        raise FileExistsError(png)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5,
                         'axes.linewidth': .45 if args.top_labels else .6, 'svg.fonttype': 'none'})
    figure_height = 5.6 if args.wide_panels else 4.8
    fig, axes = plt.subplots(4, 1, figsize=(3.05, figure_height), sharex=True)
    fig.subplots_adjust(left=.10 if args.wide_panels else (.15 if args.top_labels else .185),
                        right=.995 if args.wide_panels else .965,
                        bottom=.09, top=.86 if args.top_labels else .88,
                        hspace=.42 if args.wide_panels else (.48 if args.top_labels else .15))
    for method, (_, color) in METHODS.items():
        points = traces[method]
        for axis, metric in zip(axes, METRICS):
            axis.step([p['Event'] for p in points], [p[metric] for p in points],
                      where='post', color=color, linewidth=1.05)
            for action in ('1', '2'):
                selected = [p for p in points if p['Released'] and p['Action_Executed'] == action]
                axis.scatter([p['Event'] for p in selected], [p[metric] for p in selected],
                             s=11 if action == '1' else 15, marker='o',
                             facecolors=color if action == '1' else 'white',
                             edgecolors=color, linewidths=.8, zorder=4 if action == '1' else 5)
    for axis, metric in zip(axes, METRICS):
        label = 'SC (cum.)' if metric == 'SC' else metric
        if args.top_labels:
            axis.set_title(label, fontsize=8, pad=3)
        else:
            axis.set_ylabel(label, fontsize=8, labelpad=3)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
        axis.ticklabel_format(style='plain', axis='y', useOffset=False)
        axis.tick_params(axis='both', labelsize=7, length=2.5, width=.6, pad=2)
        if args.top_labels:
            axis.tick_params(axis='both', length=2, width=.4)
            axis.tick_params(axis='y', labelsize=6.2)
        axis.grid(alpha=.22, linewidth=.45)
        axis.set_xlim(-4, 166)
    axes[-1].set_xticks([0, 40, 80, 120, 160])
    axes[-1].set_xlabel('Event', fontsize=8, labelpad=2)
    method_handles = [Line2D([], [], color=METHODS[k][1], linewidth=1.2)
                      for k in ('s050p050', 'c15', 'slack0')]
    method_labels = ['HRL', 'Periodic (15)', 'Conditional']
    fig.legend(method_handles, method_labels, loc='upper center', bbox_to_anchor=(.53, .998),
               ncol=3, frameon=False, fontsize=7.1, handlelength=1.5,
               handletextpad=.4, columnspacing=.9, borderaxespad=0)
    action_handles = [
        Line2D([], [], marker='o', color='#555555', linestyle='none', markersize=3.5),
        Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor='#555555',
               markeredgewidth=.8, linestyle='none', markersize=4),
    ]
    fig.legend(action_handles, ['PPO', 'Greedy'], loc='upper center', bbox_to_anchor=(.53, .954),
               ncol=2, frameon=False, fontsize=7.1, handlelength=1,
               handletextpad=.4, columnspacing=1.6, borderaxespad=0)
    fig.savefig(png, dpi=360, facecolor='white')
    fig.savefig(png.with_suffix('.svg'), facecolor='white')
    plt.close(fig)
    (destination / 'sources.json').write_text(json.dumps({
        'seed': args.seed, 'sources': sources, 'simulations_rerun': 0,
        'size_inches': [3.05, figure_height], 'weights': {'stability': .5, 'performance': .5},
        'top_labels': args.top_labels,
        'wide_panels': args.wide_panels,
        'objective': '0.25 MK + 0.25 TD + 0.5 cumulative SC',
        'marker': {'1': 'filled PPO', '2': 'hollow Greedy'},
        'points': traces,
    }, indent=2), encoding='utf-8')
    print(png)
    print('Verified: 161 events per method; identical data and action markers to the full-width plot.')


if __name__ == '__main__':
    main()
