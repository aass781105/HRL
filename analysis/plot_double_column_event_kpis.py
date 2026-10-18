"""Compact full-width 2x2 Figure 5 from the verified saved event traces."""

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
    parser.add_argument('--stacked', action='store_true')
    parser.add_argument('--height', type=float, default=None)
    args = parser.parse_args()
    traces, sources = load_traces(DEFAULT_ROOT, 1)
    out = DEFAULT_ROOT / 'event_analysis' / ('seed_01_S050_P050_double_column_stacked' if args.stacked
                                             else 'seed_01_S050_P050_double_column_2x2')
    if args.height is not None:
        if args.height < 3 or args.height > 6:
            raise ValueError('Height must be between 3 and 6 inches')
        out = out.with_name(out.name + '_h' + f'{args.height:g}'.replace('.', 'p'))
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.linewidth': .5, 'svg.fonttype': 'none'})
    height = args.height if args.height is not None else (3.8 if args.stacked else 3.2)
    fig, grid = plt.subplots(4 if args.stacked else 2, 1 if args.stacked else 2,
                             figsize=(6.3, height), sharex=True, squeeze=False)
    axes = list(grid.flat)
    fig.subplots_adjust(left=.087, right=.993, bottom=.1 if args.stacked else .125,
                        top=.985 if args.stacked else .98,
                        wspace=.25, hspace=.17 if args.stacked else .22)
    for method, (_, color) in METHODS.items():
        points = traces[method]
        for ax, metric in zip(axes, METRICS):
            ax.step([p['Event'] for p in points], [p[metric] for p in points],
                    where='post', color=color, linewidth=1.05)
            for action in ('1', '2'):
                release = [p for p in points if p['Released'] and p['Action_Executed'] == action]
                ax.scatter([p['Event'] for p in release], [p[metric] for p in release],
                           s=12 if action == '1' else 17,
                           facecolors=color if action == '1' else 'white',
                           edgecolors=color, linewidths=.85,
                           zorder=4 if action == '1' else 5)
    for ax, metric in zip(axes, METRICS):
        ax.set_ylabel('SC (cum.)' if metric == 'SC' else metric, fontsize=8.5, labelpad=3)
        ax.set_xlim(-4, 166)
        ax.set_xticks([0, 40, 80, 120, 160])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
        ax.ticklabel_format(style='plain', axis='y', useOffset=False)
        ax.tick_params(labelsize=7, length=2, width=.4, pad=2)
        ax.grid(alpha=.22, linewidth=.45)
    for ax in grid[-1]:
        ax.set_xlabel('Event', fontsize=8.5, labelpad=2)
    legend_axis = axes[0] if args.stacked else axes[1]
    legend_metric = 'MK' if args.stacked else 'TD'
    if args.stacked:
        axes[0].set_ylim(1100, 7600)
    else:
        axes[1].set_ylim(-70, 2400)
    series = [Line2D([], [], color=METHODS[k][1], linewidth=1.2)
              for k in ('s050p050', 'c15', 'slack0')]
    ppo = Line2D([], [], marker='o', color='#555555', linestyle='none', markersize=3.5)
    greedy = Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor='#555555',
                    markeredgewidth=.85, linestyle='none', markersize=4)
    # Column-major legend entries give methods on the first row, actions below.
    handles = series + [ppo, greedy] if args.stacked else [series[0], ppo, series[1], greedy, series[2]]
    labels = ['HRL', 'Periodic (15)', 'Conditional', 'PPO', 'Greedy'] if args.stacked else [
        'HRL', 'PPO', 'Periodic (15)', 'Greedy', 'Conditional']
    legend = legend_axis.legend(handles, labels,
                           loc='upper left', ncol=5 if args.stacked else 3, fontsize=6.7,
                           handlelength=1.25, handletextpad=.35, columnspacing=.8,
                           borderpad=.25, labelspacing=.45, frameon=True,
                           facecolor='white', framealpha=.97, edgecolor='none')
    fig.canvas.draw()
    # Assert that no release marker sits underneath the in-panel legend.
    box = legend.get_window_extent(fig.canvas.get_renderer()).expanded(1.02, 1.05)
    for points in traces.values():
        for p in points:
            if box.contains(*legend_axis.transData.transform((p['Event'], p[legend_metric]))):
                raise ValueError('The legend obscures event data')
    png = out / 'seed_01_MK_TD_SC_OBJ_double_column.png'
    fig.savefig(png, dpi=360, facecolor='white')
    fig.savefig(png.with_suffix('.svg'), facecolor='white')
    plt.close(fig)
    (out / 'sources.json').write_text(json.dumps({
        'sources': sources, 'seed': 1, 'simulations_rerun': 0,
        'size_inches': [6.3, height], 'layout': '4x1' if args.stacked else '2x2',
        'legend': f'inside {legend_metric}, no event points covered',
        'weights': {'stability': .5, 'performance': .5},
        'objective': '0.25 MK + 0.25 TD + 0.5 cumulative SC',
        'markers': {'1': 'filled PPO', '2': 'hollow Greedy'}, 'points': traces,
    }, indent=2), encoding='utf-8')
    print(png)
    print('Verified data unchanged; legend does not overlap any event point.')


if __name__ == '__main__':
    main()
