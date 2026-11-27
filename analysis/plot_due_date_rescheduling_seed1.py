"""Plot the 8-12 seed-1 arrival and due-change traces for two PPO rules."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from run_due_date_change_pilot import PROJECT_ROOT


POLICIES = {"conditional": ("Conditional", "#126a70"), "periodic10": ("Periodic 10", "#b24c1e")}
MODES = {"no_change": ("No changes", "--"), "40_due_changes": ("Online changes", "-")}
SCENARIOS = {"baseline": "Baseline", "urgent": "Urgent", "burst_cluster": "Burst"}
COMPONENTS = [
    ("ASD", 0.001, "#668d9d"),
    ("Flip", 0.1, "#dda33a"),
    ("Machine_Change", 2.0, "#95566f"),
]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def validate_trace(rows, expected, policy, mode):
    arrivals = [r for r in rows if r["Type"] == "arrival"]
    dates = [r for r in rows if r["Type"] == "due_change"]
    assert [int(r["Arrival_Event"]) for r in arrivals] == list(range(1, 161))
    assert len(dates) == (40 if mode == "40_due_changes" else 0)
    assert all(r["Action"] == "HOLD" and r["Due_Job_ID"] for r in dates)
    times = [float(r["Time"]) for r in rows]
    assert all(a < b for a, b in zip(times, times[1:]))
    releases = [int(r["Arrival_Event"]) for r in arrivals if r["Action"] == "PPO"]
    assert len(releases) == int(expected["Reschedule_Count_Excluding_Initial"])
    if policy == "periodic10":
        assert releases == list(range(10, 161, 10))
    assert abs(float(rows[-1]["TD_After"]) - float(expected["Tardiness"])) < 1e-7
    running_sc = 0.0
    for r in rows:
        added = float(r["SC_Added"])
        assert abs(sum(float(r[k]) * w for k, w, _ in COMPONENTS) - added) < 1e-7
        running_sc += added
        assert abs(running_sc - float(r["SC_Total"])) < 1e-7
    assert abs(running_sc - float(expected["SC"])) < 1e-7
    return [float(r["Time"]) for r in arrivals]


def load_scenario(trace_root, scenario):
    traces, arrival_times = {}, None
    due_times = None
    for policy in POLICIES:
        folder = trace_root / policy
        prior = PROJECT_ROOT / "analysis_results" / f"{policy}_due_date_8to12_online_5seeds" / "seed1"
        current = {(r["Scenario"], r["Mode"]): r for r in read(folder / "summary.csv")}
        reference = {(r["Scenario"], r["Mode"]): r for r in read(prior / "summary.csv")}
        for mode in MODES:
            metrics, expected = (source[scenario, mode] for source in (current, reference))
            for key in ("Makespan", "Tardiness", "SC", "Reschedule_Count_Excluding_Initial"):
                assert abs(float(metrics[key]) - float(expected[key])) < 1e-7, (scenario, policy, mode, key)
            rows = read(folder / f"{scenario}_{mode}_trace.csv")
            t_arrivals = validate_trace(rows, expected, policy, mode)
            if arrival_times is None:
                arrival_times = t_arrivals
            assert t_arrivals == arrival_times
            if mode == "40_due_changes":
                events = [(r["Time"], r["Due_Direction"]) for r in rows if r["Type"] == "due_change"]
                if due_times is None:
                    due_times = events
                assert events == due_times
                previous_events = read(prior / f"{scenario}_change_events.csv")
                assert [(r["Time"], r["Due_Direction"], r["Due_Job_ID"]) for r in rows if r["Type"] == "due_change"] == [
                    (r["Time"], r["Direction"], r["Job_ID"]) for r in previous_events
                ]
            trace_times = [float(r["Time"]) for r in rows]
            x = np.interp(trace_times, arrival_times, np.arange(1, 161))
            traces[policy, mode] = (rows, x)
    return traces, due_times, arrival_times


def plot(scenario, traces, due_times, arrival_times, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10})
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12.0, 9.2),
                             gridspec_kw={"height_ratios": [1.55, 1.0, 1.2, 0.85, 0.85]})
    fig.subplots_adjust(left=0.087, right=0.982, top=0.865, bottom=0.1, hspace=0.2)
    fig.text(0.087, 0.972, f"{SCENARIOS[scenario]} | Seed 1", fontsize=17, fontweight="bold", va="top")
    fig.text(0.087, 0.935, "Normal due-date factor: 8-12   /   40 online due-date changes", color="#4a5660", va="top")
    line_handles = []
    for (policy, mode), (rows, x) in traces.items():
        policy_label, color = POLICIES[policy]
        mode_label, line = MODES[mode]
        opts = dict(color=color, linestyle=line, linewidth=1.5, alpha=0.94 if line == "-" else 0.74)
        axes[0].step(x, [float(r["TD_After"]) for r in rows], where="post", **opts)
        axes[2].step(x, [float(r["SC_Total"]) for r in rows], where="post", **opts)
        arrival_rows = [r for r in rows if r["Type"] == "arrival"]
        axes[1].step([int(r["Arrival_Event"]) for r in arrival_rows],
                     [int(r["Negative_Slack_Before"]) for r in arrival_rows], where="post", **opts)
        line_handles.append(Line2D([], [], label=f"{policy_label} / {mode_label}", **opts))
    for direction, marker, color in (("advance", "v", "#9e3051"), ("delay", "^", "#526072")):
        event_x = np.interp([float(t) for t, kind in due_times if kind == direction], arrival_times, np.arange(1, 161))
        axes[0].scatter(event_x, np.full_like(event_x, 1.018), marker=marker, color=color,
                        s=15, transform=axes[0].get_xaxis_transform(), clip_on=False, zorder=5)
        line_handles.append(Line2D([], [], label=f"Due date {direction}", color=color, marker=marker,
                                   linestyle="None", markersize=4))
    fig.legend(handles=line_handles, loc="upper left", bbox_to_anchor=(0.082, 0.916),
               ncol=3, fontsize=9, frameon=False, columnspacing=1.5, borderaxespad=0.35)

    axes[0].set_ylabel("Projected TD")
    axes[1].set_ylabel("Jobs with\nnegative slack")
    axes[1].yaxis.get_major_locator().set_params(integer=True)
    axes[2].set_ylabel("Cumulative SC")
    cap = 0.0
    for ax, (policy, (label, _)) in zip(axes[3:], POLICIES.items()):
        rows = [r for r in traces[policy, "40_due_changes"][0] if r["Action"] == "PPO"]
        x = [int(r["Arrival_Event"]) for r in rows]
        bottom = np.zeros(len(x))
        for key, weight, color in COMPONENTS:
            values = np.array([float(r[key]) * weight for r in rows])
            ax.bar(x, values, bottom=bottom, width=1.45, color=color, label=key.replace("_", " "), zorder=3)
            bottom += values
        ax.set_ylabel(f"{label}\nSC added")
        cap = max(cap, max(bottom))
    for ax in axes[3:]:
        ax.set_ylim(0, cap * 1.09)
    handles, labels = axes[3].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.984, 0.031),
               frameon=False, ncol=3, fontsize=9)
    for ax in axes:
        ax.set_xlim(0, 161)
        ax.set_xticks([1, 20, 40, 60, 80, 100, 120, 140, 160])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6e8", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#a8b3b8")
        ax.tick_params(axis="both", labelsize=9, color="#a8b3b8")
    axes[-1].set_xlabel("Arrival event")
    fig.text(0.087, 0.045, "TD after the event; ordinary slack before arrival decisions. SC bars show online-change runs only.",
             fontsize=8.5, color="#4a5660")
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for scenario in SCENARIOS:
        traces, events, arrivals = load_scenario(args.trace_dir, scenario)
        output = args.output_dir / f"{scenario}_seed1_due_date_8to12.png"
        plot(scenario, traces, events, arrivals, output)
        print(f"[PLOT] {output}")


if __name__ == "__main__":
    main()
