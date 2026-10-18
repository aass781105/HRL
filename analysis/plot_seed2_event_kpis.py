"""Plot paired MK/TD/cumulative-SC/OBJ traces from saved event logs; no simulation."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
METHODS = {
    "s050p050": ("HRL", "#2563eb"),
    "c15": ("Periodic PPO (15)", "#dc2626"),
    "slack0": ("Conditional PPO", "#16a34a"),
}
METRICS = ("MK", "TD", "SC", "OBJ")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-5, rel_tol=1e-9):
        raise ValueError(f"Inconsistent event KPI: {actual} != {expected}")


def load_traces(root, seed=2):
    summary = [row for row in read_csv(root / "all_seed_results.csv")
               if int(row["Seed"]) == seed and row["Method_Key"] in METHODS]
    if len(summary) != len(METHODS) or len({row["Method_Key"] for row in summary}) != len(METHODS):
        raise ValueError("Expected one result per method")
    if len({row["Environment_SHA256"] for row in summary}) != 1:
        raise ValueError("Methods did not use the same environment")
    traces, sources = {}, {}
    for final in summary:
        method = final["Method_Key"]
        output = Path(final["Output_Dir"])
        logs = list(output.glob("*_ppo_release_log.csv"))
        if len(logs) != 1:
            raise ValueError("Expected exactly one release log")
        records = read_csv(logs[0])
        if any(row["Record_Type"] == "FLUSH" for row in records):
            raise ValueError("This plot requires explicit handling of separate terminal flush records")
        points = []
        for row in records:
            if row["Record_Type"] not in ("INIT", "STEP"):
                continue
            initial = row["Record_Type"] == "INIT"
            sc = 0.0 if initial else float(row["Stability_Cost_Total"])
            if not initial:
                close(sc, .001 * float(row["ASD_Total"]) + .1 * float(row["Flip_Total"])
                      + 2.0 * float(row["Machine_Change_Total"]))
            mk, td = float(row["Makespan"]), float(row["Total_Tardiness"])
            obj = .25 * (mk + td) + .5 * sc
            close(obj, row["OBJ"])
            points.append({
                "Method_Key": method, "Method": METHODS[method][0], "Seed": seed,
                "Event": int(row["Event_ID"]), "Time": float(row["Time"]),
                "Action_Requested": row["Action_Requested"], "Action_Executed": row["Action_Executed"],
                "Lower_Method": row["Lower_Method"], "Released": int(row["Released"]),
                "Forced_Last_Release": int(row["Forced_Last_Release"] or 0),
                "MK": mk, "TD": td, "SC": sc, "OBJ": obj,
            })
        if [point["Event"] for point in points] != list(range(int(final["Action_Total"]) + 1)):
            raise ValueError("Missing or duplicated events")
        for field, final_field in (("MK", "Makespan"), ("TD", "Tardiness"),
                                   ("SC", "Stability_Cost"), ("OBJ", "OBJ_S050_P050")):
            close(points[-1][field], final[final_field])
        if any(b["SC"] + 1e-5 < a["SC"] for a, b in zip(points, points[1:])):
            raise ValueError("Cumulative SC decreased")
        for action, field in ((1, "Executed_PPO_Count"), (2, "Executed_Greedy_Count")):
            actual = sum(point["Action_Executed"] == str(action) for point in points)
            if actual != int(final[field]):
                raise ValueError(f"Executed action count mismatch for {method}: {field}")
        for point in points:
            if point["Released"] and point["Action_Executed"] not in ("1", "2"):
                raise ValueError("A release has an unknown executed action")
        traces[method] = points
        sources[method] = {"path": str(logs[0]), "sha256": hashlib.sha256(logs[0].read_bytes()).hexdigest()}
    times = [[point["Time"] for point in traces[method]] for method in METHODS]
    for compared in times[1:]:
        for first, other in zip(times[0], compared):
            close(first, other)
    return traces, sources


def create_plot(root, seed=2, action_markers=False, show_footer=True, show_baseline=True):
    traces, sources = load_traces(root, seed)
    suffix = "_action_markers" if action_markers else ""
    if not show_footer:
        suffix += "_no_footer"
    if not show_baseline:
        suffix += "_no_baseline"
    destination = root / "event_analysis" / f"baseline_seed_{seed:02d}_S050_P050{suffix}"
    if destination.exists():
        raise FileExistsError(f"Keep the existing plot; choose a new destination: {destination}")
    destination.mkdir(parents=True)
    fig, axes = plt.subplots(4, 1, figsize=(14, 12.5), sharex=True)
    for method, (label, color) in METHODS.items():
        points = traces[method]
        releases = [point for point in points if point["Released"]]
        for axis, metric in zip(axes, METRICS):
            axis.step([point["Event"] for point in points], [point[metric] for point in points],
                      where="post", color=color, linewidth=1.8, label=label)
            if action_markers:
                for action in (1, 2):
                    selected = [point for point in releases if point["Action_Executed"] == str(action)]
                    axis.scatter([point["Event"] for point in selected],
                                 [point[metric] for point in selected],
                                 marker="o", facecolors="white" if action == 2 else color,
                                 edgecolors=color, linewidths=1.5,
                                 s=38 if action == 2 else 27, zorder=5 if action == 2 else 4)
            else:
                axis.scatter([point["Event"] for point in releases], [point[metric] for point in releases],
                             color=color, s=25, zorder=4)
    for axis, metric in zip(axes, METRICS):
        axis.set_ylabel("SC (cumulative)" if metric == "SC" else metric, fontsize=12)
        axis.grid(alpha=.25)
        axis.ticklabel_format(style="plain", axis="y", useOffset=False)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.tick_params(labelsize=10)
        axis.margins(x=.015)
    handles, labels = axes[0].get_legend_handles_labels()
    if action_markers:
        handles.extend([
            Line2D([], [], marker="o", color="#555555", linestyle="none", markersize=5),
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#555555",
                   markeredgewidth=1.5, linestyle="none", markersize=6),
        ])
        labels.extend(["Full rescheduling (PPO)", "Constrained insertion (Greedy)"])
        axes[0].legend(handles, labels, loc="upper left", ncol=3, fontsize=10)
    else:
        handles.append(Line2D([], [], marker="o", color="#555555", linestyle="none", markersize=5))
        labels.append("Release event")
        axes[0].legend(handles, labels, loc="upper left", ncol=4, fontsize=10)
    axes[-1].set_xlabel("Event", fontsize=12)
    title_prefix = "Baseline seed" if show_baseline else "Seed"
    fig.suptitle(f"{title_prefix} {seed:02d}: MK, TD, SC and OBJ\n"
                 "Stability : Performance = 0.5 : 0.5", fontsize=15)
    if show_footer:
        fig.text(.5, .015, "SC = 0.001 ASD + 0.1 Flip + 2 MCh (release-cumulative); "
                 "OBJ = 0.25 MK + 0.25 TD + 0.5 SC.\n"
                 "Markers show executed actions, including forced final PPO releases. "
                 "MK/TD describe the scheduled plan; buffer jobs enter on release.",
                 ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, .055 if show_footer else .005, 1, .96), h_pad=1.2)
    png = destination / f"baseline_seed_{seed:02d}_MK_TD_SC_OBJ.png"
    fig.savefig(png, dpi=180, facecolor="white")
    if action_markers:
        fig.savefig(png.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    rows = [point for method in METHODS for point in traces[method]]
    with (destination / "event_kpis.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "sources.json").write_text(json.dumps({"seed": seed, "sources": sources,
        "sc": "0.001 ASD + 0.1 Flip + 2 MCh, summed over releases",
        "obj": "0.25 MK + 0.25 TD + 0.5 SC", "simulations_rerun": 0,
        "action_markers": action_markers,
        "show_footer": show_footer,
        "show_baseline": show_baseline,
        "marker_semantics": "Action_Executed: 1=filled PPO circle, 2=hollow Greedy circle"
            if action_markers else "Release event",
        "includes_hold_curve": True}, indent=2), encoding="utf-8")
    print(f"[PLOT] {png}")
    for method in METHODS:
        print(json.dumps(traces[method][-1]))
        if action_markers:
            print(json.dumps({"method": method,
                              "ppo_markers": sum(p["Released"] and p["Action_Executed"] == "1" for p in traces[method]),
                              "greedy_markers": sum(p["Released"] and p["Action_Executed"] == "2" for p in traces[method]),
                              "points": len(traces[method])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--action-markers", action="store_true",
                        help="Draw Greedy releases as hollow circles and PPO releases as filled circles")
    parser.add_argument("--no-footer", action="store_true", help="Omit the explanatory footer")
    parser.add_argument("--no-baseline", action="store_true", help="Omit Baseline from the figure title")
    args = parser.parse_args()
    create_plot(args.results_root.resolve(), args.seed, args.action_markers, not args.no_footer,
                not args.no_baseline)
