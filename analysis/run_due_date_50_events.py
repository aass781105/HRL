"""Compare due-date magnitudes on 40 or 50 paired online events per case."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev
import sys

from run_due_date_magnitude_comparison import (
    FRACTIONS, METRICS, POLICIES, PROJECT_ROOT, SCENARIOS, import_project,
    read_csv, run_case, write_csv,
)

MODES = ("no_change", "10_30_50", "30_50_70")
DELTAS = tuple(f"{metric}_Delta_vs_{reference}" for metric in ("MK", "TD", "SC")
               for reference in ("No_Change", "10_30_50"))


def paired_events(api, reference_seed, scenario, seed, event_count):
    def load_events(policy):
        return [
            (float(r["Time"]), int(r["Fixed_Job_ID"]),
             -1 if r["Direction"] == "advance" else 1, float(r["Fraction"]), None)
            for r in read_csv(reference_seed / f"{scenario}_{policy}_change_events.csv")
        ]

    events = load_events("conditional")
    assert events == load_events("periodic10")
    assert len(events) == 40 and sum(event[2] < 0 for event in events) == 20
    extra = event_count - len(events)
    if not extra:
        return events
    rng = api["np"].random.default_rng([seed, SCENARIOS.index(scenario), 5040])
    times = rng.uniform(events[0][0], events[-1][0], size=extra)
    signs = rng.permutation([-1] * (extra // 2) + [1] * (extra // 2))
    fractions = rng.choice(tuple(FRACTIONS), size=extra)
    # New events have no fixed job; actual targets are sampled online in both runs.
    events.extend((float(t), None, int(s), float(f), None)
                  for t, s, f in zip(times, signs, fractions))
    assert len({e[0] for e in events}) == event_count
    assert sum(event[2] < 0 for event in events) == event_count // 2
    return sorted(events)


def run_seed(seed, args):
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params

    api = import_project(args.config)
    api["torch"].set_num_threads(1)
    device = api["torch"].device(params.configs.device)
    seed_dir = args.output_dir / f"seed{seed}"
    reference_seed = args.reference_dir / seed_dir.name
    clean_releases = {
        policy: [r for r in read_csv(path / seed_dir.name / "reschedule_events.csv")
                 if r["Mode"] == "no_change"]
        for policy, path in args.no_change_dirs.items()
    }
    for mode in args.modes[1:]:
        (seed_dir / mode).mkdir(parents=True)
    result = []
    for scenario in SCENARIOS:
        smaller = paired_events(api, reference_seed, scenario, seed, args.event_count)
        larger = [(t, job, sign, FRACTIONS[fraction], None)
                  for t, job, sign, fraction, _ in smaller]
        write_csv(seed_dir / f"{scenario}_event_plan.csv", [
            dict(Event=i, Time=t, Reference_Job_ID=job, Direction="advance" if sign < 0 else "delay",
                 Fraction_10_30_50=fraction, Fraction_30_50_70=FRACTIONS[fraction])
            for i, (t, job, sign, fraction, _) in enumerate(smaller, 1)
        ])
        for policy in POLICIES:
            reference_releases = [r for r in clean_releases[policy] if r["Scenario"] == scenario] \
                if policy in clean_releases else None
            for mode in args.modes[1:]:
                events = larger if mode == "30_50_70" else smaller
                row = run_case(api, seed, scenario, policy, reference_seed, seed_dir / mode,
                               device, include_buffer_targets=True, events=events, mode=mode,
                               normal_due_range=args.normal_due_range,
                               reference_releases=reference_releases)
                result.append(row)
                print(f"[DONE] seed={seed} {scenario} {policy} {mode}: "
                      f"TD={row['TD']:.2f} SC={row['SC']:.2f} "
                      f"applied={row['Due_Changes']}/{args.event_count}",
                      flush=True)
    return result


def result_key(row):
    return row["Scenario"], int(row["Seed"]), row["Policy"], row["Mode"]


def load_no_change(args):
    if not args.no_change_dirs:
        return {result_key(r): r for r in read_csv(args.reference_dir / "comparison.csv")
                if r["Mode"] == "no_change"}
    rename = dict(MK="Makespan", TD="Tardiness", Release_Count="Reschedule_Count_Excluding_Initial")
    rows = {}
    for policy, folder in args.no_change_dirs.items():
        for seed in range(1, 6):
            for r in read_csv(folder / f"seed{seed}" / "summary.csv"):
                if r["Mode"] == "no_change":
                    assert int(r["Seed"]) == seed
                    rows[r["Scenario"], seed, policy, r["Mode"]] = {
                        k: r.get(rename.get(k, k), "0") for k in METRICS
                    }
    return rows


def format_paired_summary(rows):
    result = []
    for row in rows:
        is_delta = row["Mode"] != "no_change"
        formatted = dict(Scenario=row["Scenario"], Policy=row["Policy"],
                         Mode="Delta" if is_delta else "No change")
        for metric in ("MK", "TD", "SC"):
            key = f"{metric}_Delta_vs_No_Change" if is_delta else metric
            avg, sd = row[f"{key}_Mean"], row[f"{key}_SD"]
            value = f"{avg:+.2f}" if is_delta and avg else f"{avg:.2f}"
            formatted[metric] = f"{value} ({sd:.2f})"
        result.append(formatted)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--event-count", type=int, choices=(40, 50), default=50)
    parser.add_argument("--normal-due-range", type=float, nargs=2, default=(8, 12))
    parser.add_argument("--conditional-no-change-dir", type=Path)
    parser.add_argument("--periodic-no-change-dir", type=Path)
    parser.add_argument("--larger-only", action="store_true", help="Run only the 30/50/70 magnitudes")
    args = parser.parse_args()
    args.modes = ("no_change", "30_50_70") if args.larger_only else MODES
    args.normal_due_range = tuple(args.normal_due_range)
    args.no_change_dirs = {
        k: v for k, v in zip(POLICIES, (args.conditional_no_change_dir, args.periodic_no_change_dir))
        if v is not None
    }
    if not 0 < args.normal_due_range[0] <= args.normal_due_range[1]:
        parser.error("--normal-due-range requires 0 < LOW <= HIGH")
    if (args.no_change_dirs or args.normal_due_range != (8, 12)) and len(args.no_change_dirs) != 2:
        parser.error("custom baselines require both no-change directories")
    no_change = load_no_change(args)
    assert len(no_change) == 30
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(run_seed, seed, args) for seed in range(1, 6)]
        new = {result_key(row): row for task in tasks for row in task.result()}
    assert len(new) == 30 * (len(args.modes) - 1)
    rows = []
    for key, old in sorted(no_change.items()):
        cases = [
            dict(Scenario=key[0], Seed=key[1], Policy=key[2], Mode=MODES[0],
                 **{k: float(old[k] or 0) for k in METRICS}),
            *(new[(*key[:3], mode)] for mode in args.modes[1:]),
        ]
        for case in cases:
            for metric in ("MK", "TD", "SC"):
                case[f"{metric}_Delta_vs_No_Change"] = case[metric] - cases[0][metric]
                if not args.larger_only:
                    case[f"{metric}_Delta_vs_10_30_50"] = case[metric] - cases[1][metric]
            rows.append(case)
    summaries = []
    for scenario in SCENARIOS:
        for policy in POLICIES:
            for mode in args.modes:
                selected = [r for r in rows if (r["Scenario"], r["Policy"], r["Mode"])
                            == (scenario, policy, mode)]
                assert len(selected) == 5
                summary = dict(Scenario=scenario, Policy=policy, Mode=mode, N=len(selected))
                for metric in (*METRICS, *DELTAS):
                    if metric not in selected[0]:
                        continue
                    values = [r[metric] for r in selected]
                    summary[f"{metric}_Mean"] = mean(values)
                    summary[f"{metric}_SD"] = stdev(values)
                summaries.append(summary)
    write_csv(args.output_dir / "comparison.csv", rows)
    write_csv(args.output_dir / "summary_by_scenario.csv", summaries)
    if args.larger_only:
        write_csv(args.output_dir / "mk_td_sc_mean_std_with_paired_delta.csv",
                  format_paired_summary(summaries))


if __name__ == "__main__":
    main()
