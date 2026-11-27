"""Replay due-date events with larger, paired magnitudes."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import sys

from evaluate_hlppo_fixed_training_instance import PROJECT_ROOT, import_project
from run_due_date_change_pilot import read_csv, rollout, write_csv
from run_periodic10_due_date_change_pilot import override_normal_due_range


SCENARIOS = ("baseline", "urgent", "burst_cluster")
POLICIES = ("conditional", "periodic10")
FRACTIONS = {0.1: 0.3, 0.3: 0.5, 0.5: 0.7}
METRICS = (
    "MK", "TD", "SC", "ASD", "Flip", "Machine_Change", "Release_Count",
    "Due_Changes", "Applied_Advance", "Applied_Delay", "No_Candidate", "Newly_Tardy",
)


def run_case(api, seed, scenario, policy, reference_path, output_path, device, *,
             include_buffer_targets=False, events=None, mode="30_50_70",
             normal_due_range=(8, 12), reference_releases=None):
    stem = f"{scenario}_{policy}"
    if events is None:
        old_audits = read_csv(reference_path / f"{stem}_change_events.csv")
        events = [
            (float(r["Time"]), int(r["Fixed_Job_ID"]),
             -1 if r["Direction"] == "advance" else 1,
             FRACTIONS[float(r["Fraction"])], None)
            for r in old_audits
        ]
        assert len(events) == 40 and sum(event[2] < 0 for event in events) == 20
    rng = api["np"].random.default_rng([seed, SCENARIOS.index(scenario), 1931])
    with override_normal_due_range(normal_due_range, include_initial=True):
        result = rollout(
            api, None, device, scenario, seed, events, online_rng=rng,
            conditional=policy == "conditional",
            cadence=10 if policy == "periodic10" else None,
            include_buffer_targets=include_buffer_targets,
        )
    audits = result["audits"]
    assert len(audits) == len(events)
    used = set()
    for audit, (time, reference_job, sign, fraction, _) in zip(audits, events):
        assert audit["Time"] == time and audit["Fixed_Job_ID"] == reference_job
        assert audit["Fraction"] == fraction and audit["Action"] == "HOLD"
        assert (audit["Direction"] == "advance") == (sign < 0)
        if audit["Applied"]:
            job = audit["Job_ID"]
            due, new_due = audit["Old_Due"], audit["New_Due"]
            assert job not in used and time < min(due, new_due)
            if audit["Job_Status"] == "buffer":
                assert include_buffer_targets and audit["Completion_Before"] is None
            else:
                assert audit["Job_Status"] == "scheduled_unfinished"
                assert audit["Completion_Before"] > time
            assert isclose(new_due - due, sign * fraction * (due - time), abs_tol=1e-8)
            used.add(job)
        else:
            assert audit["Candidate_Count"] == 0 and audit["Job_Status"] == "no_candidate"
    if result["releases"]:
        # The action before the first due-date event must match the reference rollout.
        old_releases = reference_releases
        if old_releases is None:
            old_releases = read_csv(reference_path / f"{stem}_reschedule_events.csv")
        time_limit = events[0][0]
        before = [r for r in result["releases"] if r["Time"] < time_limit]
        old_before = [r for r in old_releases if float(r["Time"]) < time_limit]
        assert len(before) == len(old_before)
        for actual, old in zip(before, old_before):
            assert all(isclose(float(actual[k]), float(old[k]), abs_tol=1e-8)
                       for k in ("Time", "ASD", "Flip", "Machine_Change", "SC"))

    write_csv(output_path / f"{stem}_change_events.csv", audits)
    write_csv(output_path / f"{stem}_reschedule_events.csv", result["releases"])
    return dict(
        Scenario=scenario, Seed=seed, Policy=policy, Mode=mode,
        MK=result["final"]["makespan"], TD=result["final"]["tardiness"],
        **result["stability"],
        Release_Count=sum(r["Releases"] for r in result["releases"]),
        Due_Changes=len(used),
        Applied_Advance=sum(r["Applied"] and r["Direction"] == "advance" for r in audits),
        Applied_Delay=sum(r["Applied"] and r["Direction"] == "delay" for r in audits),
        No_Candidate=len(audits) - len(used),
        Newly_Tardy=sum(r["Newly_Tardy"] for r in audits),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include-buffer-targets", action="store_true",
                        help="Draw from the buffer as well as scheduled unfinished jobs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    old_rows = {
        (r["Scenario"], int(r["Seed"]), r["Policy"], r["Mode"]): r
        for r in read_csv(args.reference_dir / "comparison.csv")
    }
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params

    api = import_project(args.config)
    api["torch"].set_num_threads(1)
    device = api["torch"].device(params.configs.device)
    reference_mode = "buffer_or_scheduled" if args.include_buffer_targets else "scheduled_only"
    rows = []
    for seed in range(1, 6):
        seed_dir = args.output_dir / f"seed{seed}"
        seed_dir.mkdir()
        for scenario in SCENARIOS:
            for policy in POLICIES:
                key = scenario, seed, policy
                cases = []
                for old_mode, mode in (("no_change", "no_change"), (reference_mode, "10_30_50")):
                    source = old_rows[(*key, old_mode)]
                    cases.append(dict(Scenario=scenario, Seed=seed, Policy=policy, Mode=mode,
                                      **{k: float(source[k] or 0) for k in METRICS}))
                cases.append(run_case(
                    api, seed, scenario, policy, args.reference_dir / seed_dir.name, seed_dir, device,
                    include_buffer_targets=args.include_buffer_targets,
                ))
                reference_td = cases[0]["TD"]
                prior_td = cases[1]["TD"]
                for case in cases:
                    case["TD_Delta_vs_No_Change"] = case["TD"] - reference_td
                    case["TD_Delta_vs_10_30_50"] = case["TD"] - prior_td
                rows.extend(cases)
                print(f"[{len(rows) // 3}/30] {scenario} seed={seed} {policy}: "
                      f"TD={cases[-1]['TD']:.2f}, changes={cases[-1]['Due_Changes']}", flush=True)

    summaries = []
    for scenario in SCENARIOS:
        for policy in POLICIES:
            for mode in ("no_change", "10_30_50", "30_50_70"):
                selected = [r for r in rows if (r["Scenario"], r["Policy"], r["Mode"])
                            == (scenario, policy, mode)]
                assert len(selected) == 5
                summary = dict(Scenario=scenario, Policy=policy, Mode=mode, N=len(selected))
                for key in (*METRICS, "TD_Delta_vs_No_Change", "TD_Delta_vs_10_30_50"):
                    values = [r[key] for r in selected]
                    summary[f"{key}_Mean"] = mean(values)
                    summary[f"{key}_SD"] = stdev(values)
                summaries.append(summary)
    write_csv(args.output_dir / "comparison.csv", rows)
    write_csv(args.output_dir / "summary_by_scenario.csv", summaries)


if __name__ == "__main__":
    main()
