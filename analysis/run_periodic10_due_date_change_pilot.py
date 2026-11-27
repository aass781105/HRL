"""Pair periodic or conditional PPO rollouts with and without due-date changes."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from run_due_date_change_pilot import (
    PROJECT_ROOT, import_project, make_changes, make_env, read_csv, rollout, td, write_csv,
)


def fixed_changes(path):
    rows = read_csv(path)
    events = [
        (float(r["Time"]), int(r["Job_ID"]), -1 if r["Direction"] == "advance" else 1,
         float(r["Fraction"]), float(r["New_Due"]))
        for r in rows
    ]
    assert sorted(events) == events
    assert len(events) == len({r[1] for r in events}) == 40
    assert sum(r[2] < 0 for r in events) == 20
    return rows, events


def pair_changes_with_due_range(events, arrivals, rng):
    # Reserve still-valid targets, including those belonging to later events.
    used = {jid for t, jid, _, _, _ in events if arrivals[jid][0] <= t < arrivals[jid][1]}
    paired = []
    for t, jid, sign, fraction, _ in events:
        if jid not in used or not arrivals[jid][0] <= t < arrivals[jid][1]:
            candidates = sorted(j for j, (a, d, _) in arrivals.items() if a <= t < d and j not in used)
            if not candidates:
                raise ValueError(f"No replacement job for due-date event at {t:.6f}")
            jid = int(rng.choice(candidates))
            used.add(jid)
        due = arrivals[jid][1]
        paired.append((t, jid, sign, fraction, due + sign * fraction * (due - t)))
    assert len({event[1] for event in paired}) == len(events)
    return paired


def original_arrival_stream(api, seed, scenario):
    env = make_env(api, 1)
    env.scenario_override = scenario
    try:
        env.reset(seed=seed, options={"needs_baseline": False})
        arrivals = {}
        for step in range(env.event_horizon):
            for job in env.orch.buffer:
                arrivals[int(job.job_id)] = (
                    float(env.t_now), float(job.meta["due_date"]),
                    tuple(tuple(float(v) for v in op.time_row) for op in job.operations),
                )
            env.orch.buffer.clear()
            if step + 1 < env.event_horizon:
                env._advance_to_next_arrival()
        return arrivals
    finally:
        env.close()


@contextmanager
def override_normal_due_range(bounds, *, include_initial=False):
    import dynamic_job_stream
    import hl_gate_env

    scenario_config = hl_gate_env.scenario_config

    def range_config(cfg, scenario):
        resolved = scenario_config(cfg, scenario)
        resolved.hl_due_date_k_normal_low, resolved.hl_due_date_k_normal_high = bounds
        return resolved

    with ExitStack() as stack:
        stack.enter_context(patch.object(hl_gate_env, "scenario_config", range_config))
        if include_initial:
            stack.enter_context(patch.object(dynamic_job_stream, "scenario_config", range_config))
        yield


def summarize(scenario, seed, orig, changed):
    result = changed if changed is not None else orig
    due = result["due"]
    actual = result["finishes"]
    tardiness = result["final"]["tardiness"]
    original_plan_new_due = td(orig["finishes"], due)
    audits = result["audits"]
    waits = [r["Wait_To_Next_Reschedule"] for r in audits]
    active_waits = [r["Wait_To_Next_Reschedule"] for r in audits if r["Applied"] and not r["Already_Complete"]]
    return dict(
        Scenario=scenario, Seed=seed, Mode="40_due_changes" if changed is not None else "no_change",
        Makespan=result["final"]["makespan"], Tardiness=tardiness, **result["stability"],
        Already_Complete=sum(r["Already_Complete"] for r in audits) if audits else None,
        Already_Complete_Advance=sum(r["Already_Complete"] and r["Direction"] == "advance" for r in audits) if audits else None,
        Already_Complete_Delay=sum(r["Already_Complete"] and r["Direction"] == "delay" for r in audits) if audits else None,
        Buffer_At_Change=sum(r["Job_Status"] == "buffer" for r in audits) if audits else None,
        Scheduled_Unfinished_At_Change=sum(r["Job_Status"] == "scheduled_unfinished" for r in audits) if audits else None,
        Advance_Newly_Tardy=sum(r["Newly_Tardy"] for r in audits) if audits else None,
        Finished_Before_Next_Reschedule=sum(r["Finished_Before_Next_Reschedule"] for r in audits) if audits else None,
        Median_Wait_To_Next_Reschedule=median(waits) if waits else None,
        Median_Wait_Unfinished_At_Change=median(active_waits) if active_waits else None,
        Original_Plan_TD_With_Current_Due=original_plan_new_due,
        Mechanical_Due_Date_TD_Delta=original_plan_new_due - orig["final"]["tardiness"],
        Rescheduled_Plan_TD_Delta_Same_Due=tardiness - original_plan_new_due,
        Final_TD_Delta_vs_No_Change=tardiness - orig["final"]["tardiness"],
        Current_Plan_TD_With_Original_Due=td(actual, orig["due"]),
        PPO_Decisions=result["actions"]["PPO"],
        Reschedule_Count_Excluding_Initial=sum(r["Releases"] for r in result["releases"]),
        New_Jobs=len(result["arrivals"]), Due_Changes=sum(r["Applied"] for r in audits),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--events-from", type=Path, help="Reuse a fixed event table; otherwise pre-sample from the original arrival stream")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--event-trace", action="store_true", help="Write per-arrival and per-change TD and SC")
    parser.add_argument("--policy", choices=("periodic10", "conditional"), default="periodic10")
    parser.add_argument("--online-targets", action="store_true",
                        help="Use the reference event times and draw an eligible job when each event occurs")
    parser.add_argument("--exclude-buffer-targets", action="store_true",
                        help="Draw online targets only from scheduled unfinished jobs")
    parser.add_argument("--normal-due-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="Override only the normal job due-date multipliers for this run")
    parser.add_argument("--include-initial-normal-jobs", action="store_true",
                        help="Apply --normal-due-range to opening jobs as well as later arrivals")
    parser.add_argument("--reference-results", type=Path, help="Previous summary CSV for the compact comparison")
    args = parser.parse_args()
    if args.normal_due_range and not 0 < args.normal_due_range[0] <= args.normal_due_range[1]:
        parser.error("--normal-due-range requires 0 < LOW <= HIGH")
    if args.include_initial_normal_jobs and not args.normal_due_range:
        parser.error("--include-initial-normal-jobs requires --normal-due-range")
    if args.online_targets and not args.events_from:
        parser.error("--online-targets requires --events-from")
    if args.exclude_buffer_targets and not args.online_targets:
        parser.error("--exclude-buffer-targets requires --online-targets")
    if args.reference_results and (not args.normal_due_range or args.policy != "periodic10"):
        parser.error("--reference-results requires --normal-due-range and --policy periodic10")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params  # Apply device selection before loading the shared environment.

    api = import_project(args.config)
    api["torch"].set_num_threads(1)
    conditional = args.policy == "conditional"

    def run(scenario, events, online_rng=None):
        options = dict(cadence=None if conditional else 10, conditional=conditional,
                       online_rng=online_rng, record_trace=args.event_trace,
                       include_buffer_targets=not args.exclude_buffer_targets)
        if not args.normal_due_range:
            return rollout(api, None, None, scenario, args.seed, events, **options)
        with override_normal_due_range(args.normal_due_range, include_initial=args.include_initial_normal_jobs):
            return rollout(api, None, None, scenario, args.seed, events, **options)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    references = ({r["Scenario"]: r for r in read_csv(args.events_from / "summary.csv")}
                  if args.events_from else None)
    summaries = []
    release_log = []
    for scenario_idx, scenario in enumerate(("baseline", "urgent", "burst_cluster")):
        seed_key = [args.seed, scenario_idx, 481]
        reference_arrivals = None
        if args.events_from:
            src, reference_events = fixed_changes(args.events_from / f"{scenario}_change_events.csv")
            assert int(references[scenario]["Seed"]) == args.seed
        else:
            reference_arrivals = original_arrival_stream(api, args.seed, scenario)
            reference_events = make_changes(reference_arrivals, api["np"].random.default_rng(seed_key), 40)
        print(f"[RUN] {scenario} no change", flush=True)
        orig = run(scenario, [])
        if reference_arrivals is not None:
            assert {j: (a, p) for j, (a, _, p) in reference_arrivals.items()} == {
                j: (a, p) for j, (a, _, p) in orig["arrivals"].items()
            }
        else:
            assert len(orig["arrivals"]) == int(references[scenario]["New_Jobs"])
        online_rng = None
        if args.online_targets:
            events = reference_events
            online_rng = api["np"].random.default_rng([args.seed, scenario_idx, 1931])
        elif args.normal_due_range:
            rng = api["np"].random.default_rng(seed_key)
            events = pair_changes_with_due_range(reference_events, orig["arrivals"], rng)
        else:
            events = reference_events
            for idx, (t, jid, _, _, _) in enumerate(events):
                a, d, _ = orig["arrivals"][jid]
                old_due = (reference_arrivals[jid][1] if reference_arrivals is not None
                           else float(src[idx]["Old_Due"]))
                assert a <= t < d and abs(d - old_due) < 1e-8
        print(f"[RUN] {scenario} 40 due changes", flush=True)
        changed = run(scenario, events, online_rng=online_rng)
        assert orig["arrivals"] == changed["arrivals"]
        actual = {j: d for j, d in changed["due"].items() if d != orig["due"][j]}
        if args.online_targets:
            applied = [r for r in changed["audits"] if r["Applied"]]
            assert len(applied) == len(actual)
            assert actual == {r["Job_ID"]: r["New_Due"] for r in applied}
            assert all(r["Job_Status"] in ("buffer", "scheduled_unfinished") for r in applied)
            if args.exclude_buffer_targets:
                assert all(r["Job_Status"] == "scheduled_unfinished" for r in applied)
        else:
            assert actual == {j: d for _, j, _, _, d in events}
        for result in (orig, changed):
            if conditional:
                release_steps = [r["Arrival_Event"] for r in result["releases"]]
                assert release_steps == sorted(set(release_steps)) and release_steps[-1] == 160
                assert all(r["Releases"] == 1 for r in result["releases"])
            else:
                assert [(r["Arrival_Event"], r["Releases"]) for r in result["releases"]] == [
                    (i, 1) for i in range(10, 161, 10)
                ]
            for k, v in result["stability"].items():
                assert abs(sum(r[k] for r in result["releases"]) - v) < 1e-7
        times = [r["Time"] for r in changed["releases"]]
        if not conditional:
            assert times == [r["Time"] for r in orig["releases"]]
        for r, (_, reference_jid, _, _, _) in zip(changed["audits"], reference_events):
            next_t = times[bisect_right(times, r["Time"])]
            job_id = r["Job_ID"]
            c = changed["finishes"].get(job_id)
            old_c = orig["finishes"].get(job_id)
            r.update(
                Next_Reschedule_Time=next_t, Wait_To_Next_Reschedule=next_t - r["Time"],
                Finished_Before_Next_Reschedule=c is not None and not r["Already_Complete"] and c <= next_t,
                Final_Completion=c, Final_Tardiness=None if c is None else max(0.0, c - r["New_Due"]),
                Reference_Job_ID=reference_jid, Target_Replaced=r["Applied"] and job_id != reference_jid,
                Original_Plan_Newly_Tardy=old_c is not None and r["New_Due"] < old_c <= r["Old_Due"],
            )
        write_csv(args.output_dir / f"{scenario}_change_events.csv", changed["audits"])
        summaries.extend([summarize(scenario, args.seed, orig, None), summarize(scenario, args.seed, orig, changed)])
        for row, audits in zip(summaries[-2:], ([], changed["audits"])):
            row.update(
                Target_Replacements=sum(r["Target_Replaced"] for r in audits),
                Original_Plan_Newly_Tardy=sum(r["Original_Plan_Newly_Tardy"] for r in audits),
                Due_Events=len(audits), No_Candidate=sum(not r["Applied"] for r in audits),
                Applied_Advance=sum(r["Applied"] and r["Direction"] == "advance" for r in audits),
                Applied_Delay=sum(r["Applied"] and r["Direction"] == "delay" for r in audits),
            )
        for row, result in zip(summaries[-2:], (orig, changed)):
            release_log.extend(dict(Scenario=scenario, Mode=row["Mode"], **r) for r in result["releases"])
            if args.event_trace:
                write_csv(args.output_dir / f"{scenario}_{row['Mode']}_trace.csv", result["trace"])
            print(f"[RESULT] {scenario} {row['Mode']} MK={row['Makespan']:.2f} "
                  f"TD={row['Tardiness']:.2f} SC={row['SC']:.2f} "
                  f"AlreadyComplete={row['Already_Complete']}", flush=True)
        write_csv(args.output_dir / "summary.csv", summaries)
        write_csv(args.output_dir / "reschedule_events.csv", release_log)

    if args.reference_results:
        lo, hi = args.normal_due_range
        reference_rows = [r for r in read_csv(args.reference_results) if int(r["Seed"]) == args.seed]
        assert {(r["Scenario"], r["Mode"]) for r in reference_rows} == {
            (r["Scenario"], r["Mode"]) for r in summaries
        } and len(reference_rows) == len(summaries)
        compact = []
        for due_range, source in (("8-12", reference_rows), (f"{lo:g}-{hi:g}", summaries)):
            for r in source:
                compact.append(dict(
                    Scenario=r["Scenario"], Seed=r["Seed"], Normal_Due_K=due_range, Mode=r["Mode"],
                    MK=round(float(r["Makespan"]), 2), TD=round(float(r["Tardiness"]), 2),
                    SC=round(float(r["SC"]), 2), Already_Complete=r["Already_Complete"],
                    TD_Delta=round(float(r["Final_TD_Delta_vs_No_Change"]), 2),
                    Fixed_Plan_TD_Delta=round(float(r["Mechanical_Due_Date_TD_Delta"]), 2),
                    Target_Replacements=r.get("Target_Replacements"),
                    Original_Plan_Newly_Tardy=r.get("Original_Plan_Newly_Tardy"),
                ))
        write_csv(args.output_dir / "comparison.csv", compact)


if __name__ == "__main__":
    main()
