"""Replay a due-date checkpoint with one intervention per arrival case."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isclose
from multiprocessing import get_context
from pathlib import Path

import compare_hl_due_date_smoke as comparison


def parse_case(value):
    try:
        scenario, seed, arrival, action = value.split(":")
        seed, arrival = int(seed), int(arrival)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use scenario:seed:arrival:action") from error
    if (scenario not in comparison.SCENARIOS or not 0 <= seed < 2**32 or arrival < 1
            or action not in ("HOLD", "PPO", "Greedy")):
        raise argparse.ArgumentTypeError(f"Invalid case: {value}")
    return scenario, seed, arrival, action


def verify_prefix(actual, original, target):
    numeric = ("Time", "MK", "TD_Before_Action", "TD", "SC", "SC_Added", "OBJ")
    labels = ("Requested_Action", "Action", "Due_Event_IDs", "Due_Job_IDs", "Repaired_Job_IDs")
    for row, reference in zip(actual[:target], original[:target]):
        if (any(not isclose(row[k], float(reference[k]), rel_tol=1e-9, abs_tol=1e-7) for k in numeric)
                or any(row[k] != reference[k] for k in labels)):
            raise RuntimeError(f"Original trajectory did not reproduce at event {row['Event']}")
    for key in ("Time", "TD_Before_Action"):
        if not isclose(actual[target][key], float(original[target][key]), rel_tol=1e-9, abs_tol=1e-7):
            raise RuntimeError(f"Pre-action value {key} diverged")


def run_probe(case, source, output):
    scenario, seed, arrival, action = case
    stem = f"{scenario}_seed{seed}_hrl"
    original = comparison.read_csv(source / f"{stem}_trace.csv")
    target = next(i for i, row in enumerate(original)
                  if row["Is_Arrival"] == "True" and int(row["Arrival_Event"]) == arrival)
    reference_schedule = comparison.read_reference_schedule(source, scenario, seed, "hrl")
    roi = [r for r in comparison.read_csv(source / "comparison.csv")
           if r["Scenario"] == scenario and int(r["Seed"]) == seed]
    old = next(r for r in roi if r["Method"] == "state43")
    conditional = next(r for r in roi if r["Method"] == "conditional")
    native = original[target]["Requested_Action"]
    intervention = {}

    def override(env, info, names, choice):
        if not env._pending_arrival or env.events_done + 1 != arrival:
            return choice
        if intervention or names[choice] != native or action == native:
            raise RuntimeError(f"Unexpected native action or repeated intervention: {case}")
        forced = names.index(action)
        if not info["action_mask"][forced]:
            raise RuntimeError(f"Intervention action is masked: {case}")
        intervention.update(Buffer_Jobs=len(env.orch.buffer),
                            Before_MK=env._current_plan_makespan(),
                            Before_TD=env.orch.get_total_tardiness_estimate(env.all_job_due_dates),
                            Before_SC=env.release_stability_cost_total)
        return forced

    result, trace, audits, schedule = comparison.run_case(
        *comparison._WORKER, scenario, seed, "hrl", action_override=override,
    )
    if schedule != reference_schedule or not intervention:
        raise RuntimeError(f"External event timeline changed or intervention was missed: {case}")
    if trace[target]["Requested_Action"] != action or trace[target]["Action"] != action:
        raise RuntimeError(f"Intervention did not execute: {case}")
    verify_prefix(trace, original, target)
    stem = f"{scenario}_seed{seed}_arrival{arrival}_{action.lower()}"
    comparison.write_csv(output / f"{stem}_trace.csv", trace)
    comparison.write_csv(output / f"{stem}_due_events.csv", audits)

    baseline_event = original[target]
    probe_event = trace[target]
    row = dict(Scenario=scenario, Seed=seed, Arrival=arrival, Mixed_Event=probe_event["Event"],
               Native=native, Forced=action, **intervention)
    for metric in ("MK", "TD", "SC_Added", "OBJ"):
        value = float(baseline_event[metric])
        row.update({f"Event_Native_{metric}": value, f"Event_Probe_{metric}": probe_event[metric],
                    f"Event_Delta_{metric}": probe_event[metric] - value})
    for metric in ("MK", "TD", "SC", "OBJ"):
        value = float(old[metric])
        ref = float(conditional[metric])
        row.update({f"Final_Native_{metric}": value, f"Final_Probe_{metric}": result[metric],
                    f"Final_Delta_{metric}": result[metric] - value, f"Final_Conditional_{metric}": ref,
                    f"Final_Delta_vs_Conditional_{metric}": result[metric] - ref})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True,
                        help="State43 test directory containing native traces and comparison.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", type=parse_case, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("Use positive workers and unique cases")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    init = (args.config, args.device, args.weights, True)
    results = {}
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(args.cases)), mp_context=get_context("spawn"),
        initializer=comparison.initialize_worker, initargs=init,
    ) as pool:
        pending = {pool.submit(run_probe, case, args.source, args.output_dir): case for case in args.cases}
        for future in as_completed(pending):
            row = results[pending[future]] = future.result()
            print(f"[{len(results)}/{len(args.cases)}] {row['Scenario']} seed={row['Seed']} "
                  f"arrival={row['Arrival']} {row['Native']}->{row['Forced']} "
                  f"event dOBJ={row['Event_Delta_OBJ']:+.2f}, final dOBJ={row['Final_Delta_OBJ']:+.2f}", flush=True)
    comparison.write_csv(args.output_dir / "comparison.csv", [results[case] for case in args.cases])


if __name__ == "__main__":
    main()
