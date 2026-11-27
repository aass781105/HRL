"""Replay the first PPO opportunity after harmful Greedy decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path

import compare_hl_due_date_smoke as comparison
from evaluate_due_date_action_probe import verify_prefix


CASE_IMPROVEMENT = 0.03
MIN_GREEDY_WIP_DAMAGE = 100.0
LOOKAHEAD = 3
MAX_CASES_PER_SCENARIO = 3
ACTION_ORDER = ("HOLD", "PPO", "Greedy")
TRACE_COLUMNS = {"PPO_Allowed", "Greedy_Allowed", "Terminal", "WIP_Greedy_TD_Delta"}
_OLD_MODEL = None


@dataclass(frozen=True)
class Probe:
    scenario: str
    seed: int
    greedy_event: int
    target_event: int
    damage: float


def case_trace(source, scenario, seed):
    return comparison.read_csv(source / f"{scenario}_seed{seed}_hrl_trace.csv")


def candidates_for_trace(scenario, seed, trace):
    if not trace or not TRACE_COLUMNS <= trace[0].keys():
        raise ValueError(f"Missing diagnostic trace columns: {scenario} seed {seed}")
    count = 0
    available = []
    for index, row in enumerate(trace):
        if (row["Action"] != "Greedy" or not row["WIP_Greedy_TD_Delta"]
                or row["Terminal"] == "True" or int(row["Releases"]) == 0):
            continue
        damage = float(row["WIP_Greedy_TD_Delta"])
        if not isfinite(damage) or damage < MIN_GREEDY_WIP_DAMAGE:
            continue
        count += 1
        decisions = 0
        for target in trace[index + 1:]:
            # A later due-date change can itself create the need to reschedule.
            if target["Due_Event_IDs"] or target["Terminal"] == "True":
                break
            if target["Actor_Decision"] != "True":
                continue
            decisions += 1
            if target["PPO_Allowed"] == "True":
                available.append(Probe(scenario, seed, int(row["Event"]), int(target["Event"]), damage))
                break
            if decisions == LOOKAHEAD:
                break
    return count, available


def select_probes(source, baseline):
    selected, coverage = [], []
    for scenario in comparison.SCENARIOS:
        cases = []
        count = eligible = 0
        for (case_scenario, seed) in sorted(baseline):
            if case_scenario != scenario:
                continue
            events, candidates = candidates_for_trace(scenario, seed, case_trace(source, scenario, seed))
            count += events
            eligible += len(candidates)
            if candidates:
                cases.append(min(candidates, key=lambda p: (-p.damage, p.greedy_event)))
        strongest = sorted(cases, key=lambda p: (-p.damage, p.seed))[:MAX_CASES_PER_SCENARIO]
        selected.extend(strongest)
        coverage.append(dict(Scenario=scenario, Harmful_Greedy=count, PPO_Eligible_Opportunities=eligible,
                             Eligible_Seeds=len(cases), Selected_Probes=len(strongest)))
    return selected, coverage


def initialize_worker(config, device, weights, old_weights):
    global _OLD_MODEL
    comparison.initialize_worker(config, device, weights, True)
    api, _, actual_device = comparison._WORKER
    _OLD_MODEL = comparison.make_model(api, old_weights, actual_device)


def material_reduction(baseline, alternative):
    return alternative <= baseline * (1.0 - CASE_IMPROVEMENT)


def run_probe(probe, source, original_result):
    original = case_trace(source, probe.scenario, probe.seed)
    target_idx = probe.target_event - 1
    target = original[target_idx]
    native = target["Action"]
    if (int(target["Event"]) != probe.target_event or target["Requested_Action"] != native
            or native not in ACTION_ORDER):
        raise ValueError("Unexpected or forced native action at probe event")
    schedule = comparison.read_reference_schedule(source, probe.scenario, probe.seed, "hrl")
    branch_results = {native: original_result}
    context = {}
    for forced in ACTION_ORDER:
        if forced == native or (forced == "Greedy" and target["Greedy_Allowed"] != "True"):
            continue
        seen = 0
        applied = False

        def override(env, info, names, choice):
            nonlocal seen, applied
            seen += 1
            if seen != probe.target_event:
                return choice
            if names[choice] != native or float(env.t_now) != float(target["Time"]):
                raise RuntimeError("Native state did not reproduce at the intervention event")
            forced_id = names.index(forced)
            if not info["action_mask"][forced_id]:
                raise RuntimeError(f"Expected legal action was masked: {forced}")
            if not context:
                api, _, device = comparison._WORKER
                from model.hl_gate_state import HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY

                torch = api["torch"]
                obs = torch.as_tensor(env._observe(), device=device).unsqueeze(0)
                logits, _ = _OLD_MODEL(obs)
                old = api["mask_hl_action_logits"](logits, info["action_mask"]).argmax().item()
                stats = env.orch.get_wip_job_stats(env.t_now)
                planned = float(stats["wip_job_planned_td"])
                bound = float(stats[HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY])
                context.update(Old_Action_On_New_State=names[old], WIP_Planned_TD=planned,
                               WIP_Optimistic_TD=bound, WIP_TD_Gap=max(0.0, planned - bound))
            applied = True
            return forced_id

        result, trace, _, timeline = comparison.run_case(
            *comparison._WORKER, probe.scenario, probe.seed, "hrl", action_override=override,
        )
        if (not applied or timeline != schedule or len(trace) <= target_idx
                or trace[target_idx]["Requested_Action"] != forced or trace[target_idx]["Action"] != forced):
            raise RuntimeError(f"Could not verify intervention {forced} or external event timeline")
        verify_prefix(trace, original, target_idx)
        branch_results[forced] = result

    native_obj = float(original_result["OBJ"])
    ppo_obj = float(branch_results["PPO"]["OBJ"])
    if native_obj <= 0 or any(not isfinite(float(r["OBJ"])) for r in branch_results.values()):
        raise ValueError("Invalid final objective in intervention comparison")
    alternative = min((a for a in branch_results if a != "PPO"), key=lambda a: float(branch_results[a]["OBJ"]))
    other_obj = float(branch_results[alternative]["OBJ"])
    gain = (native_obj - ppo_obj) / native_obj
    overuse = (ppo_obj - other_obj) / native_obj if native == "PPO" else 0.0
    return dict(
        Scenario=probe.scenario, Seed=probe.seed, Greedy_Event=probe.greedy_event,
        Decision_Event=probe.target_event, Event_Delay=probe.target_event - probe.greedy_event,
        Greedy_Existing_WIP_TD_Increase=probe.damage, Native_Action=native,
        **context, Best_Non_PPO=alternative, Best_Non_PPO_OBJ=other_obj,
        Native_OBJ=native_obj, PPO_OBJ=ppo_obj, Forced_PPO_Improvement_Pct=100 * gain,
        Material_Missed_PPO=native != "PPO" and material_reduction(native_obj, ppo_obj),
        Material_Unnecessary_PPO=native == "PPO" and material_reduction(native_obj, other_obj),
        Unnecessary_PPO_Improvement_Pct=100 * overuse,
        **{f"Final_{a}_{m}": branch_results[a][m] if a in branch_results else ""
           for a in ACTION_ORDER for m in ("MK", "TD", "SC", "OBJ")},
    )


def decision_for(rows, errors):
    if any(row["Material_Missed_PPO"] for row in rows):
        return "state45", "At least one verified missed PPO intervention improved final case OBJ by 3% or more"
    if errors or len(rows) < 3 or len({row["Scenario"] for row in rows}) < 2:
        return "review", "Replay errors or fewer than three verified probes spanning at least two scenarios"
    if any(row["Material_Unnecessary_PPO"] for row in rows):
        return "review", "No material missed PPO found, but a selected PPO was materially worse than an alternative"
    return "clear", "No verified missed PPO intervention reached 3% in the audited cases"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("config", "weights", "old-weights", "source", "output-dir"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    original = comparison.read_csv(args.source / "comparison.csv")
    cases = {(row["Scenario"], int(row["Seed"])): row for row in original}
    if len(original) != len(cases):
        raise ValueError("Expected exactly one selected-policy result per test case")
    selected, coverage = select_probes(args.source, cases)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    comparison.write_csv(args.output_dir / "coverage.csv", coverage)
    rows, errors = {}, {}
    if selected:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(selected)), mp_context=get_context("spawn"),
            initializer=initialize_worker, initargs=(args.config, args.device, args.weights, args.old_weights),
        ) as pool:
            pending = {pool.submit(run_probe, probe, args.source, cases[probe.scenario, probe.seed]): probe
                       for probe in selected}
            for future in as_completed(pending):
                probe = pending[future]
                try:
                    rows[probe] = future.result()
                    outcome = f"PPO vs native delta={rows[probe]['Forced_PPO_Improvement_Pct']:+.2f}%"
                except Exception as error:
                    errors[probe] = dict(Scenario=probe.scenario, Seed=probe.seed,
                                         Event=probe.target_event, Error=repr(error))
                    outcome = errors[probe]["Error"]
                print(f"{probe.scenario} seed={probe.seed} event={probe.target_event}: {outcome}", flush=True)
    results = [rows[probe] for probe in selected if probe in rows]
    failures = [errors[probe] for probe in selected if probe in errors]
    if results:
        comparison.write_csv(args.output_dir / "probes.csv", results)
    if failures:
        comparison.write_csv(args.output_dir / "replay_errors.csv", failures)
    decision, reason = decision_for(results, failures)
    summary = dict(decision=decision, reason=reason, selected=len(selected), verified=len(results),
                   replay_errors=len(failures), missed=sum(r["Material_Missed_PPO"] for r in results),
                   material_case_threshold_pct=100 * CASE_IMPROVEMENT)
    temporary = args.output_dir / "decision.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(args.output_dir / "decision.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
