"""Audit State45 on the same event anchors as the previous State44 Greedy probes."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))

import compare_hl_due_date_smoke as sim
from evaluate_due_date_action_probe import verify_prefix

HANDOFF = HERE.parent / "HLPPO-State44-L098-Handoff-20261126"
OLD = HANDOFF / "test_8to12_best_val_20261126_111830"
NEW = HERE / "last"
CONFIG = ROOT / "yaml_config/HLPPO_DueChange_8to12_State45_g1_l098.yml"
WEIGHTS = ROOT / "trained_weights/high_level/HLPPO_DueChange_8to12_State45_g1_l098_last.pth"


def event_key(row):
    return float(row["Time"]), row["Is_Arrival"], int(row["Arrival_Event"]), row["Due_Event_IDs"]


def load_trace(folder, scenario, seed):
    return sim.read_csv(folder / f"{scenario}_seed{seed}_hrl_trace.csv")


def ppo_rows(trace):
    return [r for r in trace if r["Actor_Decision"] == "True" and r["Action"] == r["Requested_Action"] == "PPO"
            and r["Terminal"] == "False"]


def at_or_blank(row, name):
    return row[name] if row is not None else ""


def run_branch(task):
    scenario, seed, index, forced, branch_type, native_result = task
    original = load_trace(NEW, scenario, seed)
    target = original[index]
    if target["Action"] == forced or target["Terminal"] == "True" or target["Requested_Action"] != target["Action"]:
        raise RuntimeError(f"Invalid intervention target: {task[:5]}")
    expected_timeline = sim.read_reference_schedule(NEW, scenario, seed, "hrl")
    count = 0
    changed = False
    context = {}

    def override(env, info, names, choice):
        nonlocal count, changed
        count += 1
        if count != index + 1:
            return choice
        if names[choice] != target["Action"] or float(env.t_now) != float(target["Time"]):
            raise RuntimeError("Native decision did not reproduce")
        action = names.index(forced)
        if not info["action_mask"][action]:
            raise RuntimeError(f"Masked action: {forced}")
        from model.hl_gate_state import HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY

        stats = env.orch.get_wip_job_stats(env.t_now)
        context.update(WIP_Planned_TD=stats["wip_job_planned_td"],
                       WIP_TD_Gap=max(0.0, stats["wip_job_planned_td"] - stats[HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY]))
        changed = True
        return action

    result, trace, _, timeline = sim.run_case(*sim._WORKER, scenario, seed, "hrl", action_override=override)
    if not changed or timeline != expected_timeline or trace[index]["Requested_Action"] != forced or trace[index]["Action"] != forced:
        raise RuntimeError(f"Intervention or timeline changed: {task[:5]}")
    verify_prefix(trace, original, index)
    native_obj = float(native_result["OBJ"])
    return dict(
        Scenario=scenario, Seed=seed, Event=target["Event"], Time=target["Time"], Branch=branch_type,
        Native_Action=target["Action"], Forced_Action=forced, **context,
        TD_Before=float(target["TD_Before_Action"]), Native_TD_After=float(target["TD"]), Forced_TD_After=trace[index]["TD"],
        Native_SC_Added=float(target["SC_Added"]), Forced_SC_Added=trace[index]["SC_Added"],
        **{f"Native_Final_{k}": float(native_result[k]) for k in ("MK", "TD", "SC", "OBJ")},
        **{f"Forced_Final_{k}": result[k] for k in ("MK", "TD", "SC", "OBJ")},
        Forced_Minus_Native_OBJ=result["OBJ"] - native_obj,
        Forced_OBJ_Improvement_Pct=100 * (native_obj - result["OBJ"]) / native_obj,
    )


def main():
    output = HERE / "greedy_recovery_audit"
    output.mkdir(exist_ok=False)
    probes = sim.read_csv(HANDOFF / "greedy_diagnosis_20261126_112403/probes.csv")
    native_results = {(r["Scenario"], int(r["Seed"])): r for r in sim.read_csv(NEW / "comparison.csv")}
    summaries, windows, tasks = [], [], []
    for p in probes:
        scenario, seed = p["Scenario"], int(p["Seed"])
        old, new = (load_trace(folder, scenario, seed) for folder in (OLD, NEW))
        if list(map(event_key, old)) != list(map(event_key, new)):
            raise RuntimeError(f"Event mismatch: {scenario}/{seed}")
        if sim.read_reference_schedule(OLD, scenario, seed, "hrl") != sim.read_reference_schedule(NEW, scenario, seed, "hrl"):
            raise RuntimeError(f"External schedule mismatch: {scenario}/{seed}")
        g, d = int(p["Greedy_Event"]), int(p["Decision_Event"])
        native = native_results[scenario, seed]
        row = dict(p, State45_Anchor_Action=new[g-1]["Action"], State45_Decision_Action=new[d-1]["Action"],
                   State45_Greedy_Existing_WIP_TD_Increase=new[g-1]["WIP_Greedy_TD_Delta"],
                   State45_Final_OBJ=native["OBJ"], State45_Minus_State44_OBJ=float(native["OBJ"]) - float(p["Native_OBJ"]))
        end = d + 5
        for label, trace in (("State44", old), ("State45", new)):
            ppo = ppo_rows(trace)
            before = next((r for r in reversed(ppo) if int(r["Event"]) < g), None)
            after = next((r for r in ppo if int(r["Event"]) > g), None)
            pos = int(after["Event"]) if after is not None else None
            end = max(end, pos or d)
            row.update({
                f"{label}_Last_PPO_Before_Anchor": at_or_blank(before, "Event"),
                f"{label}_Next_PPO_Event": at_or_blank(after, "Event"),
                f"{label}_Time_To_Next_PPO": float(after["Time"]) - float(trace[g-1]["Time"]) if after else "",
                f"{label}_Due_Events_Before_Or_At_Next_PPO": sum(bool(r["Due_Event_IDs"]) for r in trace[g:pos]) if after else "",
                f"{label}_Next_PPO_TD_Before": at_or_blank(after, "TD_Before_Action"),
                f"{label}_Next_PPO_TD_After": at_or_blank(after, "TD"),
                f"{label}_Next_PPO_SC_Added": at_or_blank(after, "SC_Added"),
            })
            if label == "State45" and pos and float(new[g-1]["WIP_Greedy_TD_Delta"] or 0) >= 100:
                tasks.append((scenario, seed, pos-1, "HOLD", "replace_actual_ppo", native))
        summaries.append(row)
        if new[d-1]["Action"] != "PPO" and new[d-1]["PPO_Allowed"] == "True":
            tasks.append((scenario, seed, d-1, "PPO", "try_earliest_ppo", native))
        for i in range(max(0, g-3), min(len(old), end)):
            for label, trace in (("State44", old), ("State45", new)):
                windows.append(dict(Scenario=scenario, Seed=seed, Checkpoint=label,
                                    Relative_To_Greedy=i+1-g, **trace[i]))
    sim.write_csv(output / "event_comparison.csv", summaries)
    fields = list(dict.fromkeys(k for row in windows for k in row))
    sim.write_csv(output / "event_windows.csv", windows, fields)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn"),
                             initializer=sim.initialize_worker, initargs=(CONFIG, "cuda", WEIGHTS, True)) as pool:
        results = []
        for record in pool.map(run_branch, tasks):
            results.append(record)
            print(f"{len(results)}/{len(tasks)}: {record['Scenario']} seed {record['Seed']} e{record['Event']} "
                  f"{record['Forced_Action']} delta OBJ={record['Forced_Minus_Native_OBJ']:+.2f}", flush=True)
    sim.write_csv(output / "state45_counterfactual.csv", results)


if __name__ == "__main__":
    main()
