"""One-event interventions through unchanged HRL_MAIN; original continuation policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv, sha256,
    unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure

SOURCE = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019"
OUTPUT = ROOT / "analysis_results/s32_cf2_20261019"
CONFIG = ROOT / "yaml_config/HLPPO_mch2_u300_n15_g1_noapp.yml"
CASES = {
    "b3e85": ("baseline", 3, 85),
    "u2e63": ("urgent", 2, 63),
    "u4e138": ("urgent", 4, 138),
    "m1e140": ("burst_cluster", 1, 140),
    "m2e144": ("burst_cluster", 2, 144),
    "m3e133": ("burst_cluster", 3, 133),
}
ACTIONS = {"HOLD": 0, "PPO": 1, "Greedy": 2}
_hrl = _configs = _base = None


def normalized(value):
    if isinstance(value, dict):
        return {str(k): normalized(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalized(v) for v in value]
    if hasattr(value, "tolist"):
        return normalized(value.tolist())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported snapshot value: {type(value)}")


def digest(value):
    return hashlib.sha256(json.dumps(normalized(value), sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def job_snapshot(job):
    return {"id": int(job.job_id), "meta": normalized(job.meta),
            "ops": [normalized(vars(op)) for op in job.operations]}


def finishes(orch):
    result = dict(orch._job_history_finishes)
    for row in list(orch._global_rows) + list(orch._last_full_rows):
        jid = int(row["job"])
        result[jid] = max(result.get(jid, 0.), float(row["end"]))
    return result


def td_by_job(finish, jobs):
    return {jid: max(0., end - float(jobs[jid]["due_date"])) for jid, end in finish.items()}


def compare_steps(actual, expected, stop):
    """Every native field except measured solver runtime must reproduce."""
    if len(actual) != 160 or len(expected) != 160:
        raise ValueError("Expected complete 160-event logs")
    for a, b in zip(actual[:stop], expected[:stop]):
        for key in a:
            if key == "Solve_Time_Sec":
                continue
            if a[key] != b[key]:
                raise ValueError(f"Replay mismatch event {a['Event_ID']} field {key}: {a[key]} != {b[key]}")


def final_metrics(mk, stats):
    asd = float(stats["abs_start_time_deviation"])
    flip, mch = int(stats["pair_flip_count"]), int(stats["machine_change_count"])
    td = float(stats["total_tardiness"])
    sc = .001 * asd + .1 * flip + 2 * mch
    obj = .25 * (float(mk) + td) + .5 * sc
    check_close(obj, stats["objective"], "Native OBJ")
    return {"MK": float(mk), "TD": td, "ASD": asd, "Flip": flip, "MCh": mch,
            "SC": sc, "OBJ": obj}


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_branch(case, action, values, source, reference, expected, native_action):
    import numpy as np
    import torch

    scenario, seed, target = CASES[case]
    run_root = configure(_configs, _base, values, scenario, f"{case}_{action}", seed, OUTPUT)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    _configs.plot_run_name = f"{case}_{action}"
    _configs.fast_mode = True
    world_original = _hrl.create_dynamic_world
    state_original = _hrl.calculate_hl_gate_state
    mask_original = _hrl.mask_hl_action_logits
    release_original = _hrl.release_with_lower_method
    tick_original = _hrl.GlobalTimelineOrchestrator.tick_without_release
    captured = {"event": 0, "interventions": 0}
    source_jobs = read_csv(unique_file(source["Output_Dir"], "_env_jobs.csv"))
    jobs = {int(j["job_id"]): j for j in source_jobs}
    before = after = None
    detailed_jobs = []

    def world(*args, **kwargs):
        result = world_original(*args, **kwargs)
        captured["orch"] = result[2]
        return result

    def state(*args, **kwargs):
        observation = state_original(*args, **kwargs)
        captured["observation"] = observation.copy()
        captured["time"] = float(args[2])
        return observation

    def mask(logits, available):
        nonlocal before
        masked = mask_original(logits, available)
        captured["event"] += 1
        event = captured["event"]
        if event != target:
            return masked
        orch = captured["orch"]
        probabilities = torch.softmax(masked, -1).detach().cpu().tolist()[0]
        original_action = int(torch.argmax(masked, dim=1).item())
        if original_action != native_action:
            raise ValueError("Original checkpoint action differs before intervention")
        if not bool(available[ACTIONS[action]]):
            raise ValueError("Intervention action is unavailable")
        snapshot = {
            "time": captured["time"], "observation": captured["observation"],
            "mft": orch.machine_free_time, "orch_time": orch.t,
            "global_rows": orch._global_rows, "last_rows": orch._last_full_rows,
            "history_finishes": orch._job_history_finishes,
            "buffer": [job_snapshot(j) for j in orch.buffer],
            "scheduled_jobs": [job_snapshot(j) for j in orch._last_jobs_snapshot],
            "release_count": orch._release_count,
            "generator_rng": orch.generator.rng.bit_generator.state,
            "generator_next_id": orch.generator._next_id,
            "numpy_rng": np.random.get_state(), "random_rng": random.getstate(),
            "torch_rng": torch.get_rng_state().tolist(),
        }
        before_finish = finishes(orch)
        before = {"Time": captured["time"], "Snapshot_SHA256": digest(snapshot),
                  "Original_Action": original_action, "Policy_Probabilities": probabilities,
                  "Buffer_IDs": [int(j.job_id) for j in orch.buffer],
                  "Finish": before_finish, "TD_By_Job": td_by_job(before_finish, jobs),
                  "Rows": copy.deepcopy(orch._last_full_rows),
                  "Global_Rows": copy.deepcopy(orch._global_rows),
                  "Snapshot": normalized(snapshot)}
        if ACTIONS[action] == original_action:
            return masked
        captured["interventions"] += 1
        result = torch.full_like(masked, -1e9)
        result[:, ACTIONS[action]] = 0.
        return result

    def capture_after(orch, released_ids):
        nonlocal after
        after_finish = finishes(orch)
        after_td = td_by_job(after_finish, jobs)
        old = before["TD_By_Job"]
        after = {"Finish": after_finish, "TD_By_Job": after_td,
                 "Released_IDs": [int(j) for j in released_ids],
                 "Rows": copy.deepcopy(orch._last_full_rows),
                 "Old_Job_TD_Change": sum(after_td[j] - td for j, td in old.items()),
                 "Released_Job_TD": sum(after_td[int(j)] for j in released_ids),
                 "Old_Jobs_TD_Worsened": sum(after_td[j] > td + 1e-6 for j, td in old.items()),
                 "Old_Jobs_TD_Improved": sum(after_td[j] < td - 1e-6 for j, td in old.items()),
                 "Buffer_After": len(orch.buffer)}
        for jid in sorted(set(old) | set(after_td)):
            detailed_jobs.append({"Case": case, "Action": action, "Job_ID": jid,
                                  "Already_Scheduled": int(jid in old),
                                  "Released_At_Target": int(jid in released_ids),
                                  "Due": float(jobs[jid]["due_date"]),
                                  "Finish_Before": before["Finish"].get(jid, ""),
                                  "Finish_After": after_finish.get(jid, ""),
                                  "TD_Before": old.get(jid, 0.), "TD_After": after_td.get(jid, 0.),
                                  "TD_Change": after_td.get(jid, 0.) - old.get(jid, 0.)})

    def release(orch, t, *args, **kwargs):
        result = release_original(orch, t, *args, **kwargs)
        if captured["event"] == target:
            capture_after(orch, result["released_job_ids"])
        return result

    def tick(orch, t):
        result = tick_original(orch, t)
        if captured["event"] == target:
            capture_after(orch, [])
        return result

    console = OUTPUT / "console" / f"{case}_{action}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         patch.object(_hrl, "create_dynamic_world", world), \
         patch.object(_hrl, "calculate_hl_gate_state", state), \
         patch.object(_hrl, "mask_hl_action_logits", mask), \
         patch.object(_hrl, "release_with_lower_method", release), \
         patch.object(_hrl.GlobalTimelineOrchestrator, "tick_without_release", tick):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed)
    if captured["event"] != 160 or before is None or after is None:
        raise ValueError("Missing intervention boundary")
    prefix = OUTPUT / "boundaries" / f"{case}_{action}.json"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.write_text(json.dumps(normalized({"Before": before, "After": after,
                      "Final_Finish": finishes(captured["orch"]), "Stats": stats}), indent=2), encoding="utf-8")
    if captured["interventions"] != int(ACTIONS[action] != native_action):
        raise ValueError("Expected exactly one changed decision, or unchanged native replay")
    return finalize_branch(case, action, source, reference, expected, native_action, mk, stats,
                           before, after, finishes(captured["orch"]))


def finalize_branch(case, action, source, reference, expected, native_action, mk, stats, before, after, final_finish):
    scenario, seed, target = CASES[case]
    jobs = {int(j["job_id"]): j for j in read_csv(unique_file(source["Output_Dir"], "_env_jobs.csv"))}
    output = Path(stats["output_dir"])
    steps, counts, _, _ = inspect_run(output, 160, "intervention")
    compare_steps(steps, expected, 160 if ACTIONS[action] == native_action else target - 1)
    if int(steps[target - 1]["Action_Executed"]) != ACTIONS[action]:
        raise ValueError("Requested intervention was not executed")
    if sha256(unique_file(output, "_env_jobs.csv")) != source["Environment_SHA256"]:
        raise ValueError("Counterfactual changed exogenous arrivals/jobs")
    metrics = final_metrics(mk, stats)
    if ACTIONS[action] == native_action:
        for key, source_key in (("MK", "Makespan"), ("TD", "Tardiness"), ("ASD", "Abs_Start_Time_Deviation"),
                                ("Flip", "Pair_Flip_Count"), ("MCh", "Machine_Change_Count"), ("SC", "Stability_Cost"), ("OBJ", "OBJ")):
            check_close(metrics[key], source[source_key], f"Native replay {key}")
    if set(final_finish) != set(jobs):
        raise ValueError(f"Final job completion scope mismatch: missing={set(jobs)-set(final_finish)}, extra={set(final_finish)-set(jobs)}")
    final_td = td_by_job(final_finish, jobs)
    check_close(sum(final_td.values()), metrics["TD"], "Per-job final TD")
    check_close(after["Old_Job_TD_Change"] + after["Released_Job_TD"],
                float(steps[target - 1]["TD_After"]) - float(steps[target - 1]["TD_Before"]),
                "Immediate TD decomposition")
    write_csv(OUTPUT / "jobs" / f"{case}_{action}_immediate.csv", [
        {"Job_ID": jid, "Already_Scheduled": int(jid in before["Finish"]),
         "Released_At_Target": int(jid in after["Released_IDs"]),
         "Due": float(jobs[jid]["due_date"]), "Finish_Before": before["Finish"].get(jid, ""),
         "Finish_After": after["Finish"].get(jid, ""),
         "TD_Before": before["TD_By_Job"].get(jid, 0.), "TD_After": after["TD_By_Job"].get(jid, 0.),
         "TD_Change": after["TD_By_Job"].get(jid, 0.) - before["TD_By_Job"].get(jid, 0.)}
        for jid in sorted(set(before["Finish"]) | set(after["Finish"]))])
    write_csv(OUTPUT / "jobs" / f"{case}_{action}_final.csv", [
        {"Job_ID": jid, "Arrival_Event": int(jobs[jid]["event_id"]), "Phase": jobs[jid]["phase"],
         "Due": float(jobs[jid]["due_date"]), "Finish": final_finish[jid], "TD": final_td[jid],
         "Scheduled_Before_Target": int(jid in before["Finish"]),
         "Released_At_Target": int(jid in after["Released_IDs"])} for jid in sorted(jobs)])
    target_row = steps[target - 1]
    subsequent = [r for r in steps[target:] if int(r["Action_Requested"]) != int(expected[int(r["Event_ID"]) - 1]["Action_Requested"])]
    return {
        "Case": case, "Scenario": scenario, "Seed": seed, "Event": target,
        "Action": action, "Native_Action": next(k for k, v in ACTIONS.items() if v == native_action),
        **metrics, "Delta_OBJ_vs_Native": metrics["OBJ"] - float(source["OBJ"]),
        "Slack_OBJ": float(reference["OBJ"]), "OBJ_Gap_vs_Slack": metrics["OBJ"] - float(reference["OBJ"]),
        "Immediate_MK": float(target_row["Makespan"]), "Immediate_TD": float(target_row["TD_After"]),
        "Immediate_SC": float(target_row["Stability_Cost"]),
        **{key: after[key] for key in ("Old_Job_TD_Change", "Released_Job_TD", "Old_Jobs_TD_Worsened", "Old_Jobs_TD_Improved", "Buffer_After")},
        "Released_Count": len(after["Released_IDs"]),
        "HOLD_Count": counts["HOLD"], "PPO_Count": counts["PPO"], "Greedy_Count": counts["Greedy"],
        "Changed_Subsequent_Decisions": len(subsequent),
        "First_Changed_Subsequent_Event": subsequent[0]["Event_ID"] if subsequent else "",
        "Preaction_SHA256": before["Snapshot_SHA256"], "Environment_SHA256": source["Environment_SHA256"],
        "Prefix_Verified_Events": target - 1, "Native_Full_Replay_Verified": int(ACTIONS[action] == native_action),
        "Output_Dir": str(output), "Elapsed_Sec": stats["elapsed_time_sec"],
    }


def run_case(case, values, all_results, resume):
    scenario, seed, event = CASES[case]
    source = next(r for r in all_results if (r["Scenario"], int(r["Seed"]), r["Method_Key"]) == (scenario, seed, "state32"))
    reference = next(r for r in all_results if (r["Scenario"], int(r["Seed"]), r["Method_Key"]) == (scenario, seed, "slack0"))
    expected, _, _, _ = inspect_run(source["Output_Dir"], 160, "state32")
    native_action = int(expected[event - 1]["Action_Requested"])
    order = sorted(ACTIONS, key=lambda name: ACTIONS[name] != native_action)
    rows = []
    for action in order:
        cache = OUTPUT / "completed" / f"{case}_{action}.json"
        boundary = OUTPUT / "boundaries" / f"{case}_{action}.json"
        if resume and cache.exists():
            row = json.loads(cache.read_text(encoding="utf-8"))
            steps, _, _, _ = inspect_run(row["Output_Dir"], 160, "intervention")
            compare_steps(steps, expected, 160 if ACTIONS[action] == native_action else event - 1)
        elif resume and boundary.exists() and ACTIONS[action] == native_action:
            saved = json.loads(boundary.read_text(encoding="utf-8"))
            before, after = saved["Before"], saved["After"]
            if digest(before["Snapshot"]) != before["Snapshot_SHA256"]:
                raise ValueError("Saved boundary is corrupt")
            for item in (before, after):
                for key in ("Finish", "TD_By_Job"):
                    item[key] = {int(k): v for k, v in item[key].items()}
            final_finish = {int(k): v for k, v in saved["Final_Finish"].items()}
            stats = saved["Stats"]
            replay_steps, _, _, _ = inspect_run(stats["output_dir"], 160, "intervention")
            row = finalize_branch(case, action, source, reference, expected, native_action,
                                  float(replay_steps[-1]["Makespan"]), stats, before, after, final_finish)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(row, indent=2), encoding="utf-8")
        else:
            print(f"[START] {case} {action}", flush=True)
            try:
                row = run_branch(case, action, values, source, reference, expected, native_action)
            except Exception:
                error = traceback.format_exc()
                (OUTPUT / f"failure_{case}_{action}.txt").write_text(error, encoding="utf-8")
                print(error, flush=True)
                raise
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(row, indent=2), encoding="utf-8")
        rows.append(row)
        if len({r["Preaction_SHA256"] for r in rows}) != 1:
            raise ValueError(f"Branches do not share the exact pre-action state: {case}")
        print(f"[DONE] {case} {action} MK={row['MK']:.2f} TD={row['TD']:.2f} "
              f"SC={row['SC']:.2f} OBJ={row['OBJ']:.2f} delta={row['Delta_OBJ_vs_Native']:+.2f}", flush=True)
    write_csv(OUTPUT / "cases" / f"{case}.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--repair-analysis-only", action="store_true")
    args = parser.parse_args()
    import yaml
    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    original = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    if values != original["config_snapshot"]:
        raise ValueError("YAML changed since the source evaluation")
    files = [ROOT / name for name in CORE_FILES] + [CONFIG, ROOT / values["hl_ppo_model_path"],
             ROOT / values["ll_ppo_model_path"], SOURCE / "all_seed_results.csv", Path(__file__)]
    inputs = {str(path): sha256(path) for path in files}
    for name in CORE_FILES:
        if sha256(ROOT / name) != original["inputs_sha256"][name]:
            raise ValueError(f"Core changed since evaluation: {name}")
    results = read_csv(SOURCE / "all_seed_results.csv")
    manifest = {"cases": CASES, "inputs_sha256": inputs,
                "protocol": "One forced action at target only, native policy thereafter; original replay first; CPU; relocation50x50; no plots; cached Slack"}
    if args.preflight:
        print("Verified source configuration, core code, and inputs. Ready for 18 branches.")
        return
    path = OUTPUT / "manifest.json"
    if args.resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["inputs_sha256"] != inputs:
            changed = {name for name in inputs if previous["inputs_sha256"].get(name) != inputs[name]}
            if not args.repair_analysis_only or changed != {str(Path(__file__))}:
                raise ValueError("Inputs changed; cannot resume")
            previous.setdefault("analysis_script_revisions", []).append(previous["inputs_sha256"][str(Path(__file__))])
            previous["inputs_sha256"] = inputs
            path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    else:
        OUTPUT.mkdir(exist_ok=False)
        path.write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as executor:
        futures = {executor.submit(run_case, case, values, results, args.resume): case for case in args.cases}
        try:
            for future in as_completed(futures):
                rows.extend(future.result())
                write_csv(OUTPUT / "all_branch_results.csv", sorted(rows, key=lambda r: (r["Case"], r["Action"])))
                print(f"[PROGRESS] {len(rows)}/{len(args.cases) * 3} validated branches", flush=True)
        except Exception:
            for future in futures:
                future.cancel()
            # Stop only this executor's helpers, rather than running queued cases after a failed audit.
            for process in executor._processes.values():
                process.terminate()
            raise
    if any(sha256(Path(path)) != value for path, value in inputs.items()):
        raise ValueError("Protected inputs changed during evaluation")
    print(f"[COMPLETE] {len(rows)} branches; exact-prefix and environment checks passed. {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
