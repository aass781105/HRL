"""Run only the new state32 model; reuse all paired historical controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stdout
import copy
from datetime import datetime, timezone
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u300_n15_g1_noapp.yml"
OUTPUT = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019"
PREVIOUS = ROOT / "analysis_results/mix_min1_buf0_3scenarios_5s_20261018"
ORIGINAL = ROOT / "analysis_results/mch2_r3_5s_20261002"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1, 2, 3, 4, 5)
METHODS = {
    "state32": "HRL state32 (new)",
    "previous_min1": "HRL previous min1 (cached)",
    "mch2_300x15": "HRL original mch2 300x15 (cached)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
METRICS = {
    "Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh",
    "Performance_Cost": "P", "Stability_Cost": "SC", "OBJ": "OBJ",
    "OBJ_Stability2": "OBJ_SCx2", "OBJ_Stability3": "OBJ_SCx3",
    "HOLD_Count": "HOLD", "PPO_Count": "PPO", "Greedy_Count": "Greedy",
    "Release_Count": "Releases", "Elapsed_Time_Sec": "Runtime_s",
}
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, result_source):
    mk, td, asd, flip, mch = (float(source[k]) for k in (
        "Makespan", "Tardiness", "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count"))
    performance = .5 * (mk + td)
    stability = .001 * asd + .1 * flip + 2 * mch
    return {
        "Scenario": source["Scenario"], "Method_Key": method, "Method": METHODS[method],
        "Seed": int(source["Seed"]), "Makespan": mk, "Tardiness": td,
        "Abs_Start_Time_Deviation": asd, "Pair_Flip_Count": int(flip), "Machine_Change_Count": int(mch),
        "Performance_Cost": performance, "Stability_Cost": stability,
        "OBJ": .5 * (performance + stability),
        "OBJ_Stability2": .5 * performance + stability,
        "OBJ_Stability3": .5 * performance + 1.5 * stability,
        **{key: int(source[key]) for key in ("HOLD_Count", "PPO_Count", "Greedy_Count", "Release_Count")},
        **{f"Source_{action}_Count": int(source.get(f"Source_{action}_Count", source[f"{action}_Count"]))
           for action in ("HOLD", "PPO", "Greedy")},
        "Action_Count_Definition": "requested_before_terminal_override",
        "Elapsed_Time_Sec": float(source["Elapsed_Time_Sec"]),
        "Output_Dir": source["Output_Dir"], "Environment_SHA256": source["Environment_SHA256"],
        "Checkpoint_Path": source.get("Checkpoint_Path", ""),
        "Result_Source": result_source, "Source_Result_CSV": str(source_csv),
        "Source_Method_Key": source["Method_Key"], "Source_OBJ": float(source["OBJ"]),
        "Selection_Audit_Path": source.get("Selection_Audit_Path", ""),
    }


def load_cached():
    cached = []
    for path, mapping in (
        (PREVIOUS / "all_seed_results.csv", {"hrl_min1": "previous_min1", "slack0": "slack0"}),
        (ORIGINAL / "all_seed_results.csv", {"mch2": "mch2_300x15"}),
    ):
        for source in read_csv(path):
            if source["Method_Key"] in mapping and source["Scenario"] in SCENARIOS and int(source["Seed"]) in SEEDS:
                row = canonical_row(source, mapping[source["Method_Key"]], path, "cached_not_rerun")
                # Older tables counted terminal-forced PPO as an executed action.
                # Read existing STEP logs to report requested choices consistently.
                _, requested, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
                row.update({f"{action}_Count": requested[action] for action in ("HOLD", "PPO", "Greedy")})
                cached.append(row)
    if len(cached) != 45:
        raise ValueError("Expected 45 cached controls; never simulate missing controls")
    return cached


def verify_row(row, hashes):
    key = f"{row['Scenario']}:{row['Seed']}"
    if row["Environment_SHA256"] != hashes[key]:
        raise ValueError(f"Paired instance mismatch: {key}")
    output = Path(row["Output_Dir"])
    if sha256(unique_file(output, "_env_jobs.csv")) != hashes[key]:
        raise ValueError(f"Saved instance changed: {output}")
    steps, requested, executed, _ = inspect_run(output, 160, row["Method_Key"])
    for action in ("HOLD", "PPO", "Greedy"):
        if requested[action] != int(row[f"{action}_Count"]):
            raise ValueError(f"Requested action count mismatch: {row['Method_Key']} {key} {action}")
    for metric, field in (("Abs_Start_Time_Deviation", "ASD"), ("Pair_Flip_Count", "Flip"),
                          ("Machine_Change_Count", "Machine_Change")):
        check_close(row[metric], sum(float(r[field]) for r in steps), metric)
    check_close(row["Stability_Cost"], .001 * row["Abs_Start_Time_Deviation"]
                + .1 * row["Pair_Flip_Count"] + 2 * row["Machine_Change_Count"], "SC")
    check_close(row["OBJ"], .5 * (row["Performance_Cost"] + row["Stability_Cost"]), "OBJ")
    if row["Method_Key"] == "state32":
        calls = read_csv(row["Selection_Audit_Path"]) if row["Selection_Audit_Path"] else []
        if len(calls) != executed["Greedy"] or any(int(r["Selected_Count"]) != 1 for r in calls):
            raise ValueError("New Greedy must insert exactly one minimum ordinary-slack job")
        verify_arrival_states(output)


def verify_arrival_states(output):
    """Independently reconstruct all four expanding-window features from jobs."""
    arrivals = [r for r in read_csv(unique_file(output, "_env_jobs.csv")) if r["phase"] == "arrival"]
    states = [r for r in read_csv(unique_file(output, "_agent_state.csv")) if r["Event_ID"].isdigit()]
    raw = [r for r in read_csv(unique_file(output, "_raw_state.csv")) if r["Event_ID"].isdigit()]
    if len(states) != 160 or len(raw) != 160:
        raise ValueError("Missing arrival history observations")
    values = []
    for event, (state, raw_state) in enumerate(zip(states, raw), 1):
        batch = [r for r in arrivals if int(r["event_id"]) == event - 1]
        if not batch:
            raise ValueError("Expected a nonempty arrival at every event in these presets")
        t = float(batch[0]["arrive_time"])
        values.extend(float(r["due_date"]) - float(r["arrive_time"]) - float(r["total_proc_time_mean"])
                      for r in batch)
        expected = (event / t, len(values) / event, statistics.fmean(values), statistics.pstdev(values))
        for key, actual, scale in zip(
            ("Raw_Arrival_Event_Rate", "Raw_Arrival_Mean_Jobs", "Raw_Arrival_Slack_Mean", "Raw_Arrival_Slack_Std"),
            expected, (1.0, 1.0, 1.0, 1.0)):
            if not math.isclose(float(raw_state[key]), actual * scale, abs_tol=2e-6, rel_tol=1e-7):
                raise ValueError(f"Raw arrival history mismatch: {event} {key}")
        for key, actual in zip(
            ("Scaled_Arrival_Event_Rate", "Arrival_Mean_Jobs", "Norm_Arrival_Slack_Mean", "Norm_Arrival_Slack_Std"),
            (expected[0] * 50, expected[1], expected[2] / 50, expected[3] / 50)):
            if not math.isclose(float(state[key]), actual, abs_tol=2e-6, rel_tol=1e-7):
                raise ValueError(f"Policy arrival history mismatch: {event} {key}")


def preflight():
    import torch

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = {"hl_action_mode": "lower_methods", "greedy_buffer_selection": "min_slack",
                "greedy_max_orders_per_release": 1, "hl_ppo_num_envs": 15,
                "hl_ppo_updates": 300, "hl_ppo_minibatch_size": 800, "hl_ppo_instance_episodes": 10,
                "hl_obj_stability_coef": .5, "hl_obj_performance_coef": .5,
                "hl_td_reward_coef": .125, "hl_mk_reward_coef": .125,
                "hl_buffer_penalty_coef": 0.0, "hl_stability_reward_coef": .005}
    if any(values[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected trained state32 configuration")
    checkpoint = ROOT / values["hl_ppo_model_path"]
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight"):
        if weights[key].shape[1] != 32:
            raise ValueError("Expected a 32-feature upper checkpoint")
    if weights["policy_head.weight"].shape[0] != 3:
        raise ValueError("Expected three upper actions")
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    timing = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 301)):
        raise ValueError("Training is incomplete")
    metadata = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
    for key in ("hl_ppo_num_envs", "hl_ppo_updates", "hl_ppo_minibatch_size", "hl_ppo_instance_episodes"):
        metadata_key = "updates" if key == "hl_ppo_updates" else key
        if float(metadata[metadata_key]) != values[key]:
            raise ValueError(f"Training metadata mismatch: {key}")
    training_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + n
                      for slot in range(15) for n in range(32)}
    if training_seeds.intersection(SEEDS):
        raise ValueError("Evaluation seeds overlap training instances")
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"]
              for r in cached if r["Method_Key"] == "previous_min1"}
    if len(hashes) != 15:
        raise ValueError("Incomplete paired reference instances")
    prior = json.loads((PREVIOUS / "manifest.json").read_text(encoding="utf-8"))
    for name in ("greedy_insertion.py", "hl_env_scenarios.py", "dynamic_job_stream.py", "ll_fjsp_env.py",
                 "model/ll_dan_model.py", "stability_metrics.py", values["ll_ppo_model_path"]):
        expected_hash = prior["inputs_sha256"].get(name, prior["inputs_sha256"].get(str(ROOT / name)))
        if expected_hash is None or sha256(ROOT / name) != expected_hash:
            raise ValueError(f"Lower solver, scenario or KPI contract changed: {name}")
    for row in cached:
        verify_row(row, hashes)
    inputs = {name: sha256(ROOT / name) for name in CORE_FILES}
    for path in (CONFIG, checkpoint, ROOT / values["ll_ppo_model_path"], log, timing, Path(__file__),
                 PREVIOUS / "all_seed_results.csv", PREVIOUS / "manifest.json", ORIGINAL / "all_seed_results.csv"):
        inputs[str(path)] = sha256(path)
    return values, cached, hashes, inputs


@contextmanager
def audit_min_slack(cls, rows):
    original = cls.event_release_and_reschedule

    def release(orch, t, *args, **kwargs):
        if kwargs.get("lower_method") != "greedy_insertion":
            return original(orch, t, *args, **kwargs)
        from model.hl_gate_state import compute_buffer_slack_stats
        ranked = sorted(((compute_buffer_slack_stats([j], reference_time=t)["avg_slack"], j)
                         for j in orch.buffer), key=lambda pair: pair[0])
        selected = ranked[:1]
        expected = [int(j.job_id) for _, j in selected]
        result = original(orch, t, *args, **kwargs)
        if result["released_job_ids"] != expected:
            raise ValueError("Greedy did not select the minimum ordinary-slack job")
        rows.append({"Time": float(t), "Buffer_Before": len(ranked), "Selected_Count": len(selected),
                     "Selected_Job_IDs": json.dumps(expected),
                     "Selected_Slacks": json.dumps([s for s, _ in selected]),
                     "Selected_Positive": sum(s > 0 for s, _ in selected)})
        return result

    with patch.object(cls, "event_release_and_reschedule", release):
        yield


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_new(values, scenario, seed):
    import hrl_orchestrator
    run_root = configure(_configs, _base, values, scenario, "state32", seed, OUTPUT)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    audit = []
    console = OUTPUT / "console" / f"{scenario}_state32_s{seed}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         audit_min_slack(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean), burst_K=int(_configs.burst_size),
            plot_global_dir=str(run_root), write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    steps, requested, _, _ = inspect_run(output, 160, "state32")
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer must be empty")
    audit_path = OUTPUT / "selection_audits" / f"{scenario}_s{seed}.csv"
    write_csv(audit_path, audit)
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": "state32", "Makespan": mk,
        "Tardiness": stats["total_tardiness"], "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "OBJ": stats["objective"], "Release_Count": stats["release_count"],
        "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Checkpoint_Path": str(ROOT / values["hl_ppo_model_path"]),
        **{f"{key}_Count": requested[key] for key in ("HOLD", "PPO", "Greedy")},
        "Selection_Audit_Path": str(audit_path) if audit else "",
    }
    row = canonical_row(source, "state32", OUTPUT / "new_model_results.csv", "new_simulation")
    check_close(stats["objective"], row["OBJ"], "Native OBJ")
    return row


def report(rows):
    table, summary, paired, all_steps = [], [], [], []
    for scenario in SCENARIOS:
        local = []
        for method in METHODS:
            group = [r for r in rows if r["Scenario"] == scenario and r["Method_Key"] == method]
            if len(group) != 5 or {int(r["Seed"]) for r in group} != set(SEEDS):
                raise ValueError("Incomplete comparison group")
            numeric = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            pretty = dict(numeric)
            for key, label in METRICS.items():
                mean = statistics.fmean(float(r[key]) for r in group)
                std = statistics.pstdev(float(r[key]) for r in group)
                numeric[key + "_Mean"], numeric[key + "_Std"] = mean, std
                pretty[label] = f"{mean:.2f}({std:.2f})"
            table.append(pretty)
            local.append(pretty)
            summary.append(numeric)
            print({k: pretty[k] for k in ("Scenario", "Method_Key", "MK", "TD", "SC", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)
        write_csv(OUTPUT / "tables" / f"{scenario}.csv", local)
        for seed in SEEDS:
            new = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, "state32", seed))
            for method in tuple(METHODS)[1:]:
                old = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, method, seed))
                paired.append({"Scenario": scenario, "Seed": seed, "Reference": method,
                               "New_OBJ": new["OBJ"], "Reference_OBJ": old["OBJ"],
                               "OBJ_Improvement_Pct": 100 * (1 - float(new["OBJ"]) / float(old["OBJ"])),
                               **{"Delta_" + key: float(new[key]) - float(old[key]) for key in METRICS}})
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
        all_steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"], "Seed": row["Seed"], **step} for step in steps)
    write_csv(OUTPUT / "comparison_table.csv", table)
    write_csv(OUTPUT / "summary_statistics.csv", summary)
    write_csv(OUTPUT / "paired_differences.csv", paired)
    write_csv(OUTPUT / "all_step_results.csv", all_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    values, cached, hashes, inputs = preflight()
    print("[PREFLIGHT] 300 updates, 32 features; 45 cached controls and 15 paired unseen instances verified.", flush=True)
    if args.preflight:
        return
    manifest = {"config_snapshot": values, "inputs_sha256": inputs, "environment_sha256": hashes,
                "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                             "new_simulations": 15, "cached_controls": 45, "device": "cpu", "horizon": 160,
                             "decision_interval": 1, "relocation": [50, 50], "workers": args.workers,
                             "torch_threads_per_worker": 1, "plots": False}}
    if args.resume:
        prior = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        if any(prior[key] != value for key, value in manifest.items()):
            raise ValueError("Inputs changed; cannot resume")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        (OUTPUT / "README.md").write_text(
            "# State32 mixed-scenario evaluation\n\n"
            "Only the new state32 model is simulated: baseline/urgent/burst_cluster, seeds 1-5, 160 arrivals. "
            "All 45 comparison cases are read-only historical results, never rerun. "
            "Native HRL_MAIN, one decision per arrival, CPU, referencePPO, one minimum ordinary-slack job, relocation 50x50. "
            "No plots, training, production/config/checkpoint edits. Three independent CPU workers, one Torch thread each. "
            "SC=.001*ASD+.1*Flip+2*MCh; P=.5*(MK+TD); OBJ=.5*SC+.5*P. "
            "All objectives, including old mch2, are recomputed at the same weights from original raw KPIs. "
            "Action counts consistently use requested STEP actions before terminal overrides; original table counts remain in Source_*_Count columns. "
            "Historical action/search/reward settings remain historical; comparisons are not isolated state ablations. "
            "Runtime values from separate parallel runs are not isolated solver benchmarks. "
            "Tables use mean(population std). Exact saved job CSV hashes must match per scenario/seed. "
            "Each new run audits Greedy admission and reconstructs cumulative arrival states independently from job CSVs.\n",
            encoding="utf-8")
    path = OUTPUT / "new_model_results.csv"
    fresh = read_csv(path) if path.exists() else []
    fresh = [canonical_row(row, "state32", path, "new_simulation") for row in fresh]
    done = {(r["Scenario"], int(r["Seed"])) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate resumed results")
    for row in fresh:
        verify_row(row, hashes)
    jobs = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS if (scenario, seed) not in done]
    print(f"[START] {len(jobs)} new simulations; controls are cached only", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as pool:
        futures = {pool.submit(run_new, values, *job): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            verify_row(row, hashes)
            fresh.append(row)
            fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"])))
            write_csv(path, fresh)
            write_csv(OUTPUT / "all_seed_results.csv", fresh + cached)
            print(f"[DONE {len(fresh)}/15] {row['Scenario']} seed{row['Seed']} "
                  f"MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} "
                  f"OBJ={row['OBJ']:.2f} H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    if len(fresh) != 15:
        raise ValueError("New model evaluation is incomplete")
    for name, digest in inputs.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Input was changed: {name}")
    report(fresh + cached)
    print(f"[RESULTS] {OUTPUT}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
