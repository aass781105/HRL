"""Evaluate the mixed-scenario min1 HRL and current slack PPO rule, seeds 1-5."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, check_close, inspect_run, read_csv, sha256, unique_file, write_csv,
    apply_test_relocation,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_trained_greedy_min1 import audit_native_selection

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u300_n15_g1_noapp.yml"
OUTPUT = ROOT / "analysis_results/mix_min1_buf0_3scenarios_5s_20261018"
REFERENCE = ROOT / "analysis_results/mch2_gamma1_5s_20261009"
RECENT = ROOT / "analysis_results/tuned_sensitivity_3ratios_5s_20261018/manifest.json"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1, 2, 3, 4, 5)
METHODS = {"hrl_min1": "HRL mix min1", "slack0": "Slack<0 or machine without future work"}
METRICS = {
    "Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh", "Performance_Cost": "P",
    "Stability_Cost": "SC", "OBJ": "OBJ", "HOLD_Count": "HOLD", "PPO_Count": "PPO",
    "Greedy_Count": "Greedy", "Executed_HOLD_Count": "Exec_HOLD",
    "Executed_PPO_Count": "Exec_PPO", "Executed_Greedy_Count": "Exec_Greedy",
    "Release_Count": "Releases", "Additional_Terminal_PPO_Releases": "Terminal_PPO",
    "Elapsed_Time_Sec": "Runtime_s",
}
_hrl = _configs = _base = None


def load_inputs():
    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = {"hl_action_mode": "lower_methods", "hl_env_scenario": "mixed_base_urgent_burst",
                "greedy_buffer_selection": "min_tail_slack", "greedy_max_orders_per_release": 1,
                "greedy_swap_candidates": 0, "greedy_swap_passes": 0,
                "hl_obj_stability_coef": .5, "hl_obj_performance_coef": .5,
                "hl_td_reward_coef": .125, "hl_mk_reward_coef": .125,
                "hl_stability_reward_coef": .005, "hl_buffer_penalty_coef": 0,
                "hl_ppo_gamma": 1, "hl_ppo_num_envs": 15, "hl_ppo_updates": 300,
                "hl_ppo_minibatch_size": 800, "hl_gate_decision_interval": 2}
    if any(values[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected trained configuration")
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    timing = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 301)):
        raise ValueError("Training log is incomplete")
    metadata = dict(line.split("=", 1) for line in timing.read_text(encoding="utf-8").splitlines() if "=" in line)
    for key, value in {"updates": 300, "hl_ppo_num_envs": 15, "hl_ppo_gamma": 1,
                       "hl_ppo_minibatch_size": 800, "hl_ppo_instance_episodes": 10}.items():
        if float(metadata[key]) != value:
            raise ValueError(f"Training metadata mismatch: {key}")
    import torch
    state = torch.load(ROOT / values["hl_ppo_model_path"], map_location="cpu", weights_only=True)
    if state["policy_head.weight"].shape[0] != 3:
        raise ValueError("Checkpoint must expose HOLD/PPO/Greedy")
    training_seeds = {int(values["hl_ppo_train_seed"]) + slot*100_000 + n for slot in range(15) for n in range(32)}
    if training_seeds.intersection(SEEDS):
        raise ValueError("Test instances overlap training")
    prior = json.loads(RECENT.read_text(encoding="utf-8"))
    fingerprints = {name: sha256(ROOT / name) for name in CORE_FILES}
    if any(digest != prior["inputs_sha256"][name] for name, digest in fingerprints.items()):
        raise ValueError("Scheduling implementation changed since the recent min1 evaluation")
    references = read_csv(REFERENCE / "all_seed_results.csv")
    reference_hashes = {}
    for scenario in SCENARIOS:
        selected = [r for r in references if r["Scenario"] == scenario and r["Method_Key"] == "mch2_u300_n15_g1"]
        if len(selected) != 5 or {int(r["Seed"]) for r in selected} != set(SEEDS):
            raise ValueError("Historical environments must contain seeds 1-5 per scenario")
        for row in selected:
            env = unique_file(row["Output_Dir"], "_env_jobs.csv")
            if sha256(env) != row["Environment_SHA256"]:
                raise ValueError("Historical instance file changed")
            reference_hashes[f"{scenario}:{row['Seed']}"] = row["Environment_SHA256"]
        old = json.loads((REFERENCE / f"manifest_{scenario}.json").read_text(encoding="utf-8"))
        for field in ("hl_env_scenarios.py", values["ll_ppo_model_path"]):
            if sha256(ROOT / field) != old["inputs_sha256"][field]:
                raise ValueError("Scenario definitions or lower checkpoint changed")
        fingerprints[str(REFERENCE / f"manifest_{scenario}.json")] = sha256(REFERENCE / f"manifest_{scenario}.json")
    for path in (CONFIG, log, timing, ROOT / values["hl_ppo_model_path"], ROOT / values["ll_ppo_model_path"],
                 Path(__file__), ROOT / "analysis/run_trained_greedy_min1.py",
                 ROOT / "analysis/run_mch2_r3_comparison.py", ROOT / "analysis/run_baseline_sensitivity.py",
                 ROOT / "analysis/run_hlppo005_vs_slack0_3scenarios.py", RECENT, REFERENCE / "all_seed_results.csv"):
        fingerprints[str(path)] = sha256(path)
    return values, fingerprints, reference_hashes


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_one(values, scenario, method, seed):
    import hrl_orchestrator
    run_root = configure(_configs, _base, values, scenario, method, seed, OUTPUT)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    audit = []
    console = OUTPUT / "console" / f"{scenario}_{method}_s{seed}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
            audit_native_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root), write_outputs=True,
            seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    steps, requested, executed, flushes = inspect_run(output, 160, method)
    asd, flip, mch = (float(stats["abs_start_time_deviation"]),
                      int(stats["pair_flip_count"]), int(stats["machine_change_count"]))
    sc = .001*asd + .1*flip + 2*mch
    performance = .5*(float(mk)+float(stats["total_tardiness"]))
    check_close(stats["objective"], .5*(sc+performance), "OBJ")
    for field, total in (("ASD", asd), ("Flip", flip), ("Machine_Change", mch)):
        check_close(sum(float(r[field]) for r in steps), total, field)
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer was not emptied")
    path = OUTPUT / "selection_audits" / f"{scenario}_{method}_s{seed}.csv"
    write_csv(path, audit)
    extra = int(stats["release_count"])-1-executed["PPO"]-executed["Greedy"]
    if extra < 0:
        raise ValueError("Invalid release accounting")
    return {
        "Scenario": scenario, "Method_Key": method, "Method": METHODS[method], "Seed": seed,
        "Makespan": float(mk), "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": asd, "Pair_Flip_Count": flip, "Machine_Change_Count": mch,
        "Performance_Cost": performance, "Stability_Cost": sc, "OBJ": .5*(sc+performance),
        "OBJ_Stability2": .5*performance+sc, "OBJ_Stability3": .5*performance+1.5*sc,
        **{f"{action}_Count": requested[action] for action in ("HOLD", "PPO", "Greedy")},
        **{f"Executed_{action}_Count": executed[action] for action in ("HOLD", "PPO", "Greedy")},
        "Release_Count": int(stats["release_count"]), "Additional_Terminal_PPO_Releases": extra,
        "Explicit_FLUSH_Records": flushes, "Forced_Last_Release_Count": sum(int(r["Forced_Last_Release"]) for r in steps),
        "Action_Total": len(steps), "Elapsed_Time_Sec": float(stats["elapsed_time_sec"]),
        "Config_Path": str(CONFIG), "Checkpoint_Path": str(ROOT / values["hl_ppo_model_path"]) if method == "hrl_min1" else "",
        "Output_Dir": str(output), "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Selection_Audit_Path": str(path) if audit else "", "Greedy_Released_Jobs": len(audit),
        "Greedy_Positive_Slack_Jobs": sum(r["Selected_Positive"] for r in audit),
        "Local_Search_Operator": "relocation", "Relocation_Candidates": 50, "Relocation_Passes": 50,
    }


def validate(rows, hashes, complete=False):
    keys = [(r["Scenario"], r["Method_Key"], int(r["Seed"])) for r in rows]
    expected = {(s, m, seed) for s in SCENARIOS for m in METHODS for seed in SEEDS}
    if len(keys) != len(set(keys)) or set(keys)-expected or (complete and set(keys) != expected):
        raise ValueError("Duplicate, missing, or unexpected results")
    for row in rows:
        if row["Environment_SHA256"] != hashes[f"{row['Scenario']}:{row['Seed']}"]:
            raise ValueError("Instance differs from previous three-scenario evaluation")
        output = Path(row["Output_Dir"])
        if sha256(unique_file(output, "_env_jobs.csv")) != row["Environment_SHA256"]:
            raise ValueError("Saved environment changed")
        events, requested, executed, _ = inspect_run(output, 160, row["Method_Key"])
        for action in ("HOLD", "PPO", "Greedy"):
            if int(row[f"{action}_Count"]) != requested[action] or int(row[f"Executed_{action}_Count"]) != executed[action]:
                raise ValueError("STEP actions do not match totals")
        for metric, field in (("Abs_Start_Time_Deviation", "ASD"), ("Pair_Flip_Count", "Flip"), ("Machine_Change_Count", "Machine_Change")):
            check_close(row[metric], sum(float(r[field]) for r in events), metric)
        sc = .001*float(row["Abs_Start_Time_Deviation"])+.1*float(row["Pair_Flip_Count"])+2*float(row["Machine_Change_Count"])
        performance = .5*(float(row["Makespan"])+float(row["Tardiness"]))
        check_close(row["Stability_Cost"], sc, "SC")
        check_close(row["OBJ"], .5*(performance+sc), "OBJ")
        calls = read_csv(row["Selection_Audit_Path"]) if row["Selection_Audit_Path"] else []
        if len(calls) != executed["Greedy"] or any(int(r["Selected_Count"]) != 1 for r in calls):
            raise ValueError("Greedy must insert exactly one minimum-tail-slack job")


def report(rows, hashes):
    validate(rows, hashes, complete=True)
    summary, table, paired, all_steps = [], [], [], []
    for scenario in SCENARIOS:
        local_table = []
        for method in METHODS:
            group = [r for r in rows if r["Scenario"] == scenario and r["Method_Key"] == method]
            numeric = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            pretty = dict(numeric)
            for key, label in METRICS.items():
                mean = statistics.fmean(float(r[key]) for r in group)
                std = statistics.pstdev(float(r[key]) for r in group)
                numeric[key+"_Mean"], numeric[key+"_Std"] = mean, std
                pretty[label] = f"{mean:.2f}({std:.2f})"
            summary.append(numeric)
            table.append(pretty)
            local_table.append(pretty)
            print({k: pretty[k] for k in ("Scenario", "Method_Key", "MK", "TD", "SC", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)
        write_csv(OUTPUT / "tables" / f"{scenario}.csv", local_table)
        for seed in SEEDS:
            rule = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, "slack0", seed))
            hrl = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, "hrl_min1", seed))
            paired.append({"Scenario": scenario, "Seed": seed, "Rule_OBJ": rule["OBJ"], "HRL_OBJ": hrl["OBJ"],
                           "OBJ_Improvement_Pct": 100*(1-float(hrl["OBJ"])/float(rule["OBJ"])),
                           **{"Delta_"+key: float(hrl[key])-float(rule[key]) for key in METRICS}})
    for row in rows:
        events, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
        all_steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"], "Seed": row["Seed"], **r} for r in events)
    write_csv(OUTPUT / "summary_statistics.csv", summary)
    write_csv(OUTPUT / "comparison_table.csv", table)
    write_csv(OUTPUT / "paired_differences.csv", paired)
    write_csv(OUTPUT / "all_step_results.csv", all_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    values, fingerprints, hashes = load_inputs()
    print("[PREFLIGHT] New 3-action checkpoint complete; 15 unseen paired historical instances verified.", flush=True)
    if args.preflight:
        return
    manifest = {"config_snapshot": values, "inputs_sha256": fingerprints, "environment_sha256": hashes,
                "protocol": {"scenarios": SCENARIOS, "seeds": SEEDS, "methods": METHODS,
                             "horizon": 160, "device": "cpu", "decision_interval": 1,
                             "relocation": [50, 50], "workers": args.workers, "torch_threads_per_worker": 1}}
    manifest = json.loads(json.dumps(manifest))
    if args.resume:
        prior = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        if any(prior[k] != manifest[k] for k in manifest):
            raise ValueError("Inputs/protocol changed; cannot resume")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        (OUTPUT / "README.md").write_text(
            "# Mixed-scenario min1 HRL versus current slack PPO rule\n\n"
            "Baseline/urgent/burst_cluster, seeds 1-5, 160 arrivals per run. 30 fresh runs: 15 HRL and 15 rules. "
            "Native HRL_MAIN, deterministic per-arrival decisions, CPU, referencePPO, relocation 50x50. "
            "Three independent spawned processes, one Torch thread per process; no shared mutable simulator state. "
            "No plots, retraining, or production/YAML/checkpoint edits. "
            "HRL: HOLD/PPO/Greedy, one minimum-tail-slack buffer job regardless of sign. "
            "Rule: nonempty buffer and (ordinary min slack<0 OR any machine has no future unstarted operation), then full PPO. "
            "SC=.001*ASD+.1*Flip+2*MCh; P=.5*(MK+TD); OBJ=.5*SC+.5*P. "
            "Historical mixed-model evaluations used OBJ=P+SC, so halve historical objectives before comparison. "
            "Historical HRL also used APP and different local search/rewards; not rerun here. "
            "Exact historical instance hashes are required; current rule is freshly simulated to avoid engine-version ambiguity. "
            "Seed IDs are distinct from training-instance seeds, though this does not test different training seeds. "
            "Tables use mean(population std). Actions exclude initialization and extra terminal cleanup; "
            "Additional_Terminal_PPO_Releases derives real cleanup from release accounting, not explicit FLUSH rows. "
            "Native last STEP may aggregate cleanup metrics. Parallel runtimes are not isolated solver timings.\n", encoding="utf-8")
    path = OUTPUT / "all_seed_results.csv"
    rows = read_csv(path) if path.exists() else []
    validate(rows, hashes)
    done = {(r["Scenario"], r["Method_Key"], int(r["Seed"])) for r in rows}
    jobs = [(s, m, seed) for s in SCENARIOS for m in METHODS for seed in SEEDS if (s, m, seed) not in done]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=init_worker) as pool:
        futures = {pool.submit(run_one, values, *job): job for job in jobs}
        print(f"[START] {len(jobs)} cases, {args.workers} independent CPU workers", flush=True)
        for future in as_completed(futures):
            job = futures[future]
            row = future.result()
            validate([row], hashes)
            rows.append(row)
            rows.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), list(METHODS).index(r["Method_Key"]), int(r["Seed"])))
            write_csv(path, rows)
            print(f"[DONE {len(rows)}/30] {job[0]} {job[1]} s{job[2]} "
                  f"MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} "
                  f"OBJ={row['OBJ']:.2f} H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for key, expected in fingerprints.items():
        if sha256(ROOT / key) != expected:
            raise ValueError(f"Input changed: {key}")
    report(rows, hashes)
    print(f"[RESULTS] {OUTPUT}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
