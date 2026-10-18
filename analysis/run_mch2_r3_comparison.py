"""Evaluate the two current HLPPO checkpoints and the Slack<0 PPO rule."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.run_hlppo005_vs_slack0_3scenarios import (
    import_project_modules,
    read_action_counts,
)

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "analysis_results" / "mch2_r3_5s_20261002"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
METHODS = {"mch2": "HRL_mch2", "mch2_r3": "HRL_mch2_r3", "slack0": "Slack<0-PPO"}
CONFIG_PATHS = {
    "mch2": PROJECT_ROOT / "yaml_config" / "HLPPO_mch2.yml",
    "mch2_r3": PROJECT_ROOT / "yaml_config" / "HLPPO_mch2_r3.yml",
}
FIELDS = (
    "Scenario", "Method_Key", "Method", "Seed", "Makespan", "Tardiness",
    "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count",
    "Stability_Cost", "OBJ", "OBJ_2", "OBJ_3", "Elapsed_Time_Sec",
    "Release_Count", "HOLD_Count", "PPO_Count", "Greedy_Count", "App_Count",
    "Forced_Last_Release_Count", "Action_Total", "Config_Path", "Checkpoint_Path",
    "Output_Dir", "Environment_SHA256",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_results(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def configure(configs, base: dict, values: dict, scenario: str, method: str,
              seed: int, output_root: Path, gantt_all_events: bool = False) -> Path:
    vars(configs).clear()
    vars(configs).update(copy.deepcopy(base))
    vars(configs).update(copy.deepcopy(values))
    configs.hl_env_scenario = scenario
    configs.hl_env_scenario_resolved = ""
    configs.event_seed = seed
    configs.eval_seed = seed
    configs.hl_gate_decision_interval = 1
    configs.hl_eval_action_selection = "greedy"
    configs.ll_eval_action_selection = "greedy"
    configs.ll_rollout_k = 1
    configs.hl_ppo_model_path = str((PROJECT_ROOT / values["hl_ppo_model_path"]).resolve())
    configs.ll_ppo_model_path = str((PROJECT_ROOT / values["ll_ppo_model_path"]).resolve())
    configs.hl_ppo_name = "eval"
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.main_sample_runs = 1
    configs.eval_runs_per_instance = 1
    configs.fast_mode = not gantt_all_events
    configs.plot_all_events = gantt_all_events
    configs.hl_gate_policy = "slack_threshold" if method == "slack0" else "ppo"
    configs.hl_buffer_slack_release_threshold = 0.0
    run_root = output_root / "runs" / scenario / method
    run_root.mkdir(parents=True, exist_ok=True)
    configs.plot_global_dir = str(run_root)
    scenario_short = {"baseline": "base", "urgent": "urg", "burst_cluster": "burst"}[scenario]
    configs.plot_run_name = f"{scenario_short}_{method}_s{seed}"
    return run_root


def run_one(hrl_main, configs, scenario: str, method: str, seed: int,
            config_path: Path, output_root: Path, run_root: Path) -> dict:
    console_path = output_root / "console" / f"{scenario}_{method}_s{seed}.log"
    console_path.parent.mkdir(parents=True, exist_ok=True)
    with console_path.open("w", encoding="utf-8") as console, redirect_stdout(console):
        final_mk, stats = hrl_main.run_event_driven_until_nevents(
            max_events=int(configs.event_horizon),
            interarrival_mean=float(configs.interarrival_mean),
            burst_K=int(configs.burst_size),
            plot_global_dir=str(run_root),
            write_outputs=True,
            seed_override=seed,
            sample_seed_override=seed,
        )
    output_dir = Path(stats["output_dir"])
    counts, forced = read_action_counts(output_dir)
    environment_files = list(output_dir.glob("*_env_jobs.csv"))
    if len(environment_files) != 1:
        raise RuntimeError(f"Expected exactly one environment CSV in {output_dir}")
    stability = (
        0.001 * float(stats["abs_start_time_deviation"])
        + 0.1 * int(stats["pair_flip_count"])
        + 2.0 * int(stats["machine_change_count"])
    )
    performance = 0.5 * float(final_mk) + 0.5 * float(stats["total_tardiness"])
    if not math.isclose(float(stats["objective"]), performance + stability, rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError("HRL_MAIN objective does not match the agreed stability weights")
    if sum(counts.values()) != int(configs.event_horizon):
        raise RuntimeError(f"Expected {configs.event_horizon} STEP records, got {sum(counts.values())}")
    if configs.plot_all_events:
        log_path = next(output_dir.glob("*_ppo_release_log.csv"))
        with log_path.open(newline="", encoding="utf-8-sig") as handle:
            steps = [row for row in csv.DictReader(handle) if row["Record_Type"] == "STEP"]
        index_rows = []
        for step in steps:
            event_id = int(step["Event_ID"])
            matches = list(output_dir.glob(f"global_r{event_id:03d}_t*.png"))
            if len(matches) != 1:
                raise RuntimeError(f"Expected one Gantt image for event {event_id}: {matches}")
            index_rows.append({
                "Event_ID": event_id, "Time": step["Time"],
                "Action": step["Action_Str"], "Gantt_Path": str(matches[0]),
            })
        with (output_dir / "event_gantt_index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Event_ID", "Time", "Action", "Gantt_Path"])
            writer.writeheader()
            writer.writerows(index_rows)
    return {
        "Scenario": scenario, "Method_Key": method, "Method": METHODS[method], "Seed": seed,
        "Makespan": float(final_mk), "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": float(stats["abs_start_time_deviation"]),
        "Pair_Flip_Count": int(stats["pair_flip_count"]),
        "Machine_Change_Count": int(stats["machine_change_count"]),
        "Stability_Cost": stability, "OBJ": performance + stability,
        "OBJ_2": performance + 2.0 * stability, "OBJ_3": performance + 3.0 * stability,
        "Elapsed_Time_Sec": float(stats["elapsed_time_sec"]),
        "Release_Count": int(stats["release_count"]), "HOLD_Count": int(counts["HOLD"]),
        "PPO_Count": int(counts["PPO"]), "Greedy_Count": int(counts["Greedy"]),
        "App_Count": int(counts["App"]), "Forced_Last_Release_Count": forced,
        "Action_Total": int(sum(counts.values())), "Config_Path": str(config_path),
        "Checkpoint_Path": str(configs.hl_ppo_model_path) if method != "slack0" else "",
        "Output_Dir": str(output_dir), "Environment_SHA256": sha256(environment_files[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gantt-all-events", action="store_true", help="Use the HRL plotter after every event, including HOLD")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    values = {method: yaml.safe_load(path.read_text(encoding="utf-8-sig"))
              for method, path in CONFIG_PATHS.items()}
    allowed_differences = {"hl_ppo_model_path", "hl_ppo_name", "hl_stability_reward_coef"}
    different = {key for key in set(values["mch2"]) | set(values["mch2_r3"])
                 if values["mch2"].get(key) != values["mch2_r3"].get(key)}
    if different - allowed_differences:
        raise ValueError(f"Unexpected differences between paired YAMLs: {different}")
    for config_values in values.values():
        for key in ("hl_ppo_model_path", "ll_ppo_model_path"):
            if not (PROJECT_ROOT / config_values[key]).is_file():
                raise FileNotFoundError(config_values[key])
    output_root.mkdir(parents=True, exist_ok=True)
    fingerprint_files = list(CONFIG_PATHS.values()) + [
        PROJECT_ROOT / values["mch2"]["hl_ppo_model_path"],
        PROJECT_ROOT / values["mch2_r3"]["hl_ppo_model_path"],
        PROJECT_ROOT / values["mch2"]["ll_ppo_model_path"],
        PROJECT_ROOT / "hrl_main.py", PROJECT_ROOT / "hl_gate_env.py",
        PROJECT_ROOT / "hrl_orchestrator.py", PROJECT_ROOT / "greedy_insertion.py",
        PROJECT_ROOT / "hl_env_scenarios.py", PROJECT_ROOT / "stability_metrics.py",
        PROJECT_ROOT / "model" / "hl_gate_state.py",
    ]
    inputs = {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in fingerprint_files}
    manifest_path = output_root / f"manifest_{args.scenario}.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["inputs_sha256"] != inputs:
            raise RuntimeError("Inputs changed since this evaluation; use a new output root")
        if previous.get("gantt_all_events", False) != args.gantt_all_events:
            raise RuntimeError("Plotting mode changed; use a new output root")
    else:
        manifest_path.write_text(json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs_sha256": inputs, "yaml_configs": values,
            "evaluation_decision_interval": 1, "greedy_swap": [0, 0],
            "selection": "greedy", "seeds": args.seeds, "methods": args.methods,
            "gantt_all_events": args.gantt_all_events,
            "stability_weights": [0.001, 0.1, 2.0], "stability_multipliers": [1, 2, 3],
            "torch_num_threads": 1,
        }, indent=2), encoding="utf-8")
    results_path = output_root / "results" / f"{args.scenario}.csv"
    existing = []
    if results_path.exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume to retain {results_path}")
        with results_path.open(newline="", encoding="utf-8-sig") as handle:
            existing = list(csv.DictReader(handle))
    completed = {(row["Method_Key"], int(row["Seed"])) for row in existing}
    hrl_main, configs = import_project_modules(CONFIG_PATHS["mch2"], args.device)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    total = len(args.methods) * len(args.seeds)
    progress = 0
    for method in args.methods:
        config_key = "mch2_r3" if method == "mch2_r3" else "mch2"
        for seed in args.seeds:
            progress += 1
            if (method, seed) in completed:
                print(f"[SKIP {progress}/{total}] {args.scenario}/{method}/s{seed}", flush=True)
                continue
            print(f"[RUN {progress}/{total}] {args.scenario}/{method}/s{seed}", flush=True)
            run_root = configure(configs, base, values[config_key], args.scenario, method, seed, output_root, args.gantt_all_events)
            row = run_one(hrl_main, configs, args.scenario, method, seed,
                          CONFIG_PATHS[config_key], output_root, run_root)
            for prior in existing:
                if int(prior["Seed"]) == seed and prior["Environment_SHA256"] != row["Environment_SHA256"]:
                    raise RuntimeError(f"Environment mismatch for {args.scenario}/seed{seed}")
            existing.append(row)
            write_results(results_path, existing)
            print(f"[DONE] {args.scenario}/{method}/s{seed} MK={row['Makespan']:.2f} "
                  f"TD={row['Tardiness']:.2f} S={row['Stability_Cost']:.2f} "
                  f"OBJ={row['OBJ']:.2f}/{row['OBJ_2']:.2f}/{row['OBJ_3']:.2f} "
                  f"H/P/G/A={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}/{row['App_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
