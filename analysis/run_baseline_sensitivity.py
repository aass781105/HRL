"""Paired baseline sensitivity evaluation through the existing HRL_MAIN runner."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure

RATIOS = ((100, 0), (70, 30), (50, 50), (30, 70), (0, 100))
METHODS = {
    **{f"s{s:03d}p{p:03d}": f"HRL S{s}/P{p}" for s, p in RATIOS},
    "slack0": "Slack<0 or no future machine work",
    **{f"c{n:02d}": f"PPO every {n} arrivals" for n in (1, 5, 10, 15, 20)},
}
OBJ_FIELDS = tuple(f"OBJ_S{s:03d}_P{p:03d}" for s, p in RATIOS)
ACTION_NAMES = ("HOLD", "PPO", "Greedy")
METRICS = (
    "Makespan", "Tardiness", "Abs_Start_Time_Deviation", "Pair_Flip_Count",
    "Machine_Change_Count", "Performance_Cost", "Stability_Cost", *OBJ_FIELDS,
    "HOLD_Count", "PPO_Count", "Greedy_Count", "Executed_HOLD_Count",
    "Executed_PPO_Count", "Executed_Greedy_Count", "Release_Count",
    "Forced_Last_Release_Count", "Terminal_Flush_Count", "Elapsed_Time_Sec",
)
TABLE_LABELS = {
    "Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh",
    "Performance_Cost": "P", "Stability_Cost": "S",
    "HOLD_Count": "HOLD", "PPO_Count": "PPO", "Greedy_Count": "Greedy",
    "Executed_HOLD_Count": "Exec_HOLD", "Executed_PPO_Count": "Exec_PPO",
    "Executed_Greedy_Count": "Exec_Greedy", "Release_Count": "Releases",
    "Forced_Last_Release_Count": "ForcedLast", "Terminal_Flush_Count": "Flushes",
    "Elapsed_Time_Sec": "Runtime_s",
}
CORE_FILES = (
    "hrl_main.py", "hl_gate_env.py", "hrl_orchestrator.py", "greedy_insertion.py",
    "hl_env_scenarios.py", "dynamic_job_stream.py", "stability_metrics.py",
    "lower_schedule_validation.py", "params.py", "model/hl_gate_state.py",
    "model/hl_ppo_gate_model.py", "model/ll_dan_model.py", "ll_fjsp_env.py",
)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cross_objectives(performance, stability):
    return {field: (s * stability + p * performance) / 100.0
            for field, (s, p) in zip(OBJ_FIELDS, RATIOS)}


def load_inputs(seeds, methods=None, buffer_reward_mode="production_scaled"):
    import torch

    selected = dict(METHODS if methods is None else methods)
    if not selected or set(selected) - set(METHODS):
        raise ValueError("Select at least one known evaluation method")
    if buffer_reward_mode not in ("production_scaled", "zero"):
        raise ValueError("Unknown buffer reward mode")
    required_models = {method for method in selected if method.startswith("s") and method != "slack0"}
    # The shared configuration for rule-based controls comes from the 50/50 YAML.
    required_models.add("s050p050")
    configs_by_method, paths, fingerprints = {}, {}, {}
    changing = {
        "hl_obj_stability_coef", "hl_obj_performance_coef", "hl_td_reward_coef",
        "hl_mk_reward_coef", "hl_stability_reward_coef", "hl_ppo_name", "hl_ppo_model_path",
        "hl_buffer_penalty_coef",
    }
    shared = None
    training_seeds = set()
    for s, p in RATIOS:
        method = f"s{s:03d}p{p:03d}"
        if method not in required_models:
            continue
        path = ROOT / "yaml_config" / f"HLPPO_baseline_S{s:03d}_P{p:03d}.yml"
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        common = {key: value for key, value in values.items() if key not in changing}
        if shared is not None and common != shared:
            raise ValueError("Sensitivity YAMLs differ beyond weights and output names")
        shared = common
        assert values["hl_action_mode"] == "lower_methods"
        assert values["hl_env_scenario"] == "baseline"
        assert (values["greedy_swap_candidates"], values["greedy_swap_passes"]) == (0, 0)
        expected_buffer = 0.0 if buffer_reward_mode == "zero" else 0.01 * p / 100
        check_close(values["hl_buffer_penalty_coef"], expected_buffer, "buffer reward coefficient")
        assert values["hl_obj_stability_coef"] == s / 100
        assert values["hl_obj_performance_coef"] == p / 100
        checkpoint = ROOT / values["hl_ppo_model_path"]
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if weights["policy_head.weight"].shape[0] != 3:
            raise ValueError(f"Expected a three-action checkpoint: {checkpoint}")
        log = ROOT / "train_log" / "high_level" / f"train_log_{values['hl_ppo_name']}.csv"
        records = read_csv(log)
        updates = int(values["hl_ppo_updates"])
        if [int(row["Update"]) for row in records] != list(range(1, updates + 1)):
            raise ValueError(f"Training log is incomplete: {log}")
        metadata_path = log.with_name(f"time_{values['hl_ppo_name']}.txt")
        metadata = dict(line.split("=", 1) for line in metadata_path.read_text().splitlines() if "=" in line)
        if int(metadata["updates"]) != updates or int(metadata["hl_ppo_num_envs"]) != int(values["hl_ppo_num_envs"]):
            raise ValueError(f"Training metadata does not match YAML: {metadata_path}")
        # Include the post-training reset as well, conservatively checking overlap.
        for slot in range(int(values["hl_ppo_num_envs"])):
            start = int(values["hl_ppo_train_seed"]) + slot * 100_000
            training_seeds.update(range(start, start + updates // int(values["hl_ppo_instance_episodes"]) + 2))
        for item in (path, checkpoint, log, metadata_path, ROOT / values["ll_ppo_model_path"]):
            fingerprints[str(item.relative_to(ROOT))] = sha256(item)
        configs_by_method[method], paths[method] = values, path
    if training_seeds.intersection(seeds):
        raise ValueError(f"Test seeds overlap training instances: {training_seeds.intersection(seeds)}")
    for name in CORE_FILES:
        fingerprints[name] = sha256(ROOT / name)
    for method in selected:
        if method not in configs_by_method:
            configs_by_method[method] = copy.deepcopy(configs_by_method["s050p050"])
            paths[method] = paths["s050p050"]
    return configs_by_method, paths, fingerprints


def unique_file(output, suffix):
    matches = list(Path(output).glob(f"*{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {suffix} in {output}, got {len(matches)}")
    return matches[0]


def check_close(actual, expected, name):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-4):
        raise ValueError(f"{name}: {actual} != {expected}")


def inspect_run(output, horizon, method):
    records = read_csv(unique_file(output, "_ppo_release_log.csv"))
    steps = [row for row in records if row["Record_Type"] == "STEP"]
    if [int(row["Event_ID"]) for row in steps] != list(range(1, horizon + 1)):
        raise ValueError(f"Incomplete event log: {output}")
    requested, executed = Counter(), Counter()
    for row in steps:
        requested_action, executed_action = int(row["Action_Requested"]), int(row["Action_Executed"])
        if requested_action not in range(3) or executed_action not in range(3):
            raise ValueError("An invalid high-level action was executed")
        requested[ACTION_NAMES[requested_action]] += 1
        executed[ACTION_NAMES[executed_action]] += 1
        if method.startswith("c"):
            cadence = int(method[1:])
            expected = int(int(row["Event_ID"]) % cadence == 0)
            if requested_action != expected:
                raise ValueError(f"Cadence mismatch: {method} event {row['Event_ID']}")
        if method == "slack0" and requested_action not in (0, 1):
            raise ValueError("Slack baseline selected a non-PPO lower method")
    return steps, requested, executed, sum(row["Record_Type"] == "FLUSH" for row in records)


def apply_test_relocation(configs, candidates, passes):
    if candidates < 0 or passes < 0:
        raise ValueError("Relocation candidates and passes must be nonnegative")
    configs.greedy_variant = "greedy_relocation"
    configs.greedy_relocation_candidates = candidates
    configs.greedy_relocation_passes = passes
    # Preserve old CLI/config names without allowing stale values to win.
    configs.greedy_swap_candidates = candidates
    configs.greedy_swap_passes = passes


def apply_test_swap(configs, candidates, passes):
    """Compatibility entry point; the search now performs only relocation."""
    apply_test_relocation(configs, candidates, passes)


def reusable_non_greedy_rows(rows, source_csv, source_swap):
    reused = []
    for row in rows:
        if int(row["Greedy_Count"]) or int(row["Executed_Greedy_Count"]):
            continue
        reused.append({**row, "Greedy_Swap_Candidates": source_swap[0],
                       "Greedy_Swap_Passes": source_swap[1],
                       "Local_Search_Operator": "relocation",
                       "Result_Source": "reused_no_greedy", "Source_Result_CSV": str(source_csv)})
    return reused


def run_case(hrl_main, configs, base, values, path, root, method, seed, horizon,
             swap_candidates=50, swap_passes=50, slack_threshold=None):
    if slack_threshold is not None and (method != "slack0" or not math.isfinite(slack_threshold)):
        raise ValueError("A finite slack cutoff is only supported by the slack0 rule")
    run_root = configure(configs, base, values, "baseline", method, seed, root)
    apply_test_swap(configs, swap_candidates, swap_passes)
    if slack_threshold is not None:
        configs.hl_buffer_slack_release_threshold = float(slack_threshold)
    configs.event_horizon = horizon
    configs.device = base["device"]
    configs.plot_run_name = f"{method}_s{seed}"
    if method.startswith("c"):
        configs.hl_gate_policy = "fixed_cadence_ppo"
        configs.hl_gate_cadence = int(method[1:])
    console_path = root / "console" / f"{method}_s{seed}.log"
    console_path.parent.mkdir(parents=True, exist_ok=True)
    with console_path.open("w", encoding="utf-8") as handle, redirect_stdout(handle):
        mk, stats = hrl_main.run_event_driven_until_nevents(
            max_events=horizon, interarrival_mean=float(configs.interarrival_mean),
            burst_K=int(configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed,
        )
    output = Path(stats["output_dir"])
    steps, requested, executed, flushes = inspect_run(output, horizon, method)
    asd, flip, mch = (float(stats["abs_start_time_deviation"]),
                      int(stats["pair_flip_count"]), int(stats["machine_change_count"]))
    stability = .001 * asd + .1 * flip + 2 * mch
    performance = .5 * (float(mk) + float(stats["total_tardiness"]))
    configured_obj = values["hl_obj_stability_coef"] * stability + values["hl_obj_performance_coef"] * performance
    check_close(stats["objective"], configured_obj, "configured OBJ")
    for field, total in (("ASD", asd), ("Flip", flip), ("Machine_Change", mch)):
        check_close(sum(float(step[field]) for step in steps), total, field)
    if int(steps[-1]["Buffer_Jobs_After"]) != 0:
        raise ValueError("Terminal buffer was not emptied")
    row = {
        "Scenario": "baseline", "Method_Key": method, "Method": METHODS[method], "Seed": seed,
        "Makespan": float(mk), "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": asd, "Pair_Flip_Count": flip, "Machine_Change_Count": mch,
        "Performance_Cost": performance, "Stability_Cost": stability,
        **cross_objectives(performance, stability), "Configured_OBJ": float(stats["objective"]),
        "Eval_Stability_Weight": values["hl_obj_stability_coef"],
        "Eval_Performance_Weight": values["hl_obj_performance_coef"],
        **{f"{name}_Count": requested[name] for name in ACTION_NAMES},
        **{f"Executed_{name}_Count": executed[name] for name in ACTION_NAMES},
        "Release_Count": int(stats["release_count"]),
        "Forced_Last_Release_Count": sum(int(step["Forced_Last_Release"]) for step in steps),
        "Terminal_Flush_Count": flushes, "Action_Total": len(steps),
        "Elapsed_Time_Sec": float(stats["elapsed_time_sec"]),
        "Config_Path": str(path),
        "Checkpoint_Path": str(ROOT / values["hl_ppo_model_path"]) if method.startswith("s") and method != "slack0" else "",
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")), "Output_Dir": str(output),
        "Greedy_Swap_Candidates": swap_candidates, "Greedy_Swap_Passes": swap_passes,
        "Local_Search_Operator": "relocation",
        "Result_Source": "simulated", "Source_Result_CSV": "",
    }
    return row


def validate_results(rows, seeds, horizon, complete=False, methods=None):
    expected = {(method, seed) for method in (METHODS if methods is None else methods) for seed in seeds}
    keys = [(row["Method_Key"], int(row["Seed"])) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) - expected:
        raise ValueError("Duplicate or unexpected result keys")
    if complete and set(keys) != expected:
        raise ValueError(f"Expected {len(expected)} results, got {len(keys)}")
    hashes = {}
    for row in rows:
        seed = int(row["Seed"])
        if hashes.setdefault(seed, row["Environment_SHA256"]) != row["Environment_SHA256"]:
            raise ValueError(f"Environment mismatch at seed {seed}")
        if sha256(unique_file(row["Output_Dir"], "_env_jobs.csv")) != row["Environment_SHA256"]:
            raise ValueError("Environment artifact changed")
        performance = .5 * (float(row["Makespan"]) + float(row["Tardiness"]))
        stability = .001 * float(row["Abs_Start_Time_Deviation"]) + .1 * float(row["Pair_Flip_Count"]) + 2 * float(row["Machine_Change_Count"])
        check_close(row["Performance_Cost"], performance, "P")
        check_close(row["Stability_Cost"], stability, "S")
        for field, value in cross_objectives(performance, stability).items():
            check_close(row[field], value, field)
        steps, requested, executed, flushes = inspect_run(row["Output_Dir"], horizon, row["Method_Key"])
        for name in ACTION_NAMES:
            if int(row[f"{name}_Count"]) != requested[name] or int(row[f"Executed_{name}_Count"]) != executed[name]:
                raise ValueError("Saved action counts do not match STEP records")
        if int(row["Action_Total"]) != horizon or int(row["Terminal_Flush_Count"]) != flushes:
            raise ValueError("Saved event/flush counts do not match logs")
        jobs = read_csv(unique_file(row["Output_Dir"], "_env_jobs.csv"))
        if len(jobs) != 50 + horizon or len({job["job_id"] for job in jobs}) != len(jobs):
            raise ValueError("Baseline job set is incomplete or contains duplicate job IDs")
        for field, metric in (("ASD", "Abs_Start_Time_Deviation"), ("Flip", "Pair_Flip_Count"), ("Machine_Change", "Machine_Change_Count")):
            check_close(sum(float(step[field]) for step in steps), row[metric], metric)


def create_reports(root, rows, seeds, horizon):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    methods = manifest["protocol"]["methods"]
    validate_results(rows, seeds, horizon, complete=True, methods=methods)
    swap = manifest["protocol"]["greedy_swap"]
    reused_count = sum(row.get("Result_Source") == "reused_no_greedy" for row in rows)
    summary, table = [], []
    for method, label in methods.items():
        group = [row for row in rows if row["Method_Key"] == method]
        numeric = {"Method_Key": method, "Method": label, "Seeds": len(group)}
        formatted = {"Method": label}
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            mean, std = statistics.fmean(values), statistics.pstdev(values)
            numeric[f"{metric}_Mean"], numeric[f"{metric}_Std"] = mean, std
            formatted[TABLE_LABELS.get(metric, metric)] = f"{mean:.2f} ({std:.2f})"
        summary.append(numeric)
        table.append(formatted)
    write_csv(root / "summary_statistics.csv", summary)
    write_csv(root / "comparison_table.csv", table)
    headers = list(table[0])
    (root / "comparison_table.md").write_text(
        "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n"
        + "\n".join("| " + " | ".join(str(row[field]) for field in headers) + " |" for row in table) + "\n",
        encoding="utf-8")
    ranking = []
    for field in OBJ_FIELDS:
        ordered = sorted(summary, key=lambda row: row[field + "_Mean"])
        for position, row in enumerate(ordered, 1):
            ranking.append({"Objective": field, "Rank": position, "Method": row["Method"],
                            "Mean": row[field + "_Mean"], "Std": row[field + "_Std"]})
    write_csv(root / "cross_weight_ranking.csv", ranking)
    traces = []
    for row in rows:
        raw = {int(r["Event_ID"]): r
               for r in read_csv(unique_file(row["Output_Dir"], "_raw_state.csv"))
               if r["Event_ID"].strip().isdigit()}
        steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, row["Method_Key"])
        for step in steps:
            prior = raw[int(step["Event_ID"])]
            traces.append({"Method_Key": row["Method_Key"], "Seed": row["Seed"], **step,
                           "MK_Before": float(step["Time"]) + float(prior["Raw_Max_Load"]),
                           "MK_After": float(step["Makespan"])})
    write_csv(root / "all_step_results.csv", traces)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for row in summary:
        ax.scatter(row["Performance_Cost_Mean"], row["Stability_Cost_Mean"],
                   label=row["Method"], marker="o" if row["Method_Key"].startswith("s") and row["Method_Key"] != "slack0" else "x", s=65)
    ax.set(xlabel="Production cost P = 0.5 MK + 0.5 TD", ylabel="Stability cost S",
           title=f"Baseline: production and stability trade-off ({len(seeds)}-seed means)")
    ax.ticklabel_format(style="plain", axis="both", useOffset=False)
    ax.grid(alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "performance_stability_tradeoff.png", dpi=160)
    plt.close(fig)
    (root / "README.md").write_text(
        "# Baseline sensitivity evaluation\n\n"
        f"{len(methods)} methods, seeds {seeds}, {horizon} arrivals each; {len(rows)} simulations. "
        "All cases use HRL_MAIN, per-arrival decisions, deterministic upper/lower PPO, "
        f"referencePPO, evaluation Greedy OP relocation {swap[0]}/{swap[1]}, and no Gantt output. "
        "Training YAMLs keep the legacy swap settings at 0/0 (search disabled). Runs are sequential. "
        f"{reused_count} cases without any requested/executed Greedy action reuse prior results; "
        "their original runtime, logs and search settings are retained. "
        "Greedy_Swap_* columns are legacy budget names; Local_Search_Operator identifies relocation.\n\n"
        "S=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD. Five OBJ columns cross-score every method. "
        "Configured_OBJ is specific to the run's YAML and must not be compared across different weights. "
        f"Buffer reward mode: {manifest['protocol'].get('buffer_reward_mode', 'production_scaled')}; "
        "zero disables the buffer penalty for every method; production_scaled uses .01 times the production ratio. "
        "Buffer penalties are outside OBJ.\n\n"
        "HOLD_Count/PPO_Count/Greedy_Count count requested choices. Executed_* counts include "
        "the last-event HOLD-to-PPO override. Terminal_Flush_Count records extra residual-buffer cleanup. "
        "Stability metrics sum release changes, including terminal cleanup.\n\n"
        "summary_statistics.csv has numeric mean and population std; comparison_table.csv formats mean (std). "
        "all_step_results.csv contains all STEP records; original per-run logs also retain INIT/FLUSH/END. "
        "MK_Before is reconstructed from STEP Time and Raw_Max_Load at CSV precision. ASD is not rescaled. "
        "All methods for a seed must have identical environment-file hashes. "
        "These are five test instances of one training seed, not repeated independent training.\n",
        encoding="utf-8")
    for row in summary:
        print(f"[SUMMARY] {row['Method']}: P={row['Performance_Cost_Mean']:.2f} S={row['Stability_Cost_Mean']:.2f} "
              f"OBJ50={row['OBJ_S050_P050_Mean']:.2f} H/P/G="
              f"{row['HOLD_Count_Mean']:.1f}/{row['PPO_Count_Mean']:.1f}/{row['Greedy_Count_Mean']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "analysis_results" / "sensitivity_baseline_5s_relocation50x50_20261014")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    parser.add_argument("--horizon", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--buffer-reward-mode", choices=("production_scaled", "zero"),
                        default="production_scaled")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--greedy-relocation-candidates", "--greedy-swap-candidates",
                        dest="greedy_swap_candidates", type=int, default=50)
    parser.add_argument("--greedy-relocation-passes", "--greedy-swap-passes",
                        dest="greedy_swap_passes", type=int, default=50)
    parser.add_argument("--reuse-results-from", type=Path,
                        help="Reuse only cases with no Greedy actions from a matching prior experiment")
    args = parser.parse_args()
    if args.horizon < 1 or len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("Use a positive horizon and unique seeds")
    if args.greedy_swap_candidates < 0 or args.greedy_swap_passes < 0:
        parser.error("Relocation candidates and passes must be nonnegative")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Evaluation methods must be unique")
    methods = {method: METHODS[method] for method in args.methods}
    values, paths, fingerprints = load_inputs(args.seeds, methods, args.buffer_reward_mode)
    print("[PREFLIGHT] Required complete training logs and three-action checkpoints verified; test seeds do not overlap training.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    protocol = {"seeds": args.seeds, "horizon": args.horizon, "device": args.device,
                "methods": methods, "decision_interval": 1,
                "buffer_reward_mode": args.buffer_reward_mode,
                "greedy_local_search": "relocation",
                "greedy_swap": [args.greedy_swap_candidates, args.greedy_swap_passes]}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["inputs_sha256"] != fingerprints or previous["protocol"] != protocol:
            raise RuntimeError("Inputs/protocol changed; use a new output root")
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Output directory is not empty; use a new output root")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "yaml_configs": values,
            "runner_sha256": sha256(__file__)}, indent=2), encoding="utf-8")
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path) if results_path.exists() else []
    validate_results(rows, args.seeds, args.horizon, methods=methods)
    if args.report_only:
        create_reports(root, rows, args.seeds, args.horizon)
        return
    if rows and not args.resume:
        raise FileExistsError("Results already exist; use --resume")
    if args.reuse_results_from is not None:
        source_root = args.reuse_results_from.resolve()
        if source_root == root:
            raise ValueError("Reuse source must be a different output directory")
        source_manifest = json.loads((source_root / "manifest.json").read_text(encoding="utf-8"))
        source_protocol = {**source_manifest["protocol"], "greedy_swap": protocol["greedy_swap"]}
        if source_manifest["inputs_sha256"] != fingerprints or source_protocol != protocol:
            raise ValueError("Reuse source differs beyond evaluation swap settings")
        source_csv = source_root / "all_seed_results.csv"
        source_rows = read_csv(source_csv)
        validate_results(source_rows, args.seeds, args.horizon, complete=True, methods=methods)
        completed = {(row["Method_Key"], int(row["Seed"])) for row in rows}
        reused = reusable_non_greedy_rows(source_rows, source_csv, source_manifest["protocol"]["greedy_swap"])
        rows.extend(row for row in reused if (row["Method_Key"], int(row["Seed"])) not in completed)
        validate_results(rows, args.seeds, args.horizon, methods=methods)
        write_csv(results_path, rows)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["reuse_source"] = {"results_path": str(source_csv), "results_sha256": sha256(source_csv)}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[REUSE] {sum(row.get('Result_Source') == 'reused_no_greedy' for row in rows)} cases without Greedy retained", flush=True)
    hrl_main, configs = import_project_modules(paths["s050p050"], args.device)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    completed = {(row["Method_Key"], int(row["Seed"])) for row in rows}
    for method in args.methods:
        for seed in args.seeds:
            if (method, seed) in completed:
                continue
            print(f"[RUN {len(rows)+1}/{len(methods)*len(args.seeds)}] {method}/s{seed}", flush=True)
            row = run_case(hrl_main, configs, base, values[method], paths[method], root, method, seed, args.horizon,
                           args.greedy_swap_candidates, args.greedy_swap_passes)
            validate_results([*rows, row], args.seeds, args.horizon, methods=methods)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] {method}/s{seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"S={row['Stability_Cost']:.2f} P={row['Performance_Cost']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for path, expected_hash in fingerprints.items():
        if sha256(ROOT / path) != expected_hash:
            raise RuntimeError(f"Input changed during evaluation: {path}")
    if len(rows) == len(methods) * len(args.seeds):
        create_reports(root, rows, args.seeds, args.horizon)
    print(f"[RESULTS] {results_path} ({len(rows)} cases)", flush=True)


if __name__ == "__main__":
    main()
