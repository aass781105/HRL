"""Evaluate the trained buffer=0 control against the original buffer=.01 model."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, TABLE_LABELS, check_close, import_project_modules,
    inspect_run, read_csv, run_case, sha256, unique_file, validate_results, write_csv,
)

METHODS = {"with_buf": "HRL Rbuf=.01", "without_buf": "HRL Rbuf=0"}
SOURCE_MANIFEST = ROOT / "analysis_results/sensitivity_baseline_5s_20261014/manifest.json"
CONTROL_YAML = ROOT / "yaml_config/HLPPO_baseline_S050_P050_buf0.yml"
EXTRA_METRICS = ("OBJ", "OBJ_Plus_S", "Buffer_Before_Mean", "Buffer_Before_Max", "Buffer_After_Mean")


def validate_model_configs(with_buffer, without_buffer):
    allowed = {"hl_buffer_penalty_coef", "hl_ppo_name", "hl_ppo_model_path"}
    differences = {key for key in set(with_buffer) | set(without_buffer)
                   if with_buffer.get(key) != without_buffer.get(key)}
    if differences - allowed:
        raise ValueError(f"Models differ beyond buffer reward and output names: {differences - allowed}")
    for values in (with_buffer, without_buffer):
        if values["hl_action_mode"] != "lower_methods" or values["hl_env_scenario"] != "baseline":
            raise ValueError("Expected baseline three-action training")
        if (values["greedy_swap_candidates"], values["greedy_swap_passes"]) != (0, 0):
            raise ValueError("Training search should have been disabled")
        check_close(values["hl_obj_stability_coef"], .5, "S ratio")
        check_close(values["hl_obj_performance_coef"], .5, "P ratio")
    check_close(with_buffer["hl_buffer_penalty_coef"], .01, "with-buffer coefficient")
    check_close(without_buffer["hl_buffer_penalty_coef"], 0, "without-buffer coefficient")


def load_models(seeds):
    import torch

    historical = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    values = {"with_buf": historical["yaml_configs"]["s050p050"],
              "without_buf": yaml.safe_load(CONTROL_YAML.read_text(encoding="utf-8-sig"))}
    validate_model_configs(values["with_buf"], values["without_buf"])
    fingerprints = {str(path.relative_to(ROOT)): sha256(path)
                    for path in (SOURCE_MANIFEST, CONTROL_YAML, Path(__file__))}
    training_seeds, shapes = set(), None
    for method, config in values.items():
        weight = ROOT / config["hl_ppo_model_path"]
        state = torch.load(weight, map_location="cpu", weights_only=True)
        current_shapes = {key: tuple(tensor.shape) for key, tensor in state.items()}
        if state["policy_head.weight"].shape[0] != 3 or (shapes is not None and shapes != current_shapes):
            raise ValueError("Upper checkpoints must share the same three-action architecture")
        shapes = current_shapes
        if method == "with_buf":
            original_hash = next(value for key, value in historical["inputs_sha256"].items()
                                 if Path(key) == Path(config["hl_ppo_model_path"]))
            if sha256(weight) != original_hash:
                raise ValueError("Original with-buffer checkpoint has changed")
        log = ROOT / "train_log/high_level" / f"train_log_{config['hl_ppo_name']}.csv"
        updates = int(config["hl_ppo_updates"])
        if [int(row["Update"]) for row in read_csv(log)] != list(range(1, updates + 1)):
            raise ValueError(f"Incomplete training log: {log}")
        time_log = log.with_name(f"time_{config['hl_ppo_name']}.txt")
        metadata = dict(line.split("=", 1) for line in time_log.read_text().splitlines() if "=" in line)
        for key in ("hl_ppo_num_envs", "hl_ppo_instance_episodes", "hl_ppo_update_epochs"):
            if int(metadata[key]) != int(config[key]):
                raise ValueError(f"Training metadata mismatch: {key}")
        if int(metadata["updates"]) != updates:
            raise ValueError("Training metadata is incomplete")
        for slot in range(int(config["hl_ppo_num_envs"])):
            start = int(config["hl_ppo_train_seed"]) + slot * 100_000
            training_seeds.update(range(start, start + updates // int(config["hl_ppo_instance_episodes"]) + 2))
        for path in (weight, log, time_log, ROOT / config["ll_ppo_model_path"]):
            fingerprints[str(path.relative_to(ROOT))] = sha256(path)
    if training_seeds.intersection(seeds):
        raise ValueError("Test seeds overlap training instances")
    for name in (*CORE_FILES, "analysis/run_baseline_sensitivity.py", "analysis/run_mch2_r3_comparison.py"):
        fingerprints[name] = sha256(ROOT / name)
    return values, fingerprints


def validate_comparison(rows, seeds, horizon, complete=False):
    expected = {(method, seed) for method in METHODS for seed in seeds}
    keys = [(row["Method_Key"], int(row["Seed"])) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) - expected or (complete and set(keys) != expected):
        raise ValueError("Incomplete, duplicate or unexpected comparison cases")
    for method in METHODS:
        group = [{**row, "Method_Key": "s050p050"} for row in rows if row["Method_Key"] == method]
        validate_results(group, seeds, horizon)
    hashes = {}
    for row in rows:
        if hashes.setdefault(int(row["Seed"]), row["Environment_SHA256"]) != row["Environment_SHA256"]:
            raise ValueError("Paired test environments differ")
        check_close(row["OBJ"], .5 * (float(row["Performance_Cost"]) + float(row["Stability_Cost"])), "OBJ")
        check_close(row["OBJ_Plus_S"], 2 * float(row["OBJ"]), "P+S")
        if row["Local_Search_Operator"] != "relocation":
            raise ValueError("Expected relocation, not swap")
        if (int(row["Greedy_Swap_Candidates"]), int(row["Greedy_Swap_Passes"])) != (50, 50):
            raise ValueError("Expected 50/50 evaluation search budget")


def report(root, rows, seeds, horizon):
    validate_comparison(rows, seeds, horizon, complete=True)
    metrics = (*METRICS, *EXTRA_METRICS)
    summary, table = [], []
    for method, label in METHODS.items():
        group = [row for row in rows if row["Method_Key"] == method]
        numeric = {"Method_Key": method, "Method": label, "Seeds": len(group)}
        formatted = {"Method": label}
        for metric in metrics:
            data = [float(row[metric]) for row in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            numeric[metric + "_Mean"], numeric[metric + "_Std"] = mean, std
            formatted[TABLE_LABELS.get(metric, metric)] = f"{mean:.2f} ({std:.2f})"
        summary.append(numeric)
        table.append(formatted)
    write_csv(root / "summary_statistics.csv", summary)
    write_csv(root / "comparison_table.csv", table)
    deltas = []
    for seed in seeds:
        pair = {row["Method_Key"]: row for row in rows if int(row["Seed"]) == seed}
        deltas.append({"Seed": seed, **{
            "Delta_" + metric: float(pair["without_buf"][metric]) - float(pair["with_buf"][metric])
            for metric in metrics}})
    write_csv(root / "paired_differences.csv", deltas)
    traces = []
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s050p050")
        traces.extend({"Method_Key": row["Method_Key"], "Seed": row["Seed"], **step} for step in steps)
    write_csv(root / "all_step_results.csv", traces)
    (root / "README.md").write_text(
        "# Buffer reward comparison\n\n"
        f"Baseline seeds {seeds}, {horizon} arrivals each; both models rerun through HRL_MAIN. "
        "One CPU process; deterministic upper/lower PPO, referencePPO, per-arrival decisions, "
        "OP relocation 50 candidates / 50 passes. Old future operations may advance, while "
        "started operations, old machine assignments and old relative machine order stay fixed. "
        "Lower search score is MK+TD. No Gantt output.\n\n"
        "With-buffer model: HLPPO_baseline_S050_P050.pth (training coefficient .01), "
        "recovered from the previous manifest, not the untrained _bufP (.005) variant. "
        "Without-buffer model: HLPPO_baseline_S050_P050_buf0.pth (coefficient 0). "
        "Saved training configs differ only in buffer coefficient and output names. "
        "Training-source revisions were not recorded; this comparison of one checkpoint per setting "
        "does not isolate a causal training effect or quantify retraining variance.\n\n"
        "S=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; OBJ=.5*S+.5*P. "
        "OBJ_Plus_S=P+S is also supplied for the historical table scale. "
        "Buffer penalty remains outside OBJ. Stability metrics sum all releases. "
        "Summary std uses population std. Paired deltas are without-buffer minus with-buffer. "
        "Requested action counts exclude last-event overrides; Executed_* includes them. "
        "Release_Count includes initialization. All per-run STEP/INIT/FLUSH/END logs are retained.\n",
        encoding="utf-8")
    for row in summary:
        print(f"[SUMMARY] {row['Method']} MK={row['Makespan_Mean']:.2f} TD={row['Tardiness_Mean']:.2f} "
              f"S={row['Stability_Cost_Mean']:.2f} OBJ={row['OBJ_Mean']:.2f} "
              f"H/P/G={row['HOLD_Count_Mean']:.1f}/{row['PPO_Count_Mean']:.1f}/{row['Greedy_Count_Mean']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "analysis_results/buf0_vs_buf001_relocation_5s_20261014")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique test seeds")
    values, fingerprints = load_models(args.seeds)
    print("[PREFLIGHT] Two complete 300-update checkpoints verified; buffer .01 versus 0; no seed overlap.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    horizon = int(values["without_buf"]["event_horizon"])
    protocol = {"seeds": args.seeds, "horizon": horizon, "device": args.device,
                "methods": METHODS, "decision_interval": 1, "local_search": "relocation",
                "candidates": 50, "passes": 50, "old_future_can_advance": True}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol or manifest["inputs_sha256"] != fingerprints:
            raise ValueError("Inputs/protocol changed; choose a new output root")
    else:
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "training_configs": values}, indent=2), encoding="utf-8")
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path) if results_path.exists() else []
    validate_comparison(rows, args.seeds, horizon)
    if args.report_only:
        report(root, rows, args.seeds, horizon)
        return
    if rows and not args.resume:
        raise FileExistsError("Results exist; use --resume")
    hrl_main, configs = import_project_modules(CONTROL_YAML, args.device)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    completed = {(row["Method_Key"], int(row["Seed"])) for row in rows}
    for method, label in METHODS.items():
        for seed in args.seeds:
            if (method, seed) in completed:
                continue
            print(f"[RUN {len(rows) + 1}/{2 * len(args.seeds)}] {label} seed={seed}", flush=True)
            row = run_case(hrl_main, configs, base, values[method], CONTROL_YAML,
                           root / method, "s050p050", seed, horizon)
            row.update(Method_Key=method, Method=label,
                       Training_Buffer_Coef=values[method]["hl_buffer_penalty_coef"],
                       Config_Source=str(SOURCE_MANIFEST) + ":yaml_configs.s050p050" if method == "with_buf" else str(CONTROL_YAML))
            row["Config_Path"] = row["Config_Source"]
            row["OBJ"] = row["Configured_OBJ"]
            row["OBJ_Plus_S"] = row["Performance_Cost"] + row["Stability_Cost"]
            steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s050p050")
            row["Buffer_Before_Mean"] = statistics.fmean(float(s["Buffer_Jobs_Before"]) for s in steps)
            row["Buffer_Before_Max"] = max(int(s["Buffer_Jobs_Before"]) for s in steps)
            row["Buffer_After_Mean"] = statistics.fmean(float(s["Buffer_Jobs_After"]) for s in steps)
            validate_comparison([*rows, row], args.seeds, horizon)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] {label} s{seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"S={row['Stability_Cost']:.2f} OBJ={row['OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for path, expected in fingerprints.items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Input changed during evaluation: {path}")
    report(root, rows, args.seeds, horizon)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
