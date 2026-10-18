"""Fixed ordinary-buffer-slack release thresholds with lower PPO full rescheduling."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, TABLE_LABELS, check_close, import_project_modules,
    inspect_run, read_csv, run_case, sha256, validate_results, write_csv,
)

DEFAULT_SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
DEFAULT_OUTPUT = ROOT / "analysis_results/slack_threshold_PPO_baseline_5s_20261015"
DEFAULT_THRESHOLDS = (50.0, 100.0, 150.0, -50.0, -100.0, -150.0)


def cutoff_key(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Threshold must be finite")
    return "slack_lt_" + format(value, "+g").replace("+", "p").replace("-", "m").replace(".", "d")


def label_result(row, threshold, source_csv=""):
    return {**row, "Method_Key": cutoff_key(threshold),
            "Method": f"Ordinary slack < {float(threshold):g} or no future work -> PPO",
            "Slack_Threshold": float(threshold), "OBJ": float(row["OBJ_S050_P050"]),
            "Gate_Policy": "slack_threshold", "Upper_Checkpoint_Used": False,
            "Local_Search_Operator": "not_used", "Greedy_Swap_Candidates": 0,
            "Greedy_Swap_Passes": 0,
            "Result_Source": "reused_threshold_zero" if source_csv else "simulated",
            "Source_Result_CSV": str(source_csv)}


def load_reference(source, seeds):
    manifest_path = source / "manifest.json"
    historical = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = historical["protocol"]
    if protocol["device"] != "cpu" or protocol["decision_interval"] != 1:
        raise ValueError("Expected CPU per-arrival reference evaluation")
    values = copy.deepcopy(historical["yaml_configs"]["slack0"])
    values["hl_gate_policy"] = "slack_threshold"
    values["hl_buffer_slack_release_threshold"] = 0.0
    check_close(values["hl_obj_stability_coef"], .5, "SC ratio")
    check_close(values["hl_obj_performance_coef"], .5, "P ratio")
    fingerprints = {}
    for name in CORE_FILES:
        fingerprint = sha256(ROOT / name)
        if historical["inputs_sha256"].get(name) != fingerprint:
            raise ValueError(f"Reference core implementation differs: {name}")
        fingerprints[name] = fingerprint
    lower = ROOT / values["ll_ppo_model_path"]
    lower_key = str(lower.relative_to(ROOT))
    if sha256(lower) != historical["inputs_sha256"][lower_key]:
        raise ValueError("Lower PPO checkpoint changed")
    source_csv = source / "all_seed_results.csv"
    selected = [row for row in read_csv(source_csv)
                if row["Method_Key"] == "slack0" and int(row["Seed"]) in seeds]
    horizon = int(values["event_horizon"])
    validate_results(selected, seeds, horizon, complete=True, methods={"slack0": "Reference"})
    for row in selected:
        if int(row["Greedy_Count"]) or int(row["Executed_Greedy_Count"]) or row["Checkpoint_Path"]:
            raise ValueError("Reference must be a fixed PPO release rule, not an upper policy")
    config_path = Path(selected[0]["Config_Path"])
    for path in (lower, source_csv, manifest_path, config_path, Path(__file__),
                 ROOT / "analysis/run_baseline_sensitivity.py", ROOT / "analysis/run_mch2_r3_comparison.py"):
        fingerprints[str(path.resolve())] = sha256(path)
    return values, config_path, fingerprints, [label_result(row, 0, source_csv) for row in selected]


def validate_sweep(rows, seeds, thresholds, horizon, complete=False):
    expected = {(cutoff_key(t), seed) for t in thresholds for seed in seeds}
    actual = [(row["Method_Key"], int(row["Seed"])) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) - expected:
        raise ValueError("Duplicate or unexpected threshold/seed results")
    if complete and set(actual) != expected:
        raise ValueError(f"Expected {len(expected)} results, got {len(actual)}")
    hashes = {}
    for threshold in thresholds:
        group = [row for row in rows if row["Method_Key"] == cutoff_key(threshold)]
        validate_results([{**row, "Method_Key": "slack0"} for row in group], seeds, horizon,
                         complete=complete, methods={"slack0": "PPO release rule"})
        for row in group:
            if float(row["Slack_Threshold"]) != threshold or row["Checkpoint_Path"]:
                raise ValueError("Rule threshold or upper-policy metadata mismatch")
            if row["Gate_Policy"] != "slack_threshold" or int(row["Greedy_Count"]) != 0:
                raise ValueError("Unexpected scheduling policy")
            check_close(row["OBJ"], .5 * (float(row["Performance_Cost"]) + float(row["Stability_Cost"])), "OBJ")
            seed = int(row["Seed"])
            if hashes.setdefault(seed, row["Environment_SHA256"]) != row["Environment_SHA256"]:
                raise ValueError("Thresholds used different baseline instances")


def create_reports(root, rows, seeds, thresholds, horizon):
    validate_sweep(rows, seeds, thresholds, horizon, complete=True)
    metrics = (*METRICS, "OBJ")
    numeric, formatted = [], []
    labels = {**TABLE_LABELS, "Stability_Cost": "SC"}
    for threshold in thresholds:
        group = [row for row in rows if row["Method_Key"] == cutoff_key(threshold)]
        summary = {"Slack_Threshold": threshold, "Seeds": len(group)}
        table = {"Ordinary_Slack_Threshold": f"<{threshold:g}", "Method": "PPO full reschedule"}
        for field in metrics:
            data = [float(row[field]) for row in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            summary[field + "_Mean"], summary[field + "_Std"] = mean, std
            table[labels.get(field, field)] = f"{mean:.2f}({std:.2f})"
        numeric.append(summary)
        formatted.append(table)
    write_csv(root / "summary_statistics.csv", numeric)
    write_csv(root / "comparison_table.csv", formatted)
    baseline = {int(row["Seed"]): row for row in rows if float(row["Slack_Threshold"]) == 0}
    paired = []
    for row in rows:
        if float(row["Slack_Threshold"]) == 0:
            continue
        reference = baseline[int(row["Seed"])]
        paired.append({"Slack_Threshold": row["Slack_Threshold"], "Seed": row["Seed"],
            **{"Delta_" + field: float(row[field]) - float(reference[field]) for field in metrics},
            "OBJ_Improvement_Pct": 100 * (1 - float(row["OBJ"]) / float(reference["OBJ"]))})
    write_csv(root / "paired_differences.csv", paired)
    traces = []
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, "slack0")
        traces.extend({"Slack_Threshold": row["Slack_Threshold"], "Method_Key": row["Method_Key"],
                       "Seed": row["Seed"], **step} for step in steps)
    write_csv(root / "all_step_results.csv", traces)
    (root / "README.md").write_text(
        "# Fixed ordinary-slack thresholds with PPO full rescheduling\n\n"
        f"Baseline seeds {seeds}; {horizon} arrivals per simulation. "
        f"{(len(thresholds)-1)*len(seeds)} new cases and {len(seeds)} reused threshold-zero cases. "
        "No upper PPO decisions, no Greedy, no relocation, no retraining, and no Gantt output.\n\n"
        "At each arrival: if the buffer is nonempty and (minimum ordinary buffer slack < threshold "
        "OR any machine has no unstarted operation remaining), release the buffer and use the same "
        "lower referencePPO for full rescheduling from now. Otherwise HOLD. A running operation alone "
        "does not count as future unstarted work. Preserve the existing final-event override and "
        "residual-buffer flush. Slack uses due date minus current time minus estimated remaining "
        "processing work, NOT the machine-tail reference. Only the existing release threshold changes.\n\n"
        "SC=.001*ASD+.1*Flip+2*MCh, summed over releases including terminal cleanup; "
        "P=.5*MK+.5*TD; OBJ=.5*SC+.5*P. Raw metrics and all five sensitivity OBJ scores are retained. "
        "Tables use mean(population std). Paired deltas are threshold minus zero; positive "
        "OBJ_Improvement_Pct is better. Requested action counts and executed counts are separate. "
        "Threshold zero keeps its original log paths and runtime, with explicit provenance. "
        "One CPU process and one Torch thread, deterministic lower PPO with rollout K=1. "
        "HRL_MAIN executes every simulation; training YAMLs and production defaults are unchanged.\n",
        encoding="utf-8")
    reference_obj = numeric[0]["OBJ_Mean"]
    for row in numeric:
        print(f"[SUMMARY] slack <{row['Slack_Threshold']:g}: OBJ={row['OBJ_Mean']:.2f} "
              f"TD={row['Tardiness_Mean']:.2f} SC={row['Stability_Cost_Mean']:.2f} "
              f"improvement={100*(1-row['OBJ_Mean']/reference_obj):+.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use unique seeds")
    if not args.thresholds or any(not math.isfinite(t) or t == 0 for t in args.thresholds):
        parser.error("Use finite nonzero thresholds; zero is reused automatically")
    if len(args.thresholds) != len(set(args.thresholds)):
        parser.error("Use unique thresholds")
    values, config_path, fingerprints, reference = load_reference(args.source_root.resolve(), args.seeds)
    thresholds = [0.0, *args.thresholds]
    horizon = int(values["event_horizon"])
    protocol = {"seeds": args.seeds, "ordinary_slack_thresholds": thresholds, "horizon": horizon,
                "device": "cpu", "decision_interval": 1, "gate_policy": "slack_threshold",
                "lower_method": "ppo_reschedule", "upper_checkpoint_used": False,
                "machine_without_future_work_fallback": True, "reference_threshold": 0}
    print(f"[PREFLIGHT] {len(reference)} threshold-zero PPO-rule cases verified; "
          f"{len(args.thresholds)*len(args.seeds)} new ordinary-slack cases requested", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol or manifest["inputs_sha256"] != fingerprints:
            raise ValueError("Inputs changed; choose a new output directory")
        if not (args.resume or args.report_only):
            raise FileExistsError("Existing experiment; use --resume or a new directory")
    else:
        if args.resume or args.report_only or (root.exists() and any(root.iterdir())):
            raise FileExistsError("Expected a new empty experiment directory")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "simulation_config": values,
            "source_root": str(args.source_root.resolve())}, indent=2), encoding="utf-8")
        write_csv(root / "all_seed_results.csv", reference)
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path)
    validate_sweep(rows, args.seeds, thresholds, horizon)
    if args.report_only:
        create_reports(root, rows, args.seeds, thresholds, horizon)
        return
    hrl_main, configs = import_project_modules(config_path, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    completed = {(row["Method_Key"], int(row["Seed"])) for row in rows}
    for threshold in args.thresholds:
        for seed in args.seeds:
            if (cutoff_key(threshold), seed) in completed:
                continue
            print(f"[RUN {len(rows)-len(reference)+1}/{len(args.thresholds)*len(args.seeds)}] "
                  f"ordinary slack <{threshold:g}/seed{seed}", flush=True)
            result = run_case(hrl_main, configs, base, values, config_path,
                              root / cutoff_key(threshold), "slack0", seed, horizon, 0, 0,
                              slack_threshold=threshold)
            row = label_result(result, threshold)
            validate_sweep([*rows, row], args.seeds, thresholds, horizon)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] <{threshold:g}/s{seed} MK={row['Makespan']:.2f} "
                  f"TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} OBJ={row['OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed during evaluation: {name}")
    create_reports(root, rows, args.seeds, thresholds, horizon)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
