"""Evaluate newly trained S70/P30 and S30/P70, reusing verified tuned S50/P50."""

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
    inspect_run, read_csv, run_case, sha256, validate_results, write_csv,
)
from analysis.run_trained_greedy_min1 import audit_native_selection

OLD = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
FIFTY = ROOT / "analysis_results/min1_g1_mb200_vs_previous_5s_20261017"
OUTPUT = ROOT / "analysis_results/tuned_sensitivity_3ratios_5s_20261018"
SEEDS = [1, 2, 3, 4, 5]
RATIOS = {"s070p030": (70, 30), "s050p050": (50, 50), "s030p070": (30, 70)}
NEW_METHODS = {k: k for k in ("s070p030", "s030p070")}
VARYING = {"hl_obj_stability_coef", "hl_obj_performance_coef", "hl_td_reward_coef",
           "hl_mk_reward_coef", "hl_stability_reward_coef", "hl_ppo_model_path", "hl_ppo_name"}


def load_inputs():
    prior = json.loads((FIFTY / "manifest.json").read_text(encoding="utf-8"))
    historical = json.loads((OLD / "manifest.json").read_text(encoding="utf-8"))
    baseline = prior["config_snapshot"]
    fingerprints = {}
    for name in CORE_FILES:
        fingerprints[name] = sha256(ROOT / name)
        if fingerprints[name] != prior["inputs_sha256"][name]:
            raise ValueError(f"Core implementation changed since tuned 50/50: {name}")
    configs, paths = {}, {}
    import torch
    for method, (s, p) in RATIOS.items():
        path = ROOT / "yaml_config" / f"HLPPO_baseline_S{s:03d}_P{p:03d}.yml"
        if method == "s050p050" and not path.exists():
            archived = list(ROOT.glob("*/HLPPO_baseline_S050_P050.yml"))
            if len(archived) != 1:
                raise ValueError("Expected one archived 50/50 YAML for cached-result verification")
            path = archived[0]
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if {k: v for k, v in values.items() if k not in VARYING} != {k: v for k, v in baseline.items() if k not in VARYING}:
            raise ValueError(f"Hyperparameters or environment differ: {method}")
        for field, expected in (("hl_obj_stability_coef", s/100), ("hl_obj_performance_coef", p/100),
                                ("hl_td_reward_coef", .25*p/100), ("hl_mk_reward_coef", .25*p/100),
                                ("hl_stability_reward_coef", .01*s/100)):
            check_close(values[field], expected, field)
        checkpoint = ROOT / values["hl_ppo_model_path"]
        backup = ROOT / "trained_weights/high_level/backups" / f"HLPPO_baseline_S{s:03d}_P{p:03d}_bufP_before_min1_g1_mb200_20261017.pth"
        original_path = historical["yaml_configs"][method]["hl_ppo_model_path"]
        if sha256(backup) != historical["inputs_sha256"][original_path]:
            raise ValueError(f"Original backup does not match historical evaluation: {method}")
        if sha256(checkpoint) == sha256(backup):
            raise ValueError(f"Checkpoint has not been replaced by retraining: {method}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["policy_head.weight"].shape[0] != 3:
            raise ValueError("Expected HOLD/PPO/Greedy checkpoint")
        log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
        metadata = log.with_name(f"time_{values['hl_ppo_name']}.txt")
        training = dict(line.split("=", 1) for line in metadata.read_text(encoding="utf-8").splitlines() if "=" in line)
        for key, expected in {"updates": 300, "hl_ppo_gamma": 1, "hl_ppo_minibatch_size": 200,
                              "hl_ppo_update_epochs": 3, "hl_ppo_num_envs": 10, "hl_ppo_instance_episodes": 10}.items():
            if float(training[key]) != expected:
                raise ValueError(f"Incomplete or incompatible training: {method}/{key}")
        if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 301)):
            raise ValueError(f"Incomplete training log: {method}")
        if method == "s050p050" and sha256(checkpoint) != prior["inputs_sha256"][baseline["hl_ppo_model_path"]]:
            raise ValueError("Renamed 50/50 checkpoint does not match cached results")
        for item in (path, checkpoint, backup, log, metadata, ROOT / values["ll_ppo_model_path"]):
            fingerprints[str(item)] = sha256(item)
        if sha256(ROOT / values["ll_ppo_model_path"]) != prior["inputs_sha256"][values["ll_ppo_model_path"]]:
            raise ValueError("Lower checkpoint changed")
        configs[method], paths[method] = values, path
    training_seeds = {int(baseline["hl_ppo_train_seed"]) + i*100_000 + j for i in range(10) for j in range(32)}
    if training_seeds.intersection(SEEDS):
        raise ValueError("Test seeds overlap training instances")
    old = [r for r in read_csv(OLD / "all_seed_results.csv") if r["Method_Key"] in RATIOS]
    fifty = read_csv(FIFTY / "all_seed_results.csv")
    validate_results(old, SEEDS, 160, complete=True, methods=RATIOS)
    validate_results(fifty, SEEDS, 160, complete=True, methods={"s050p050": "50/50"})
    for row in fifty:
        row.update(Source_Checkpoint_Path=row["Checkpoint_Path"],
                   Checkpoint_Path=str(ROOT / configs["s050p050"]["hl_ppo_model_path"]),
                   Result_Source="reused_verified_renamed_checkpoint",
                   Source_Result_CSV=str(FIFTY / "all_seed_results.csv"))
    for path in (Path(__file__), ROOT / "analysis/run_trained_greedy_min1.py",
                 ROOT / "analysis/run_baseline_sensitivity.py", ROOT / "analysis/run_mch2_r3_comparison.py",
                 OLD / "all_seed_results.csv", OLD / "manifest.json",
                 FIFTY / "all_seed_results.csv", FIFTY / "manifest.json"):
        fingerprints[str(path)] = sha256(path)
    return configs, paths, fingerprints, old, fifty


def validate(rows, old, complete=False):
    validate_results(rows, SEEDS, 160, complete=complete, methods=NEW_METHODS)
    for row in rows:
        reference = next(r for r in old if (r["Method_Key"], int(r["Seed"])) == (row["Method_Key"], int(row["Seed"])))
        if row["Environment_SHA256"] != reference["Environment_SHA256"]:
            raise ValueError("Paired environment differs")
        calls = read_csv(row["Selection_Audit_Path"]) if int(row["Executed_Greedy_Count"]) else []
        if len(calls) != int(row["Executed_Greedy_Count"]) or any(int(c["Selected_Count"]) != 1 for c in calls):
            raise ValueError("Actual Greedy release does not match one-job contract")


def report(rows, old, fifty):
    validate(rows, old, complete=True)
    new = [*rows, *fifty]
    validate_results(new, SEEDS, 160, complete=True, methods=RATIOS)
    numeric, table, paired, steps = [], [], [], []
    for method, (s, p) in RATIOS.items():
        for version, records in (("Original max5 gamma.995 MB800", old), ("Tuned min1 gamma1 MB200", new)):
            group = [r for r in records if r["Method_Key"] == method]
            summary = {"Ratio_SC_P": f"{s/100:.1f}:{p/100:.1f}", "Version": version, "Method_Key": method}
            pretty = dict(summary)
            for metric in (*METRICS, "Configured_OBJ"):
                data = [float(r[metric]) for r in group]
                mean, std = statistics.fmean(data), statistics.pstdev(data)
                summary[metric+"_Mean"], summary[metric+"_Std"] = mean, std
                pretty["OBJ" if metric == "Configured_OBJ" else TABLE_LABELS.get(metric, metric)] = f"{mean:.2f}({std:.2f})"
            numeric.append(summary)
            table.append(pretty)
        for row in [r for r in new if r["Method_Key"] == method]:
            reference = next(r for r in old if r["Method_Key"] == method and int(r["Seed"]) == int(row["Seed"]))
            paired.append({"Ratio_SC_P": f"{s/100:.1f}:{p/100:.1f}", "Method_Key": method, "Seed": row["Seed"],
                           "Old_OBJ": reference["Configured_OBJ"], "New_OBJ": row["Configured_OBJ"],
                           "OBJ_Improvement_Pct": 100*(1-float(row["Configured_OBJ"])/float(reference["Configured_OBJ"])),
                           **{"Delta_"+key: float(row[key])-float(reference[key]) for key in METRICS}})
            events, _, _, _ = inspect_run(row["Output_Dir"], 160, method)
            steps.extend({"Method_Key": method, "Seed": row["Seed"], **event} for event in events)
    common = list(rows[0]) + [k for k in fifty[0] if k not in rows[0]]
    write_csv(OUTPUT / "all_seed_results.csv", [{key: row.get(key, "") for key in common} for row in new])
    write_csv(OUTPUT / "summary_statistics.csv", numeric)
    write_csv(OUTPUT / "comparison_table.csv", table)
    write_csv(OUTPUT / "paired_differences.csv", paired)
    write_csv(OUTPUT / "all_step_results.csv", steps)
    for row in table:
        print({key: row[key] for key in ("Ratio_SC_P", "Version", "MK", "TD", "S", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    values, paths, fingerprints, old, fifty = load_inputs()
    print("[PREFLIGHT] Two new models completed 300 updates; backups and renamed 50/50 verified.", flush=True)
    if args.preflight:
        return
    manifest = {"config_snapshots": values, "inputs_sha256": fingerprints,
                "protocol": {"seeds": SEEDS, "horizon": 160, "device": "cpu", "decision_interval": 1,
                             "relocation": [50, 50], "new_methods": list(NEW_METHODS), "reused": "s050p050"}}
    if args.resume:
        prior = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        if any(prior[k] != manifest[k] for k in manifest):
            raise ValueError("Inputs changed; cannot resume")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        write_csv(OUTPUT / "original_reference_results.csv", old)
        write_csv(OUTPUT / "reused_tuned_5050.csv", fifty)
        (OUTPUT / "README.md").write_text(
            "# Tuned baseline sensitivity: S70/P30, S50/P50, S30/P70\n\n"
            "Ten new simulations (70/30 and 30/70, five Baseline seeds each), plus five verified cached tuned 50/50 runs. "
            "Compare against fifteen cached original HRL runs on identical instances. "
            "Original: Greedy tail slack<0, max5; gamma=.995, minibatch=800. "
            "Tuned: single smallest-tail-slack job regardless of sign; gamma=1, minibatch=200. "
            "Both use 300 updates, 10 envs and training search disabled. Evaluation uses per-arrival deterministic "
            "HRL_MAIN, 160 arrivals, referencePPO, relocation 50x50, CPU with one Torch thread. "
            "Original model backups are matched to old manifests. Renamed tuned 50/50 is matched by hash. "
            "Original CSV checkpoint paths now refer to overwritten filenames; use backup checkpoints for reproductions. "
            "SC=.001*ASD+.1*Flip+2*MCh; P=.5*(MK+TD); OBJ=S_ratio*SC+P_ratio*P. "
            "Only compare matching OBJ ratios. Tables use mean(population std); paired deltas are new minus old. "
            "The experiment changes both admission semantics and hyperparameters; it does not isolate gamma. "
            "One training seed per model. Requested action counts exclude initialization/extra terminal cleanup. "
            "Cleanup metrics may be included in the last STEP without standalone FLUSH rows. "
            "No training, source/YAML/weight edits, or plots.\n", encoding="utf-8")
    result_path = OUTPUT / "new_simulations.csv"
    rows = read_csv(result_path) if result_path.exists() else []
    validate(rows, old)
    hrl_main, configs = import_project_modules(paths["s070p030"], "cpu")
    import torch
    import hrl_orchestrator
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    for method in NEW_METHODS:
        for seed in SEEDS:
            if (method, seed) in {(r["Method_Key"], int(r["Seed"])) for r in rows}:
                continue
            print(f"[RUN {len(rows)+1}/10] {method} seed={seed}", flush=True)
            audit = []
            with audit_native_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
                row = run_case(hrl_main, configs, base, values[method], paths[method], OUTPUT, method, seed, 160, 50, 50)
            path = OUTPUT / "selection_audits" / f"{method}_s{seed}.csv"
            write_csv(path, audit)
            row.update(Selection_Audit_Path=str(path), Greedy_Positive_Slack_Jobs=sum(c["Selected_Positive"] for c in audit))
            validate([*rows, row], old)
            rows.append(row)
            write_csv(result_path, rows)
            print(f"[DONE] {method} seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed: {name}")
    report(rows, old, fifty)
    print(f"[RESULTS] {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
