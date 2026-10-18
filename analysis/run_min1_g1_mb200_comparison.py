"""Paired evaluation of tuned min1, untuned min1, and original max5 HRL."""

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
    CORE_FILES, METRICS, TABLE_LABELS, import_project_modules, inspect_run,
    read_csv, run_case, sha256, validate_results, write_csv,
)
from analysis.run_trained_greedy_min1 import audit_native_selection

PREVIOUS = ROOT / "analysis_results/trained_min1_S050_P050_5s_20261016"
ORIGINAL = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
CONFIG = ROOT / "yaml_config/HLPPO_baseline_S050_P050.yml"
OUTPUT = ROOT / "analysis_results/min1_g1_mb200_vs_previous_5s_20261017"
CHECKPOINT = "HLPPO_baseline_S050_P050_bufP_min1_g1_mb200.pth"
SEEDS = [1, 2, 3, 4, 5]
METHODS = {"s050p050": "HRL min1 gamma1 minibatch200"}


def load_inputs():
    prior = json.loads((PREVIOUS / "manifest.json").read_text(encoding="utf-8"))
    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected_changes = {"hl_ppo_gamma", "hl_ppo_minibatch_size", "hl_ppo_name", "hl_ppo_model_path"}
    before = prior["config_snapshot"]
    changed = {k for k in values.keys() | before.keys() if values.get(k) != before.get(k)}
    if changed != expected_changes or (values["hl_ppo_gamma"], values["hl_ppo_minibatch_size"]) != (1.0, 200):
        raise ValueError(f"Unexpected changes since untuned min1: {changed}")
    if Path(values["hl_ppo_model_path"]).name != CHECKPOINT:
        raise ValueError("Wrong tuned min1 checkpoint")
    if (values["greedy_buffer_selection"], values["greedy_max_orders_per_release"]) != ("min_tail_slack", 1):
        raise ValueError("Expected native single minimum-tail-slack admission")
    protocol = prior["protocol"]
    if (protocol["seeds"], protocol["horizon"], protocol["decision_interval"], protocol["relocation"]) != (SEEDS, 160, 1, [50, 50]):
        raise ValueError("Previous evaluation protocol differs")
    fingerprints = {}
    for name in CORE_FILES:
        fingerprints[name] = sha256(ROOT / name)
        if fingerprints[name] != prior["inputs_sha256"][name]:
            raise ValueError(f"Core code changed since untuned evaluation: {name}")
    refs = {
        "Original S50/P50 max5": [r for r in read_csv(ORIGINAL / "all_seed_results.csv") if r["Method_Key"] == "s050p050"],
        "Min1 before tuning": read_csv(PREVIOUS / "all_seed_results.csv"),
    }
    for group in refs.values():
        validate_results(group, SEEDS, 160, complete=True, methods=METHODS)
    for field in ("hl_ppo_model_path", "ll_ppo_model_path"):
        fingerprints[values[field]] = sha256(ROOT / values[field])
    for name in (values["ll_ppo_model_path"], before["hl_ppo_model_path"]):
        if sha256(ROOT / name) != prior["inputs_sha256"][name]:
            raise ValueError(f"Previously evaluated weights changed: {name}")
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    metadata = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    training = dict(line.split("=", 1) for line in metadata.read_text(encoding="utf-8").splitlines() if "=" in line)
    for key, value in {"updates": 300, "hl_ppo_gamma": 1, "hl_ppo_minibatch_size": 200,
                       "hl_ppo_update_epochs": 3, "hl_ppo_num_envs": 10}.items():
        if float(training[key]) != value:
            raise ValueError(f"Training metadata mismatch: {key}")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 301)):
        raise ValueError("Training log is incomplete")
    training_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + instance
                      for slot in range(10) for instance in range(32)}
    if training_seeds.intersection(SEEDS):
        raise ValueError("Test instances overlap training")
    import torch
    state = torch.load(ROOT / values["hl_ppo_model_path"], map_location="cpu", weights_only=True)
    if state["policy_head.weight"].shape[0] != 3:
        raise ValueError("Expected HOLD/PPO/Greedy checkpoint")
    for path in (CONFIG, log, metadata, Path(__file__), ROOT / "analysis/run_trained_greedy_min1.py",
                 ROOT / "analysis/run_baseline_sensitivity.py", ROOT / "analysis/run_mch2_r3_comparison.py",
                 PREVIOUS / "manifest.json", PREVIOUS / "all_seed_results.csv",
                 ORIGINAL / "manifest.json", ORIGINAL / "all_seed_results.csv"):
        fingerprints[str(path)] = sha256(path)
    return values, fingerprints, refs


def validate(rows, references, complete=False):
    validate_results(rows, SEEDS, 160, complete=complete, methods=METHODS)
    for row in rows:
        for group in references.values():
            prior = next(r for r in group if int(r["Seed"]) == int(row["Seed"]))
            if row["Environment_SHA256"] != prior["Environment_SHA256"]:
                raise ValueError("Paired environment mismatch")
        if Path(row["Checkpoint_Path"]).name != CHECKPOINT:
            raise ValueError("Wrong checkpoint used in simulation")
        calls = read_csv(row["Selection_Audit_Path"]) if int(row["Executed_Greedy_Count"]) else []
        if len(calls) != int(row["Executed_Greedy_Count"]) or any(int(c["Selected_Count"]) != 1 for c in calls):
            raise ValueError("Actual Greedy release was not one job")


def report(rows, references):
    validate(rows, references, complete=True)
    summary, table, paired, steps = [], [], [], []
    for label, group in {**references, "Min1 gamma1 minibatch200": rows}.items():
        numeric, pretty = {"Method": label}, {"Method": label}
        for metric in (*METRICS, "Configured_OBJ"):
            data = [float(r[metric]) for r in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            numeric[metric + "_Mean"], numeric[metric + "_Std"] = mean, std
            pretty["OBJ" if metric == "Configured_OBJ" else TABLE_LABELS.get(metric, metric)] = f"{mean:.2f}({std:.2f})"
        summary.append(numeric)
        table.append(pretty)
    for row in rows:
        for label, group in references.items():
            old = next(r for r in group if int(r["Seed"]) == int(row["Seed"]))
            paired.append({"Reference": label, "Seed": row["Seed"], "Old_OBJ": old["Configured_OBJ"],
                           "New_OBJ": row["Configured_OBJ"],
                           "OBJ_Improvement_Pct": 100 * (1 - float(row["Configured_OBJ"]) / float(old["Configured_OBJ"])),
                           **{"Delta_" + key: float(row[key]) - float(old[key]) for key in METRICS}})
        events, _, _, _ = inspect_run(row["Output_Dir"], 160, "s050p050")
        steps.extend({"Seed": row["Seed"], **event} for event in events)
    for filename, records in (("summary_statistics.csv", summary), ("comparison_table.csv", table),
                              ("paired_differences.csv", paired), ("all_step_results.csv", steps)):
        write_csv(OUTPUT / filename, records)
    for row in table:
        print({k: row[k] for k in ("Method", "MK", "TD", "S", "OBJ", "PPO", "Greedy", "HOLD")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    values, fingerprints, references = load_inputs()
    print("[PREFLIGHT] Tuned checkpoint complete; historical inputs and paired environments verified.", flush=True)
    if args.preflight:
        return
    manifest = {"config_snapshot": values, "inputs_sha256": fingerprints,
                "protocol": {"seeds": SEEDS, "horizon": 160, "device": "cpu", "decision_interval": 1,
                             "relocation": [50, 50], "selection": "native_min_tail_slack_one_job"}}
    if args.resume:
        previous = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        if any(previous[key] != manifest[key] for key in manifest):
            raise ValueError("Inputs changed; cannot resume")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        for index, group in enumerate(references.values()):
            write_csv(OUTPUT / f"reference_{index}.csv", group)
        (OUTPUT / "README.md").write_text(
            "# Tuned min1 versus untuned min1 and original S50/P50\n\n"
            "Five new Baseline simulations, seeds 1-5, paired with ten cached reference runs. "
            "New checkpoint uses gamma=1 and minibatch=200; untuned min1 uses gamma=.995 and minibatch=800. "
            "Both min1 models choose exactly one smallest-tail-slack buffer job regardless of sign. "
            "Original model uses negative tail slack and at most five jobs. "
            "All evaluations use HRL_MAIN, 160 arrivals, per-arrival deterministic decisions, "
            "referencePPO, CPU with one Torch thread, and relocation 50x50. Training uses search 0/0. "
            "Production source code must match the prior min1 evaluation exactly. "
            "SC=.001*ASD+.1*Flip+2*MCh; P=.5*(MK+TD); OBJ=.5*(SC+P). "
            "Tables use mean(population std). Requested actions exclude initialization and terminal cleanup; "
            "last STEP may include cleanup metrics, so zero standalone FLUSH records is not proof of no cleanup. "
            "No YAML or weights changed, no new plots requested. Changes in performance cannot be attributed "
            "to gamma alone because minibatch was also changed; only one training seed per model.\n", encoding="utf-8")
    result_path = OUTPUT / "all_seed_results.csv"
    rows = read_csv(result_path) if result_path.exists() else []
    validate(rows, references)
    hrl_main, configs = import_project_modules(CONFIG, "cpu")
    import torch
    import hrl_orchestrator
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    for seed in SEEDS:
        if seed in {int(row["Seed"]) for row in rows}:
            continue
        print(f"[RUN {len(rows)+1}/5] tuned min1 seed={seed}", flush=True)
        audit = []
        with audit_native_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
            row = run_case(hrl_main, configs, base, values, CONFIG, OUTPUT, "s050p050", seed, 160, 50, 50)
        path = OUTPUT / "selection_audits" / f"s{seed}.csv"
        write_csv(path, audit)
        row.update(Selection_Audit_Path=str(path), Greedy_Positive_Slack_Jobs=sum(r["Selected_Positive"] for r in audit))
        validate([*rows, row], references)
        rows.append(row)
        write_csv(result_path, rows)
        print(f"[DONE] seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
              f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
              f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed: {name}")
    report(rows, references)
    print(f"[RESULTS] {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
