"""Evaluate the retrained min1 HRL on the original five Baseline instances."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, TABLE_LABELS, import_project_modules, inspect_run,
    read_csv, run_case, sha256, validate_results, write_csv,
)
from analysis.run_greedy_best1of5_comparison import restore_release_limit_patch
from analysis.run_greedy_min1_comparison import verify_selection_only_change
from analysis.run_greedy_min5_comparison import ranked_buffer

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
FROZEN = ROOT / "analysis_results/greedy_min1_baseline_S050_P050_5s_20261016"
CONFIG = ROOT / "yaml_config/HLPPO_baseline_S050_P050.yml"
OUTPUT = ROOT / "analysis_results/trained_min1_S050_P050_5s_20261016"
SEEDS = [1, 2, 3, 4, 5]
METHODS = {"s050p050": "HRL retrained min1"}


@contextmanager
def audit_native_selection(cls, audit):
    """Observe the native selector without changing admission or action masking."""
    original = cls.event_release_and_reschedule

    def release(orch, t_e, *args, **kwargs):
        if kwargs.get("lower_method") != "greedy_insertion":
            return original(orch, t_e, *args, **kwargs)
        ranked = ranked_buffer(orch, t_e)
        chosen = ranked[:1]
        reference = orch.tail_slack_reference_time(t_e)
        expected = [int(job.job_id) for _, job in chosen]
        result = original(orch, t_e, *args, **kwargs)
        if result["released_job_ids"] != expected:
            raise ValueError("Native Greedy must release only the smallest-tail-slack job")
        audit.append({"Time": float(t_e), "Tail_Reference_Time": reference,
                      "Buffer_Before": len(ranked), "Selected_Count": len(chosen),
                      "Selected_Job_IDs": json.dumps(expected),
                      "Selected_Tail_Slacks": json.dumps([s for s, _ in chosen]),
                      "Selected_Positive": sum(s > 0 for s, _ in chosen)})
        return result

    with patch.object(cls, "event_release_and_reschedule", release):
        yield


def load_inputs():
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    previous = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    if (values["greedy_buffer_selection"], values["greedy_max_orders_per_release"]) != ("min_tail_slack", 1):
        raise ValueError("Expected native minimum-tail-slack single-job admission")
    if not values["hl_ppo_model_path"].endswith("HLPPO_baseline_S050_P050_bufP_min1.pth"):
        raise ValueError("Expected the newly trained min1 checkpoint")
    allowed = {"greedy_buffer_selection", "greedy_max_orders_per_release", "hl_ppo_model_path", "hl_ppo_name"}
    old_values = historical["yaml_configs"]["s050p050"]
    differences = {k for k in values.keys() | old_values.keys() if values.get(k) != old_values.get(k)}
    if differences - allowed:
        raise ValueError(f"Unexpected configuration differences: {differences - allowed}")
    protocol = historical["protocol"]
    if (protocol["seeds"], protocol["device"], protocol["decision_interval"], protocol["greedy_swap"]) != (SEEDS, "cpu", 1, [50, 50]):
        raise ValueError("Historical evaluation protocol differs")
    fingerprints = {}
    for name in CORE_FILES:
        digest = sha256(ROOT / name)
        if digest != historical["inputs_sha256"][name]:
            restored = restore_release_limit_patch(ROOT / name, previous["inputs_sha256"][name])
            verify_selection_only_change(SimpleNamespace(name=Path(name).name, read_bytes=lambda b=restored: b),
                                         historical["inputs_sha256"][name])
        fingerprints[name] = digest
    references = {
        "original_max5": [r for r in read_csv(SOURCE / "all_seed_results.csv") if r["Method_Key"] == "s050p050"],
        "old_model_min1": read_csv(FROZEN / "all_seed_results.csv"),
        "slack0": [r for r in read_csv(SOURCE / "all_seed_results.csv") if r["Method_Key"] == "slack0"],
    }
    horizon = int(protocol["horizon"])
    for label, rows in references.items():
        validate_results(rows, SEEDS, horizon, complete=True,
                         methods={"slack0": "slack0"} if label == "slack0" else METHODS)
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    metadata = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, int(values["hl_ppo_updates"]) + 1)):
        raise ValueError("Training log is incomplete")
    import torch
    weights = torch.load(ROOT / values["hl_ppo_model_path"], map_location="cpu", weights_only=True)
    if weights["policy_head.weight"].shape[0] != 3:
        raise ValueError("Checkpoint must expose HOLD/PPO/Greedy")
    for field in ("hl_ppo_model_path", "ll_ppo_model_path"):
        fingerprints[values[field]] = sha256(ROOT / values[field])
    if fingerprints[values["ll_ppo_model_path"]] != historical["inputs_sha256"][str(Path(values["ll_ppo_model_path"]))]:
        raise ValueError("Lower checkpoint changed")
    for path in (CONFIG, log, metadata, Path(__file__), SOURCE / "manifest.json", SOURCE / "all_seed_results.csv",
                 FROZEN / "manifest.json", FROZEN / "all_seed_results.csv"):
        fingerprints[str(path)] = sha256(path)
    return values, fingerprints, references, horizon


def validate_new(rows, references, horizon, complete=False):
    validate_results(rows, SEEDS, horizon, complete=complete, methods=METHODS)
    expected = {int(r["Seed"]): r for r in references["original_max5"]}
    for row in rows:
        if row["Environment_SHA256"] != expected[int(row["Seed"])]["Environment_SHA256"]:
            raise ValueError("Paired environment differs")
        if Path(row["Checkpoint_Path"]).name != "HLPPO_baseline_S050_P050_bufP_min1.pth":
            raise ValueError("Wrong upper checkpoint")
        audit = read_csv(row["Selection_Audit_Path"]) if int(row["Executed_Greedy_Count"]) else []
        if len(audit) != int(row["Executed_Greedy_Count"]) or any(int(r["Selected_Count"]) != 1 for r in audit):
            raise ValueError("Greedy audit does not match single-job executions")


def report(root, rows, references, horizon):
    validate_new(rows, references, horizon, complete=True)
    summary, table = [], []
    for label, group in {**references, "retrained_min1": rows}.items():
        numeric, pretty = {"Method": label}, {"Method": label}
        for field in (*METRICS, "Configured_OBJ"):
            data = [float(r[field]) for r in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            numeric[field + "_Mean"], numeric[field + "_Std"] = mean, std
            pretty["OBJ" if field == "Configured_OBJ" else TABLE_LABELS.get(field, field)] = f"{mean:.2f}({std:.2f})"
        summary.append(numeric)
        table.append(pretty)
    write_csv(root / "summary_statistics.csv", summary)
    write_csv(root / "comparison_table.csv", table)
    paired, steps = [], []
    for row in rows:
        for label, group in references.items():
            old = next(r for r in group if int(r["Seed"]) == int(row["Seed"]))
            paired.append({"Reference": label, "Seed": row["Seed"], "Old_OBJ": old["Configured_OBJ"],
                           "New_OBJ": row["Configured_OBJ"],
                           "OBJ_Improvement_Pct": 100 * (1 - float(row["Configured_OBJ"]) / float(old["Configured_OBJ"])),
                           **{"Delta_" + f: float(row[f]) - float(old[f]) for f in METRICS}})
        records, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s050p050")
        steps.extend({"Seed": row["Seed"], **record} for record in records)
    write_csv(root / "paired_differences.csv", paired)
    write_csv(root / "all_step_results.csv", steps)
    for row in table:
        print({k: row[k] for k in ("Method", "MK", "TD", "S", "OBJ", "PPO", "Greedy", "HOLD")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    values, fingerprints, references, horizon = load_inputs()
    print("[PREFLIGHT] New checkpoint trained for 300 updates; five paired Baseline instances verified.", flush=True)
    if args.preflight:
        return
    if OUTPUT.exists() and not args.resume:
        raise FileExistsError("Output exists; use --resume")
    manifest = {"config_snapshot": values, "inputs_sha256": fingerprints,
                "protocol": {"seeds": SEEDS, "horizon": horizon, "device": "cpu", "decision_interval": 1,
                             "relocation": [50, 50], "selection": "native_min_tail_slack_one_job"}}
    if args.resume:
        previous = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        if any(previous[k] != manifest[k] for k in manifest):
            raise ValueError("Inputs or protocol changed")
    else:
        OUTPUT.mkdir(parents=True)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        for label, group in references.items():
            write_csv(OUTPUT / f"reference_{label}.csv", group)
        (OUTPUT / "README.md").write_text(
            "# Retrained min1 HRL evaluation\n\n"
            "Baseline seeds 1-5; 160 arrivals; deterministic per-arrival HRL_MAIN evaluation; CPU, one Torch thread. "
            "Use the newly trained min1 upper checkpoint and native single-minimum-tail-slack admission, regardless of sign. "
            "Training uses no local search; evaluation uses relocation 50x50. YAML/checkpoints are never edited. "
            "References are cached, paired original HRL max5, original HRL with min1 at deployment, and slack0 PPO. "
            "SC=.001*ASD+.1*Flip+2*MCh; P=.5*(MK+TD); OBJ=.5*(SC+P). "
            "Mean(population std). Action counts exclude initialization and separate terminal cleanup. "
            "Native last-step records can include terminal cleanup metrics without a separate FLUSH record; "
            "Terminal_Flush_Count alone does not prove cleanup was absent.\n", encoding="utf-8")
    path = OUTPUT / "all_seed_results.csv"
    rows = read_csv(path) if path.exists() else []
    validate_new(rows, references, horizon)
    hrl_main, configs = import_project_modules(CONFIG, "cpu")
    import torch
    import hrl_orchestrator
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    for seed in SEEDS:
        if seed in {int(r["Seed"]) for r in rows}:
            continue
        print(f"[RUN {len(rows)+1}/5] retrained min1 seed={seed}", flush=True)
        audit = []
        with audit_native_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
            row = run_case(hrl_main, configs, base, values, CONFIG, OUTPUT, "s050p050", seed, horizon, 50, 50)
        audit_path = OUTPUT / "selection_audits" / f"s{seed}.csv"
        write_csv(audit_path, audit)
        row.update(Selection_Audit_Path=str(audit_path), Greedy_Positive_Slack_Jobs=sum(r["Selected_Positive"] for r in audit))
        validate_new([*rows, row], references, horizon)
        rows.append(row)
        write_csv(path, rows)
        print(f"[DONE] seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
              f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
              f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed: {name}")
    report(OUTPUT, rows, references, horizon)
    print(f"[RESULTS] {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
