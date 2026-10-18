"""Evaluate the completed S0/P100 model without rerunning historical controls."""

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

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
OUTPUT = ROOT / "analysis_results/sensitivity_baseline_S000_P100_5s_relocation50x50_20261016"
CONFIG = ROOT / "yaml_config/ZHLPPO_baseline_S000_P100.yml"
METHODS = {"s000p100": "HRL S0/P100"}
SEEDS = [1, 2, 3, 4, 5]


def load_inputs():
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    old = historical["yaml_configs"]["s050p050"]
    allowed = {"hl_ppo_name", "hl_ppo_model_path", "hl_obj_stability_coef",
               "hl_obj_performance_coef", "hl_td_reward_coef", "hl_mk_reward_coef",
               "hl_stability_reward_coef"}
    differences = {k for k in set(values) | set(old) if values.get(k) != old.get(k)}
    if differences - allowed:
        raise ValueError(f"Unexpected config differences: {differences - allowed}")
    if (values["hl_obj_stability_coef"], values["hl_obj_performance_coef"], values["hl_buffer_penalty_coef"]) != (0, 1, 0):
        raise ValueError("Expected S0/P100 and buffer reward disabled")
    protocol = historical["protocol"]
    if (protocol["seeds"], protocol["device"], protocol["decision_interval"], protocol["greedy_swap"]) != (SEEDS, "cpu", 1, [50, 50]):
        raise ValueError("Reference protocol differs")
    fingerprints = {}
    for name in CORE_FILES:
        fingerprints[name] = sha256(ROOT / name)
        if fingerprints[name] != historical["inputs_sha256"][name]:
            raise ValueError(f"Core implementation changed: {name}")
    lower = ROOT / values["ll_ppo_model_path"]
    if sha256(lower) != historical["inputs_sha256"][str(lower.relative_to(ROOT))]:
        raise ValueError("Lower PPO checkpoint changed")
    import torch
    weights = torch.load(ROOT / values["hl_ppo_model_path"], map_location="cpu", weights_only=True)
    if weights["policy_head.weight"].shape[0] != 3:
        raise ValueError("Expected HOLD/PPO/Greedy checkpoint")
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    updates = int(values["hl_ppo_updates"])
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, updates + 1)):
        raise ValueError("Training log incomplete")
    timing = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    metadata = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
    if int(metadata["updates"]) != updates or int(metadata["hl_ppo_num_envs"]) != int(values["hl_ppo_num_envs"]):
        raise ValueError("Training metadata mismatch")
    for slot in range(int(values["hl_ppo_num_envs"])):
        start = int(values["hl_ppo_train_seed"]) + slot * 100_000
        if set(SEEDS).intersection(range(start, start + updates // int(values["hl_ppo_instance_episodes"]) + 2)):
            raise ValueError("Evaluation seeds overlap training")
    reference = [r for r in read_csv(SOURCE / "all_seed_results.csv") if r["Method_Key"] == "slack0"]
    validate_results(reference, SEEDS, protocol["horizon"], complete=True, methods={"slack0": "Reference"})
    for path in (CONFIG, ROOT / values["hl_ppo_model_path"], lower, log, timing,
                 SOURCE / "manifest.json", SOURCE / "all_seed_results.csv", Path(__file__),
                 ROOT / "analysis/run_baseline_sensitivity.py", ROOT / "analysis/run_mch2_r3_comparison.py"):
        fingerprints[str(path.resolve())] = sha256(path)
    return values, fingerprints, reference, protocol["horizon"]


def validate(rows, reference, horizon, complete=False):
    validate_results(rows, SEEDS, horizon, complete=complete, methods=METHODS)
    hashes = {int(r["Seed"]): r["Environment_SHA256"] for r in reference}
    for row in rows:
        if row["Environment_SHA256"] != hashes[int(row["Seed"])]:
            raise ValueError("New model used a different test instance")


def reports(root, rows, reference, horizon):
    validate(rows, reference, horizon, complete=True)
    numeric = {"Method_Key": "s000p100", "Seeds": len(rows)}
    formatted = {"Method": METHODS["s000p100"]}
    for field in (*METRICS, "Configured_OBJ"):
        numbers = [float(r[field]) for r in rows]
        mean, std = statistics.fmean(numbers), statistics.pstdev(numbers)
        numeric[field + "_Mean"], numeric[field + "_Std"] = mean, std
        formatted["OBJ" if field == "Configured_OBJ" else TABLE_LABELS.get(field, field)] = f"{mean:.2f}({std:.2f})"
    write_csv(root / "summary_statistics.csv", [numeric])
    write_csv(root / "comparison_table.csv", [formatted])
    traces = []
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s000p100")
        traces.extend({"Method_Key": "s000p100", "Seed": row["Seed"], **step} for step in steps)
    write_csv(root / "all_step_results.csv", traces)
    (root / "README.md").write_text(
        "# S0/P100 supplemental evaluation\n\n"
        "Five new Baseline simulations, seeds 1-5, using the completed S000/P100 bufP checkpoint "
        "trained with buffer reward zero. HRL_MAIN, 160 arrivals, CPU, deterministic upper/lower "
        "selection, per-arrival evaluation, referencePPO, Greedy tail slack < 0, at most five jobs, "
        "OP relocation 50x50. No minimum-five admission override, retraining or Gantt output.\n\n"
        "Environment hashes match the historical sensitivity test. SC=.001*ASD+.1*Flip+2*MCh; "
        "P=.5*MK+.5*TD; configured OBJ=P. All five cross-weight objectives are retained. "
        "Summary tables use mean(population std); action counts are requested choices, "
        "with executed actions, final forced release and terminal cleanup separately retained. "
        "Historical HRL and reference simulations were not rerun or overwritten.\n",
        encoding="utf-8")
    print(f"[SUMMARY] {formatted}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    values, fingerprints, reference, horizon = load_inputs()
    print("[PREFLIGHT] Complete 300-update S0/P100 model and matching historical protocol verified", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    protocol = {"methods": METHODS, "seeds": SEEDS, "horizon": horizon, "device": "cpu",
                "decision_interval": 1, "greedy_swap": [50, 50], "greedy_admission": "tail_slack_lt_zero_max5"}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol or manifest["inputs_sha256"] != fingerprints:
            raise ValueError("Inputs changed; use a different output root")
        if not (args.resume or args.report_only):
            raise FileExistsError("Existing experiment; use --resume")
    else:
        if args.resume or args.report_only or (root.exists() and any(root.iterdir())):
            raise FileExistsError("Expected new empty output root")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "config_snapshot": values,
            "source_root": str(SOURCE)}, indent=2), encoding="utf-8")
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path) if results_path.exists() else []
    validate(rows, reference, horizon)
    if not args.report_only:
        hrl_main, configs = import_project_modules(CONFIG, "cpu")
        import torch
        import hrl_orchestrator
        if (hrl_orchestrator.GREEDY_MAX_ORDERS_PER_RELEASE, hrl_orchestrator.GREEDY_TAIL_SLACK_THRESHOLD) != (5, 0):
            raise ValueError("Production Greedy admission contract changed")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        base = copy.deepcopy(vars(configs))
        completed = {int(r["Seed"]) for r in rows}
        for seed in SEEDS:
            if seed in completed:
                continue
            print(f"[RUN {len(rows)+1}/5] s000p100/s{seed}", flush=True)
            row = run_case(hrl_main, configs, base, values, CONFIG, root, "s000p100", seed, horizon, 50, 50)
            validate([*rows, row], reference, horizon)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed during evaluation: {name}")
    reports(root, rows, reference, horizon)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
