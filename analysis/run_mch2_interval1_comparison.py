"""Evaluate a MCh2 training variant on the original paired five-seed cases."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis import run_mch2_r3_comparison as evaluation
from analysis import summarize_mch2_r3_comparison as reporting

CONFIG_PATH = PROJECT_ROOT / "yaml_config" / "HLPPO_mch2_interval1.yml"
REFERENCE_ROOT = PROJECT_ROOT / "analysis_results" / "mch2_r3_5s_20261002"
PLOT_REFERENCE_ROOT = PROJECT_ROOT / "analysis_results" / "mch2_gantt_all_events_3scenarios_seed1_20261002"
OUTPUT_ROOT = PROJECT_ROOT / "analysis_results" / "mch2_interval1_5s_20261004"
NEW_METHOD = "mch2_interval1"
METHODS = (("mch2", "HRL_mch2"), (NEW_METHOD, "HRL_mch2_interval1"), ("slack0", "Slack<0-PPO"))
VARIANTS = {
    "gamma1": {
        "method": "mch2_u300_n15_g1", "label": "HRL_mch2_u300_n15_g1",
        "output": "mch2_gamma1_5s_20261009", "run_suffix": "m2g1",
        "config": "HLPPO_mch2_u300_n15_g1.yml",
        "changes": {"hl_ppo_gamma": 1.0},
        "name": "HLPPO_mch2_u300_n15_g1",
        "description": "gamma (.995 to 1.0); all other hyperparameters retain the original 300-update, 15-environment configuration",
    },
    "interval1": {
        "method": "mch2_interval1", "label": "HRL_mch2_interval1",
        "output": "mch2_interval1_5s_20261004", "run_suffix": "m2i1",
        "changes": {"hl_gate_decision_interval": 1, "hl_ppo_gamma": 0.998, "hl_ppo_gae_lambda": 0.99},
        "name": "HLPPO_mch2_interval1",
        "description": "decision interval (2 to 1), gamma (.995 to .998), lambda (.98 to .99)",
    },
    "u500": {
        "method": "mch2_u500_e4_ent002", "label": "HRL_mch2_u500_e4_ent002",
        "output": "mch2_u500_5s_20261006", "run_suffix": "m2u5",
        "changes": {"hl_ppo_updates": 500, "hl_ppo_update_epochs": 4, "hl_ppo_entropy_end": 0.002},
        "name": "HLPPO_mch2_u500_e4_ent002",
        "description": "updates (300 to 500), update epochs (3 to 4), entropy floor (.001 to .002)",
    },
    "n30": {
        "method": "mch2_u300_n30_p15_e4_ent002", "label": "HRL_mch2_u300_n30_p15_e4_ent002",
        "output": "mch2_n30_5s_20261007", "run_suffix": "m2n30",
        "config": "HLPPO_mch2_u300_n30_p15_e4_ent002.yml",
        "extra_reference": "mch2_u500_5s_20261006",
        "changes": {
            "hl_ppo_num_envs": 30, "hl_ppo_max_parallel_envs": 15,
            "hl_ppo_minibatch_size": 1600, "hl_ppo_update_epochs": 4,
            "hl_ppo_entropy_end": 0.002,
        },
        "name": "HLPPO_mch2_u300_n30_p15_e4_ent002",
        "description": "logical environments (15 to 30), 15-worker collection waves, minibatch (800 to 1600), update epochs (3 to 4), entropy floor (.001 to .002); 300 updates and instance episodes 10",
    },
    "n30_e3_ep5": {
        "method": "mch2_u300_n30_p15_e3_ep5_ent002",
        "label": "HRL_mch2_u300_n30_p15_e3_ep5_ent002",
        "output": "mch2_n30_e3_ep5_5s_20261008", "run_suffix": "m2n30e3ep5",
        "config": "HLPPO_mch2_u300_n30_p15_e3_ep5_ent002.yml",
        "changes": {
            "hl_ppo_num_envs": 30, "hl_ppo_max_parallel_envs": 15,
            "hl_ppo_minibatch_size": 1600, "hl_ppo_instance_episodes": 5,
            "hl_ppo_entropy_end": 0.002,
        },
        "name": "HLPPO_mch2_u300_n30_p15_e3_ep5_ent002",
        "description": "logical environments (15 to 30), 15-worker collection waves, minibatch (800 to 1600), instance episodes (10 to 5), entropy floor (.001 to .002); 300 updates and 3 update epochs",
    },
}
ACTIVE_VARIANT = VARIANTS["interval1"]
CORE_PATHS = (
    "hrl_main.py", "hl_gate_env.py", "hrl_orchestrator.py", "greedy_insertion.py",
    "hl_env_scenarios.py", "stability_metrics.py", "model/hl_gate_state.py",
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def validate_inputs(scenario: str, values: dict) -> tuple[list[dict], dict]:
    original = json.loads((REFERENCE_ROOT / f"manifest_{scenario}.json").read_text(encoding="utf-8"))
    plotted = json.loads((PLOT_REFERENCE_ROOT / f"manifest_{scenario}.json").read_text(encoding="utf-8"))
    old_values = original["yaml_configs"]["mch2"]
    expected = set(ACTIVE_VARIANT["changes"]) | {"hl_ppo_name", "hl_ppo_model_path"}
    changed = {key for key in set(old_values) | set(values) if old_values.get(key) != values.get(key)}
    if changed != expected:
        raise ValueError(f"Unexpected configuration differences: {changed}")
    expected_values = dict(ACTIVE_VARIANT["changes"])
    expected_values["hl_ppo_name"] = ACTIVE_VARIANT["name"]
    expected_values["hl_ppo_model_path"] = str(Path("trained_weights") / "high_level" / f"{ACTIVE_VARIANT['name']}.pth")
    if any(values.get(key) != value for key, value in expected_values.items()):
        raise ValueError(f"Expected variant configuration: {expected_values}")

    # The earlier seed-1 plotting run verified that the plot-only change to
    # HRL_MAIN preserves the original decisions and all scheduling KPIs.
    inputs = {}
    for name in CORE_PATHS:
        path = PROJECT_ROOT / name
        expected_hash = plotted["inputs_sha256"][str(Path(name))]
        current_hash = evaluation.sha256(path)
        if current_hash != expected_hash:
            raise RuntimeError(f"Scheduling code changed since reference evaluation: {name}")
        inputs[str(Path(name))] = current_hash
    for key in ("ll_ppo_model_path", "hl_ppo_model_path"):
        path = PROJECT_ROOT / values[key]
        inputs[str(path.relative_to(PROJECT_ROOT))] = evaluation.sha256(path)
        if key == "ll_ppo_model_path" and inputs[str(path.relative_to(PROJECT_ROOT))] != original["inputs_sha256"][values[key]]:
            raise RuntimeError("Lower-level checkpoint changed since reference evaluation")
    inputs[str(CONFIG_PATH.relative_to(PROJECT_ROOT))] = evaluation.sha256(CONFIG_PATH)
    source = REFERENCE_ROOT / "results" / f"{scenario}.csv"
    inputs[str(source.relative_to(PROJECT_ROOT))] = evaluation.sha256(source)
    references = [row for row in read_csv(source) if row["Method_Key"] in {"mch2", "slack0"}]
    expected_keys = {(method, seed) for method in ("mch2", "slack0") for seed in range(1, 6)}
    if len(references) != 10 or {(row["Method_Key"], int(row["Seed"])) for row in references} != expected_keys:
        raise RuntimeError("Reference file does not contain the required ten cases")
    if "extra_reference" in ACTIVE_VARIANT:
        extra_root = PROJECT_ROOT / "analysis_results" / ACTIVE_VARIANT["extra_reference"]
        extra_manifest_path = extra_root / f"manifest_{scenario}.json"
        extra_manifest = json.loads(extra_manifest_path.read_text(encoding="utf-8"))
        for name in CORE_PATHS:
            if extra_manifest["inputs_sha256"][str(Path(name))] != inputs[str(Path(name))]:
                raise RuntimeError(f"Previous variant used different scheduling code: {name}")
        lower_path = values["ll_ppo_model_path"]
        if extra_manifest["inputs_sha256"][lower_path] != inputs[lower_path]:
            raise RuntimeError("Previous variant used a different lower-level checkpoint")
        extra_source = extra_root / "results" / f"{scenario}.csv"
        extra_rows = [row for row in read_csv(extra_source) if row["Method_Key"] == VARIANTS["u500"]["method"]]
        if len(extra_rows) != 5 or {int(row["Seed"]) for row in extra_rows} != set(range(1, 6)):
            raise RuntimeError("Previous variant reference must contain seeds 1-5")
        original_hashes = {int(row["Seed"]): row["Environment_SHA256"] for row in references}
        if any(row["Environment_SHA256"] != original_hashes[int(row["Seed"])] for row in extra_rows):
            raise RuntimeError("Previous variant reference used different environments")
        inputs[str(extra_source.relative_to(PROJECT_ROOT))] = evaluation.sha256(extra_source)
        inputs[str(extra_manifest_path.relative_to(PROJECT_ROOT))] = evaluation.sha256(extra_manifest_path)
        references.extend(extra_rows)
    return references, inputs


def create_reports(output_root: Path) -> None:
    reporting.METHODS = METHODS
    reporting.METHOD_LABELS = dict(METHODS)
    rows = reporting.load_results(output_root)
    reporting.write_detail(output_root, rows)
    reporting.write_summary(output_root, rows)
    reporting.write_tables(output_root, rows)
    by_key = {(row["Scenario"], row["Method_Key"], int(row["Seed"])): row for row in rows}
    deltas = []
    metrics = ["Makespan", "Tardiness", "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count", "Stability_Cost", "OBJ", "OBJ_2", "OBJ_3", "HOLD_Count", "PPO_Count", "Greedy_Count", "App_Count"]
    for scenario in evaluation.SCENARIOS:
        for seed in range(1, 6):
            old = by_key[scenario, "mch2", seed]
            new = by_key[scenario, NEW_METHOD, seed]
            delta = {"Scenario": scenario, "Seed": seed}
            delta.update({f"Delta_{key}": float(new[key]) - float(old[key]) for key in metrics})
            delta["OBJ_Improvement_Pct"] = 100 * (float(old["OBJ"]) - float(new["OBJ"])) / float(old["OBJ"])
            deltas.append(delta)
    reporting._write_csv(output_root / "paired_differences.csv", list(deltas[0]), deltas)
    (output_root / "README.md").write_text(
        f"# {dict(METHODS)[NEW_METHOD]} versus original MCh2\n\n"
        "Baseline, urgent, and burst_cluster use the exact original seeds 1-5. "
        f"Only {dict(METHODS)[NEW_METHOD]} was newly simulated; HRL_mch2 and Slack<0-PPO "
        "are reused from mch2_r3_5s_20261002/results. Environment hashes must match.\n\n"
        + (f"The previous u500 model results are also reused from {ACTIVE_VARIANT['extra_reference']}/results, with matching core/lower-checkpoint and environment hashes.\n\n" if "extra_reference" in ACTIVE_VARIANT else "")
        +
        f"The new training configuration differs only in {ACTIVE_VARIANT['description']}, "
        "and model/output names. "
        "Every method is evaluated at each arrival, with referencePPO and Greedy swap 0/0. "
        "No Gantt images are generated. "
        + ("This changes one training hyperparameter, with one training seed; it does not establish training-seed robustness.\n\n" if len(ACTIVE_VARIANT["changes"]) == 1 else "This is a combined configuration experiment, not an isolated test of a single hyperparameter.\n\n")
        +
        "S = .001*ASD + .1*Flip + 2*MCh. OBJ = .5*MK + .5*TD + S. "
        "OBJ_2 and OBJ_3 multiply the entire S term by 2 and 3. "
        "Tables show mean (population std); raw ASD is not scaled.\n\n"
        "paired_differences.csv uses new minus old; negative KPI deltas are improvements. "
        "Positive OBJ_Improvement_Pct is better. Runtime is parallel-test wall time, "
        "and cached runtime comes from the earlier run, so it is not an isolated timing benchmark.\n",
        encoding="utf-8",
    )
    for scenario in evaluation.SCENARIOS:
        group = [row for row in deltas if row["Scenario"] == scenario]
        old_obj = statistics.fmean(float(by_key[scenario, "mch2", seed]["OBJ"]) for seed in range(1, 6))
        delta_obj = statistics.fmean(row["Delta_OBJ"] for row in group)
        print(f"[COMPARE] {scenario}: OBJ {old_obj:.2f} -> {old_obj+delta_obj:.2f}; improvement={-100*delta_obj/old_obj:.2f}%; seed wins={sum(row['Delta_OBJ'] < 0 for row in group)}/5")


def main() -> None:
    global ACTIVE_VARIANT, NEW_METHOD, METHODS, CONFIG_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="interval1")
    parser.add_argument("--scenario", choices=evaluation.SCENARIOS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    ACTIVE_VARIANT = VARIANTS[args.variant]
    CONFIG_PATH = PROJECT_ROOT / "yaml_config" / ACTIVE_VARIANT.get("config", "HLPPO_mch2_interval1.yml")
    NEW_METHOD = ACTIVE_VARIANT["method"]
    METHODS = (("mch2", "HRL_mch2"), (NEW_METHOD, ACTIVE_VARIANT["label"]), ("slack0", "Slack<0-PPO"))
    if "extra_reference" in ACTIVE_VARIANT:
        METHODS = METHODS[:1] + ((VARIANTS["u500"]["method"], VARIANTS["u500"]["label"]),) + METHODS[1:]
    output_root = (args.output_root or PROJECT_ROOT / "analysis_results" / ACTIVE_VARIANT["output"]).resolve()
    if args.report:
        create_reports(output_root)
        return
    if args.scenario is None:
        parser.error("--scenario is required unless --report is used")
    values = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    references, inputs = validate_inputs(args.scenario, values)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / f"manifest_{args.scenario}.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs_sha256"] != inputs:
            raise RuntimeError("Inputs changed; use a new output root")
    else:
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(), "inputs_sha256": inputs, "yaml_config": values, "reference_root": str(REFERENCE_ROOT), "variant": args.variant, "seeds": [1, 2, 3, 4, 5], "evaluation_interval": 1, "greedy_swap": [0, 0]}, indent=2), encoding="utf-8")
    result_path = output_root / "results" / f"{args.scenario}.csv"
    if result_path.exists() and not args.resume:
        raise FileExistsError(f"Use --resume to retain {result_path}")
    existing = read_csv(result_path) if result_path.exists() else references
    completed = {int(row["Seed"]) for row in existing if row["Method_Key"] == NEW_METHOD}
    evaluation.METHODS[NEW_METHOD] = dict(METHODS)[NEW_METHOD]
    hrl_main, configs = evaluation.import_project_modules(CONFIG_PATH, "")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    for seed in range(1, 6):
        if seed in completed:
            print(f"[SKIP] {args.scenario}/{NEW_METHOD}/s{seed}", flush=True)
            continue
        print(f"[RUN {seed}/5] {args.scenario}/{NEW_METHOD}/s{seed}", flush=True)
        run_root = evaluation.configure(configs, base, values, args.scenario, NEW_METHOD, seed, output_root)
        scenario_short = {"baseline": "base", "urgent": "urg", "burst_cluster": "burst"}[args.scenario]
        configs.plot_run_name = f"{scenario_short}_{ACTIVE_VARIANT['run_suffix']}_s{seed}"
        row = evaluation.run_one(hrl_main, configs, args.scenario, NEW_METHOD, seed, CONFIG_PATH, output_root, run_root)
        paired = [prior for prior in references if int(prior["Seed"]) == seed]
        if any(prior["Environment_SHA256"] != row["Environment_SHA256"] for prior in paired):
            raise RuntimeError(f"Environment mismatch: {args.scenario}/seed {seed}")
        existing.append(row)
        evaluation.write_results(result_path, existing)
        print(f"[DONE] {args.scenario}/s{seed}: MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} S={row['Stability_Cost']:.2f} OBJ={row['OBJ']:.2f} H/P/G/A={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}/{row['App_Count']}", flush=True)


if __name__ == "__main__":
    main()
