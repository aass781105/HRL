"""Run the 2 x 4 x 3 x 10 dynamic lower/upper policy matrix.

Each run uses ``hrl_main.py`` with one lower-level checkpoint and one gate
strategy.  The two PPO gate variants use their matching upper-level checkpoint;
fixed gate policies still run once for each lower-level checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HRL_MAIN = PROJECT_ROOT / "hrl_main.py"

SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = tuple(range(1, 11))
STRATEGIES = ("ppo", "cad1", "cad5", "slack0")

LOWER_SPECS = {
    "reference": {
        "base_config": PROJECT_ROOT / "yaml_config" / "train_hl_gate_scn_mixed_bururgent_referencePPO.yml",
        "ll_path": r"trained_weights\lower_level\referencePPO.pth",
        "hl_path": r"trained_weights\high_level\hlgate_mix_ref_e16.pth",
        "hl_name": "hlgate_mix_ref_e16",
    },
    "stability": {
        "base_config": PROJECT_ROOT / "yaml_config" / "train_hl_gate_scn_mixed_bururgent_stabilityPPO.yml",
        "ll_path": r"trained_weights\lower_level\stabilityPPO.pth",
        "hl_path": r"trained_weights\high_level\hlgate_mix_stab_e16.pth",
        "hl_name": "hlgate_mix_stab_e16",
    },
}

SUMMARY_FIELDS = [
    "lower_ppo",
    "upper_policy",
    "scenario",
    "seed",
    "status",
    "makespan",
    "total_tardiness",
    "obj",
    "release_count",
    "pair_flip_count",
    "machine_change_count",
    "elapsed_time_sec",
    "output_dir",
    "config_path",
    "log_path",
    "return_code",
]

MANIFEST_FIELDS = [
    "lower_ppo",
    "upper_policy",
    "scenario",
    "seed",
    "status",
    "output_dir",
    "config_path",
    "log_path",
    "return_code",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default="",
        help="Existing batch directory to resume, or a new directory name.",
    )
    parser.add_argument(
        "--rerun-failed",
        action="store_true",
        help="Retry combinations previously recorded as failed.",
    )
    return parser.parse_args()


def run_key(lower_ppo: str, upper_policy: str, scenario: str, seed: int) -> str:
    scenario_name = {"burst_cluster": "burst"}.get(scenario, scenario)
    return f"{lower_ppo}_{upper_policy}_{scenario_name}_s{seed:02d}"


def default_output_root() -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "test_results" / f"dynamic_lower_upper_240_{stamp}"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return dict(data)


def make_config(
    output_root: Path,
    lower_ppo: str,
    upper_policy: str,
    scenario: str,
    seed: int,
) -> tuple[Path, Path]:
    spec = LOWER_SPECS[lower_ppo]
    config = load_yaml(Path(spec["base_config"]))
    key = run_key(lower_ppo, upper_policy, scenario, seed)

    # Use the matching base YAML so the lower-level feature/state contract is
    # correct for both referencePPO and stabilityPPO.
    config["ll_ppo_model_path"] = spec["ll_path"]
    config["hl_ppo_model_path"] = spec["hl_path"]
    config["scheduler_type"] = "PPO"
    config["ll_eval_action_selection"] = "greedy"
    config["hl_eval_action_selection"] = "greedy"
    config["hl_env_scenario"] = scenario
    config["event_seed"] = int(seed)
    config["main_sample_runs"] = 1
    config["eval_runs_per_instance"] = 1
    config["disable_main_baseline"] = True

    if upper_policy == "ppo":
        config["hl_gate_policy"] = "ppo"
        config["hl_ppo_name"] = spec["hl_name"]
    elif upper_policy == "cad1":
        config["hl_gate_policy"] = "cadence"
        config["hl_gate_cadence"] = 1
        config["hl_ppo_name"] = f"{lower_ppo}_cad1"
    elif upper_policy == "cad5":
        config["hl_gate_policy"] = "cadence"
        config["hl_gate_cadence"] = 5
        config["hl_ppo_name"] = f"{lower_ppo}_cad5"
    elif upper_policy == "slack0":
        config["hl_gate_policy"] = "slack_threshold"
        config["hl_buffer_slack_release_threshold"] = 0.0
        config["hl_ppo_name"] = f"{lower_ppo}_slack0"
    else:
        raise ValueError(f"Unsupported upper policy: {upper_policy}")

    run_base = output_root / "runs" / key
    run_base.mkdir(parents=True, exist_ok=True)
    config["plot_global_dir"] = str(run_base)
    config["plot_run_name"] = key

    config_dir = output_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{key}.yml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return config_path, log_dir / f"{key}.log"


def load_previous_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = run_key(row["lower_ppo"], row["upper_policy"], row["scenario"], int(row["seed"]))
            rows[key] = row
    return rows


def write_rows(path: Path, rows: dict[str, dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows.values(),
        key=lambda row: (
            int(row["seed"]),
            row["scenario"],
            row["lower_ppo"],
            row["upper_policy"],
        ),
    )
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def find_summary_csv(run_base: Path) -> Path | None:
    candidates = list(run_base.rglob("sample_runs_summary.csv"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_final_metrics(summary_path: Path) -> dict[str, str]:
    with summary_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty summary CSV: {summary_path}")
    mean_rows = [row for row in rows if str(row.get("run", "")).lower() == "mean"]
    row = mean_rows[0] if mean_rows else rows[0]
    return {
        "makespan": row.get("makespan", ""),
        "total_tardiness": row.get("total_tardiness", ""),
        "obj": row.get("obj", ""),
        "release_count": row.get("release_count", ""),
        "pair_flip_count": row.get("pair_flip_count", ""),
        "machine_change_count": row.get("machine_change_count", ""),
        "elapsed_time_sec": row.get("elapsed_time_sec", ""),
    }


def run_one(
    output_root: Path,
    index: int,
    total: int,
    lower_ppo: str,
    upper_policy: str,
    scenario: str,
    seed: int,
) -> dict[str, str]:
    key = run_key(lower_ppo, upper_policy, scenario, seed)
    config_path, log_path = make_config(output_root, lower_ppo, upper_policy, scenario, seed)
    print(
        f"[{index:03d}/{total:03d}] START lower={lower_ppo} upper={upper_policy} "
        f"scenario={scenario} seed={seed:02d}"
    )
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.run(
            [sys.executable, str(HRL_MAIN), "--config", str(config_path)],
            cwd=PROJECT_ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    run_base = output_root / "runs" / key
    summary_path = find_summary_csv(run_base)
    row = {
        "lower_ppo": lower_ppo,
        "upper_policy": upper_policy,
        "scenario": scenario,
        "seed": str(seed),
        "status": "failed",
        "makespan": "",
        "total_tardiness": "",
        "obj": "",
        "release_count": "",
        "pair_flip_count": "",
        "machine_change_count": "",
        "elapsed_time_sec": "",
        "output_dir": str(summary_path.parent if summary_path else run_base),
        "config_path": str(config_path),
        "log_path": str(log_path),
        "return_code": str(process.returncode),
    }
    if process.returncode == 0 and summary_path is not None:
        try:
            row.update(read_final_metrics(summary_path))
            row["status"] = "success"
        except Exception as exc:  # Preserve the log and continue the batch.
            print(f"[{index:03d}/{total:03d}] WARN {key}: {exc}")

    elapsed = time.perf_counter() - started
    print(
        f"[{index:03d}/{total:03d}] {row['status'].upper()} {key} "
        f"rc={process.returncode} elapsed={elapsed:.1f}s"
    )
    return row


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root) if args.output_root else default_output_root()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    for spec in LOWER_SPECS.values():
        base_config = Path(spec["base_config"])
        if not base_config.exists():
            raise FileNotFoundError(f"Missing base YAML: {base_config}")
    if not HRL_MAIN.exists():
        raise FileNotFoundError(f"Missing dynamic entry point: {HRL_MAIN}")

    summary_path = output_root / "dynamic_lower_upper_240_summary.csv"
    manifest_path = output_root / "dynamic_lower_upper_240_manifest.csv"
    rows = load_previous_rows(summary_path)
    combinations = [
        (lower, upper, scenario, seed)
        for lower in LOWER_SPECS
        for upper in STRATEGIES
        for scenario in SCENARIOS
        for seed in SEEDS
    ]
    total = len(combinations)
    print(f"Batch output: {output_root}")
    print(f"Planned runs: {total} (2 lower x 4 upper x 3 scenario x 10 seed)")

    for index, (lower, upper, scenario, seed) in enumerate(combinations, start=1):
        key = run_key(lower, upper, scenario, seed)
        previous = rows.get(key)
        if previous and previous.get("status") == "success":
            print(f"[{index:03d}/{total:03d}] SKIP {key} (already successful)")
            continue
        if previous and previous.get("status") == "failed" and not args.rerun_failed:
            print(f"[{index:03d}/{total:03d}] SKIP {key} (previous failure; use --rerun-failed)")
            continue

        rows[key] = run_one(output_root, index, total, lower, upper, scenario, seed)
        write_rows(summary_path, rows, SUMMARY_FIELDS)
        manifest_rows = {
            item_key: {field: item.get(field, "") for field in MANIFEST_FIELDS}
            for item_key, item in rows.items()
        }
        write_rows(manifest_path, manifest_rows, MANIFEST_FIELDS)

    write_rows(summary_path, rows, SUMMARY_FIELDS)
    manifest_rows = {
        item_key: {field: item.get(field, "") for field in MANIFEST_FIELDS}
        for item_key, item in rows.items()
    }
    write_rows(manifest_path, manifest_rows, MANIFEST_FIELDS)
    success_count = sum(row.get("status") == "success" for row in rows.values())
    failed_count = sum(row.get("status") == "failed" for row in rows.values())
    print(f"Completed: success={success_count}, failed={failed_count}, total={len(rows)}")
    print(f"Summary CSV: {summary_path}")
    print(f"Manifest CSV: {manifest_path}")


if __name__ == "__main__":
    main()
