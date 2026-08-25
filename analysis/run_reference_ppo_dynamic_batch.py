"""Run referencePPO on baseline, urgent, and burst-cluster environments.

Each case is executed sequentially through ``hrl_main.py`` so that the
dynamic simulator remains the single source of truth. The script stores one
log per case and parses the final MK/TD summary into one CSV.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "trained_weights" / "lower_level" / "referencePPO.pth"
BASE_CONFIG_NAME = "eval_baseline_seed1_greedy_cadence1_1run.yml"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = tuple(range(1, 11))

RUN_RE = re.compile(
    r"Run\s+\d+/\d+\s+env_seed=(?P<seed>\d+)"
    r".*?\|\s*MK=(?P<mk>[-+]?\d+(?:\.\d+)?)"
    r",\s*TD=(?P<td>[-+]?\d+(?:\.\d+)?)"
    r",\s*Releases=(?P<releases>\d+)"
    r"(?:,\s*Flip=(?P<flip>\d+),\s*MCh=(?P<mch>\d+))?"
    r",\s*Elapsed=(?P<elapsed>[-+]?\d+(?:\.\d+)?)s"
)
SAMPLE_CSV_RE = re.compile(r"Sample run CSV:\s*(?P<path>.+?)\s*$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL,
        help="Lower-level PPO checkpoint used by hrl_main.py.",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help=(
            "Evaluation YAML. If omitted, find "
            f"{BASE_CONFIG_NAME} under the project root."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to test_results/lower_level/<timestamp>.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=list(SCENARIOS),
        help="Dynamic scenarios to run. burst_cluster is the multi-job scenario.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(SEEDS),
        help="Event seeds to run.",
    )
    parser.add_argument("--gate-cadence", type=int, default=1)
    parser.add_argument("--decision-interval", type=int, default=2)
    parser.add_argument(
        "--ll-action-selection",
        choices=("greedy", "sample"),
        default="greedy",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def find_base_config(explicit: Path | None) -> Path:
    if explicit is not None:
        path = resolve_path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Base config not found: {path}")
        return path

    candidates = sorted(ROOT.rglob(BASE_CONFIG_NAME))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find {BASE_CONFIG_NAME!r} under project root."
        )
    return candidates[0]


def resolve_logged_path(raw_path: str) -> Path:
    path = Path(raw_path.strip().strip('"'))
    return path if path.is_absolute() else (ROOT / path).resolve()


def read_release_log_stats(
    sample_summary_csv: str,
    case_name: str,
) -> tuple[Path, str, str]:
    """Read the END row from hrl_main's per-run release log."""
    sample_path = resolve_logged_path(sample_summary_csv)
    release_path = sample_path.parent / f"{case_name}_ppo_release_log.csv"
    if not release_path.is_file():
        candidates = sorted(sample_path.parent.glob("*_ppo_release_log.csv"))
        if len(candidates) == 1:
            release_path = candidates[0]

    if not release_path.is_file():
        return release_path, "", ""

    with release_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    summary = next((row for row in rows if row and row[0] == "END"), None)
    if summary is None or len(summary) < 2:
        return release_path, "", ""
    # The END row is a compact summary; the last two values are the
    # accumulated pair flips and machine changes.
    return (
        release_path,
        str(summary[-2] or ""),
        str(summary[-1] or ""),
    )


def parse_result(log_text: str, case_name: str) -> dict[str, str]:
    matches = list(RUN_RE.finditer(log_text))
    if not matches:
        raise RuntimeError("Could not find final `Run ... | MK=... | TD=...` line.")

    match = matches[-1]
    result = match.groupdict()
    csv_matches = list(SAMPLE_CSV_RE.finditer(log_text))
    result["sample_summary_csv"] = (
        csv_matches[-1].group("path").strip() if csv_matches else ""
    )
    result["release_log_csv"] = ""
    if result["sample_summary_csv"]:
        release_path, log_flip, log_mch = read_release_log_stats(
            result["sample_summary_csv"],
            case_name,
        )
        result["release_log_csv"] = str(release_path)
        result["flip"] = log_flip or result.get("flip") or ""
        result["mch"] = log_mch or result.get("mch") or ""
    else:
        result["flip"] = result.get("flip") or ""
        result["mch"] = result.get("mch") or ""
    return result


def run_case(
    *,
    python_executable: str,
    base_config: Path,
    model_path: Path,
    output_dir: Path,
    scenario: str,
    seed: int,
    gate_cadence: int,
    decision_interval: int,
    ll_action_selection: str,
    case_index: int,
    total_cases: int,
) -> dict[str, str]:
    case_name = f"referencePPO_{scenario}_seed{seed:02d}"
    log_path = output_dir / f"{case_name}.log"

    command = [
        python_executable,
        "-u",
        str(ROOT / "hrl_main.py"),
        "--config",
        str(base_config),
        "--ll_ppo_model_path",
        str(model_path),
        "--hl_gate_policy",
        "cadence",
        "--hl_gate_cadence",
        str(gate_cadence),
        "--hl_gate_decision_interval",
        str(decision_interval),
        "--event_seed",
        str(seed),
        "--hl_env_scenario",
        scenario,
        "--ll_eval_action_selection",
        ll_action_selection,
        "--main_sample_runs",
        "1",
        "--eval_runs_per_instance",
        "1",
        "--disable_main_baseline",
        "true",
        "--plot_run_name",
        case_name,
    ]

    print(
        f"[{case_index:02d}/{total_cases}] START "
        f"scenario={scenario} seed={seed}"
    )
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

    text = log_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Case failed with exit code {completed.returncode}: {case_name}. "
            f"See {log_path}"
        )

    parsed = parse_result(text, case_name)
    parsed.update(
        {
            "scenario": scenario,
            "seed": str(seed),
            "model": "referencePPO",
            "gate_policy": "cadence",
            "gate_cadence": str(gate_cadence),
            "decision_interval": str(decision_interval),
            "ll_action_selection": ll_action_selection,
            "pair_flip_count": parsed.get("flip", ""),
            "machine_change_count": parsed.get("mch", ""),
            "log_path": str(log_path),
            "return_code": str(completed.returncode),
        }
    )
    print(
        f"[{case_index:02d}/{total_cases}] DONE  "
        f"scenario={scenario} seed={seed} "
        f"MK={parsed['mk']} TD={parsed['td']} "
        f"Releases={parsed['releases']}"
    )
    return parsed


def main() -> None:
    args = parse_args()
    base_config = find_base_config(args.base_config)
    model_path = resolve_path(args.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Reference PPO checkpoint not found: {model_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "test_results" / "lower_level" / f"referencePPO_dynamic_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = [(scenario, seed) for scenario in args.scenarios for seed in args.seeds]
    rows: list[dict[str, str]] = []
    for index, (scenario, seed) in enumerate(cases, start=1):
        rows.append(
            run_case(
                python_executable=sys.executable,
                base_config=base_config,
                model_path=model_path,
                output_dir=output_dir,
                scenario=scenario,
                seed=seed,
                gate_cadence=args.gate_cadence,
                decision_interval=args.decision_interval,
                ll_action_selection=args.ll_action_selection,
                case_index=index,
                total_cases=len(cases),
            )
        )

    summary_path = output_dir / "referencePPO_dynamic_summary.csv"
    fieldnames = [
        "scenario",
        "seed",
        "model",
        "mk",
        "td",
        "releases",
        "pair_flip_count",
        "machine_change_count",
        "elapsed",
        "gate_policy",
        "gate_cadence",
        "decision_interval",
        "ll_action_selection",
        "sample_summary_csv",
        "release_log_csv",
        "log_path",
        "return_code",
    ]
    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)

    print(f"[SUMMARY] {summary_path}")
    print(f"[SUMMARY] cases={len(rows)} base_config={base_config}")
    print(f"[SUMMARY] model={model_path}")


if __name__ == "__main__":
    main()
