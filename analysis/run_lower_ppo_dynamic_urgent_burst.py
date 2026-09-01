"""Run one lower-level PPO on fixed urgent and burst-cluster cases.

The dynamic environment, high-level policy, and lower-level action selection
are intentionally fixed so that comparing checkpoints only requires changing
``--model-path``.

Fixed protocol:
    - scenarios: urgent, burst_cluster
    - event seeds: 1, 2, 3
    - high-level policy: cadence 1
    - lower-level action selection: greedy
    - one run per scenario/seed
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
SCENARIOS = ("urgent", "burst_cluster")
SEEDS = (1, 2, 3)
GATE_POLICY = "cadence"
GATE_CADENCE = 1
LL_ACTION_SELECTION = "greedy"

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
        help="Lower-level PPO checkpoint. This is the only required comparison input.",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help=(
            "Environment YAML. Defaults to the existing "
            f"{BASE_CONFIG_NAME!r} found under the project root."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to test_results/lower_level/<timestamp>.",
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
    """Read pair-flip and machine-change totals from the END row."""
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

    # hrl_main writes total pair flips and machine changes as the last two
    # values of the END summary row.
    return release_path, str(summary[-2] or ""), str(summary[-1] or "")


def parse_result(log_text: str, case_name: str) -> dict[str, str]:
    matches = list(RUN_RE.finditer(log_text))
    if not matches:
        raise RuntimeError(
            "Could not find the final `Run ... | MK=... | TD=...` line."
        )

    result = matches[-1].groupdict()
    csv_matches = list(SAMPLE_CSV_RE.finditer(log_text))
    result["sample_summary_csv"] = (
        csv_matches[-1].group("path").strip() if csv_matches else ""
    )
    result["release_log_csv"] = ""
    result["flip"] = result.get("flip") or ""
    result["mch"] = result.get("mch") or ""

    if result["sample_summary_csv"]:
        release_path, log_flip, log_mch = read_release_log_stats(
            result["sample_summary_csv"],
            case_name,
        )
        result["release_log_csv"] = str(release_path)
        result["flip"] = log_flip or result["flip"]
        result["mch"] = log_mch or result["mch"]
    return result


def model_label(model_path: Path) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_path.stem).strip("_")
    return label or "lower_ppo"


def run_case(
    *,
    python_executable: str,
    base_config: Path,
    model_path: Path,
    output_dir: Path,
    model_name: str,
    scenario: str,
    seed: int,
    case_index: int,
    total_cases: int,
) -> dict[str, str]:
    case_name = f"{model_name}_{scenario}_seed{seed:02d}"
    # hrl_main limits plot_run_name to 48 characters.
    case_name = case_name[:48]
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
        GATE_POLICY,
        "--hl_gate_cadence",
        str(GATE_CADENCE),
        "--event_seed",
        str(seed),
        "--hl_env_scenario",
        scenario,
        "--ll_eval_action_selection",
        LL_ACTION_SELECTION,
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
        f"scenario={scenario} seed={seed} model={model_name}"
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

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Case failed with exit code {completed.returncode}: {case_name}. "
            f"See {log_path}"
        )

    parsed = parse_result(log_text, case_name)
    parsed.update(
        {
            "scenario": scenario,
            "seed": str(seed),
            "model": model_name,
            "model_path": str(model_path),
            "gate_policy": GATE_POLICY,
            "gate_cadence": str(GATE_CADENCE),
            "ll_action_selection": LL_ACTION_SELECTION,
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
        raise FileNotFoundError(f"Lower-level PPO checkpoint not found: {model_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = model_label(model_path)
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "test_results" / "lower_level" / f"{model_name}_urgent_burst_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
    rows: list[dict[str, str]] = []
    for index, (scenario, seed) in enumerate(cases, start=1):
        rows.append(
            run_case(
                python_executable=sys.executable,
                base_config=base_config,
                model_path=model_path,
                output_dir=output_dir,
                model_name=model_name,
                scenario=scenario,
                seed=seed,
                case_index=index,
                total_cases=len(cases),
            )
        )

    summary_path = output_dir / f"{model_name}_urgent_burst_summary.csv"
    fieldnames = [
        "scenario",
        "seed",
        "model",
        "model_path",
        "mk",
        "td",
        "releases",
        "pair_flip_count",
        "machine_change_count",
        "flip",
        "mch",
        "elapsed",
        "gate_policy",
        "gate_cadence",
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
    print(
        f"[SUMMARY] fixed_protocol scenarios={','.join(SCENARIOS)} "
        f"seeds={','.join(str(seed) for seed in SEEDS)} "
        f"gate=cadence{GATE_CADENCE} ll={LL_ACTION_SELECTION}"
    )


if __name__ == "__main__":
    main()
