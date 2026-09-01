"""Merge fixed-protocol dynamic lower-level PPO results."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parents[1]
PRIOR_RESULTS = ROOT / (
    "test_results/lower_level/"
    "stabilityPPO_flip_mch1_comparison_with_reference_urgent_burst_20260826.csv"
)
NEW_RESULTS = {
    "stabilityPPO_vloss005": ROOT / (
        "test_results/lower_level/"
        "stabilityPPO_vloss005_urgent_burst_20260827_102910/"
        "stabilityPPO_vloss005_urgent_burst_summary.csv"
    ),
    "stabilityPPO_vloss05": ROOT / (
        "test_results/lower_level/"
        "stabilityPPO_vloss05_urgent_burst_20260827_103545/"
        "stabilityPPO_vloss05_urgent_burst_summary.csv"
    ),
}
OUTPUT_DETAILS = ROOT / (
    "test_results/lower_level/"
    "lower_ppo_dynamic_comparison_reference_stability_vloss_20260827.csv"
)
OUTPUT_SUMMARY = ROOT / (
    "test_results/lower_level/"
    "lower_ppo_dynamic_comparison_reference_stability_vloss_20260827_summary.csv"
)

MODEL_ORDER = (
    "referencePPO",
    "stabilityPPO",
    "stabilityPPO_vloss005",
    "stabilityPPO_vloss05",
)
EXPECTED_CASES = {
    (scenario, str(seed))
    for scenario in ("urgent", "burst_cluster")
    for seed in (1, 2, 3)
}
NUMERIC_FIELDS = (
    "mk",
    "td",
    "releases",
    "pair_flip_count",
    "machine_change_count",
    "flip",
    "mch",
    "elapsed",
)
SUMMARY_FIELDS = (
    "mk",
    "td",
    "releases",
    "flip",
    "mch",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_rows(rows: list[dict[str, str]], model: str) -> None:
    if len(rows) != len(EXPECTED_CASES):
        raise RuntimeError(
            f"{model}: expected {len(EXPECTED_CASES)} rows, got {len(rows)}"
        )
    cases = {(row["scenario"], row["seed"]) for row in rows}
    if cases != EXPECTED_CASES:
        raise RuntimeError(f"{model}: unexpected cases: {sorted(cases)}")
    for row in rows:
        if row.get("gate_policy") != "cadence":
            raise RuntimeError(f"{model}: gate policy is not cadence")
        if row.get("gate_cadence") != "1":
            raise RuntimeError(f"{model}: gate cadence is not 1")
        if row.get("ll_action_selection") != "greedy":
            raise RuntimeError(f"{model}: lower-level selection is not greedy")
        if row.get("return_code") != "0":
            raise RuntimeError(f"{model}: failed case {row['scenario']}-{row['seed']}")


def select_prior_rows() -> dict[str, dict[tuple[str, str], dict[str, str]]]:
    rows = read_csv(PRIOR_RESULTS)
    selected: dict[str, dict[tuple[str, str], dict[str, str]]] = {
        "referencePPO": {},
        "stabilityPPO": {},
    }
    for row in rows:
        source_model = row.get("model")
        if source_model == "referencePPO":
            model = "referencePPO"
        elif source_model == "stabilityPPO_flip01_mch1":
            # This is the same checkpoint later renamed to stabilityPPO.pth.
            model = "stabilityPPO"
        else:
            continue
        normalized = dict(row)
        normalized["model"] = model
        if model == "stabilityPPO":
            normalized["model_path"] = str(
                ROOT / "trained_weights/lower_level/stabilityPPO.pth"
            )
        selected[model][(row["scenario"], row["seed"])] = normalized

    result: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    for model, by_case in selected.items():
        if set(by_case) != EXPECTED_CASES:
            raise RuntimeError(
                f"{model}: prior result cases do not match fixed protocol"
            )
        result[model] = by_case
    return result


def load_all_rows() -> list[dict[str, str]]:
    by_model = select_prior_rows()
    for model, path in NEW_RESULTS.items():
        rows = read_csv(path)
        validate_rows(rows, model)
        by_model[model] = {
            (row["scenario"], row["seed"]): row for row in rows
        }

    all_rows: list[dict[str, str]] = []
    for scenario, seed in sorted(EXPECTED_CASES, key=lambda item: (item[0], int(item[1]))):
        for model in MODEL_ORDER:
            row = dict(by_model[model][(scenario, seed)])
            row["model"] = model
            all_rows.append(row)
    return all_rows


def write_details(rows: list[dict[str, str]]) -> None:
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
    with OUTPUT_DETAILS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, str]]) -> None:
    output_rows: list[dict[str, object]] = []
    for scenario in ("urgent", "burst_cluster", "all"):
        for model in MODEL_ORDER:
            subset = [
                row
                for row in rows
                if row["model"] == model
                and (scenario == "all" or row["scenario"] == scenario)
            ]
            result: dict[str, object] = {
                "scenario": scenario,
                "model": model,
                "n": len(subset),
            }
            for field in SUMMARY_FIELDS:
                values = [float(row[field]) for row in subset]
                result[f"{field}_mean"] = mean(values)
                result[f"{field}_std"] = pstdev(values)
            output_rows.append(result)

    fieldnames = ["scenario", "model", "n"]
    fieldnames.extend(
        f"{field}_{stat}"
        for field in SUMMARY_FIELDS
        for stat in ("mean", "std")
    )
    with OUTPUT_SUMMARY.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)


def main() -> None:
    rows = load_all_rows()
    write_details(rows)
    write_summary(rows)
    print(f"details={OUTPUT_DETAILS}")
    print(f"summary={OUTPUT_SUMMARY}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
