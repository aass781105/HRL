"""Build compact MK / TD comparison tables for the current lower-level tests."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "test_results" / "lower_level"

MODEL_COLUMNS = (
    "old_ppo",
    "fresh100_nostab",
    "fresh50_nostab",
    "fresh50_stabstate",
)

STATIC_SUMMARIES = {
    "old_ppo": ROOT / "test_results/lower_level/range_due_test_ll_u1030_esttd_odprog_ptscale_sample10_20260824_090112/090112_summary_by_scale.csv",
    "fresh100_nostab": ROOT / "test_results/lower_level/range_due_test_ll_fresh100_nostab_20_30_sample10_20260824_082538/082538_summary_by_scale.csv",
    "fresh50_nostab": ROOT / "test_results/lower_level/range_due_test_ll_fresh50_nostab_20_30_sample10_20260824_082656/082656_summary_by_scale.csv",
    "fresh50_stabstate": ROOT / "test_results/lower_level/range_due_test_ll_fresh50_stabstate_20_30_sample10_20260824_082814/082814_summary_by_scale.csv",
}

DYNAMIC_RUNS = {
    "urgent-seed1": {
        "old_ppo": "plots/global/20260824_090150_cad1_oldppo_urgent_s01_seed001/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_082930_cad1_fresh100_urgent_s01_seed001/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_083451_cad1_fresh50_urgent_s01_seed001/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_083834_cad1_stabstate_urgent_s01_seed001/sample_runs_summary.csv",
    },
    "urgent-seed2": {
        "old_ppo": "plots/global/20260824_090300_cad1_oldppo_urgent_s02_seed002/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_083121_cad1_fresh100_urgent_s02_seed002/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_083558_cad1_fresh50_urgent_s02_seed002/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_083958_cad1_stabstate_urgent_s02_seed002/sample_runs_summary.csv",
    },
    "urgent-seed3": {
        "old_ppo": "plots/global/20260824_090420_cad1_oldppo_urgent_s03_seed003/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_083344_cad1_fresh100_urgent_s03_seed003/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_083724_cad1_fresh50_urgent_s03_seed003/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_084135_cad1_stabstate_urgent_s03_seed003/sample_runs_summary.csv",
    },
    "burst_cluster-seed1": {
        "old_ppo": "plots/global/20260824_090519_cad1_oldppo_burst_cluster_s01_seed001/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_084933_cad1_fresh100_burst_cluster_s01_seed001/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_085315_cad1_fresh50_burst_cluster_s01_seed001/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_085629_cad1_stabstate_burst_cluster_s01_seed001/sample_runs_summary.csv",
    },
    "burst_cluster-seed2": {
        "old_ppo": "plots/global/20260824_090617_cad1_oldppo_burst_cluster_s02_seed002/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_085043_cad1_fresh100_burst_cluster_s02_seed002/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_085416_cad1_fresh50_burst_cluster_s02_seed002/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_085734_cad1_stabstate_burst_cluster_s02_seed002/sample_runs_summary.csv",
    },
    "burst_cluster-seed3": {
        "old_ppo": "plots/global/20260824_090738_cad1_oldppo_burst_cluster_s03_seed003/sample_runs_summary.csv",
        "fresh100_nostab": "plots/global/20260824_085221_cad1_fresh100_burst_cluster_s03_seed003/sample_runs_summary.csv",
        "fresh50_nostab": "plots/global/20260824_085536_cad1_fresh50_burst_cluster_s03_seed003/sample_runs_summary.csv",
        "fresh50_stabstate": "plots/global/20260824_085902_cad1_stabstate_burst_cluster_s03_seed003/sample_runs_summary.csv",
    },
}


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def format_pair(makespan: float, tardiness: float) -> str:
    return f"{makespan:.3f} / {tardiness:.3f}"


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case", *MODEL_COLUMNS]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_static() -> list[dict[str, str]]:
    summaries = {
        model: {row["scale"]: row for row in read_rows(path)}
        for model, path in STATIC_SUMMARIES.items()
    }
    cases = list(summaries["old_ppo"])
    rows = []
    for case in cases:
        row = {"case": case}
        for model in MODEL_COLUMNS:
            values = summaries[model][case]
            row[model] = format_pair(
                float(values["makespan_mean"]),
                float(values["total_tardiness_mean"]),
            )
        rows.append(row)
    return rows


def build_dynamic() -> list[dict[str, str]]:
    rows = []
    for case, model_paths in DYNAMIC_RUNS.items():
        row = {"case": case}
        for model in MODEL_COLUMNS:
            values = read_rows(ROOT / model_paths[model])
            mean_row = next((item for item in values if item.get("run") == "mean"), values[0])
            row[model] = format_pair(
                float(mean_row["makespan"]),
                float(mean_row["total_tardiness"]),
            )
        rows.append(row)
    return rows


def main() -> None:
    static_path = OUTPUT_DIR / "lower_ppo_static_comparison.csv"
    dynamic_path = OUTPUT_DIR / "lower_ppo_dynamic_comparison.csv"
    static_rows = build_static()
    dynamic_rows = build_dynamic()
    write_csv(static_path, static_rows)
    write_csv(dynamic_path, dynamic_rows)
    print(f"Static comparison: {static_path}")
    print(f"Dynamic comparison: {dynamic_path}")
    print(f"Static rows: {len(static_rows)} | Dynamic rows: {len(dynamic_rows)}")


if __name__ == "__main__":
    main()
