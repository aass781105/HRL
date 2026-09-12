"""Compare fixed-backbone insertion methods with the two lower-level PPOs.

This consumes completed CSV runs only. It does not regenerate cases or run a
solver. The summary is grouped by inserted-job count and due-date tightness.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], name: str) -> float:
    value = row.get(name, "")
    return float(value) if value not in (None, "") else math.nan


def case_key(row: dict[str, str]) -> tuple[int, int, str, float, float]:
    due = row.get("due_group", row.get("due", ""))
    return (
        int(row["seed"]),
        int(row["new_jobs"]),
        str(due),
        round(number(row, "k"), 6),
        round(number(row, "tcut_ratio"), 6),
    )


def normalize_insertion(row: dict[str, str]) -> dict[str, object]:
    method = "greedy_insertion" if row["method"] == "insertion" else row["method"]
    return {
        "seed": int(row["seed"]),
        "new_jobs": int(row["new_jobs"]),
        "due_group": row["due"],
        "k": number(row, "k"),
        "tcut_ratio": number(row, "tcut_ratio"),
        "method": method,
        "mk": number(row, "mk"),
        "td_old": number(row, "old_td"),
        "td_new": number(row, "new_td"),
        "td_total": number(row, "td"),
        "objective": number(row, "objective"),
        "runtime_ms": number(row, "runtime_ms"),
        "old_flip": number(row, "flip"),
        "old_mchg": number(row, "mchg"),
        "source": "optimized greedy insertion run",
    }


def normalize_legacy(row: dict[str, str]) -> dict[str, object]:
    method = row["method"]
    if method == "full_ppo_reference":
        display = "Reference PPO"
        source = "full PPO benchmark"
    elif method == "full_ppo_stability":
        display = "Stability PPO"
        source = "full PPO benchmark"
    else:
        raise ValueError(f"Unexpected legacy method: {method}")
    return {
        "seed": int(row["seed"]),
        "new_jobs": int(row["new_jobs"]),
        "due_group": row["due_group"],
        "k": number(row, "k"),
        "tcut_ratio": number(row, "tcut_ratio"),
        "method": display,
        "mk": number(row, "mk_after"),
        "td_old": number(row, "td_old_after"),
        "td_new": number(row, "td_new_after"),
        "td_total": number(row, "td_total_after"),
        "objective": number(row, "objective_after"),
        "runtime_ms": number(row, "runtime_ms"),
        "old_flip": number(row, "old_flip_count"),
        "old_mchg": number(row, "old_machine_change_count"),
        "source": source,
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return math.nan, math.nan
    return statistics.mean(clean), (statistics.stdev(clean) if len(clean) > 1 else 0.0)


SUMMARY_FIELDS = [
    "new_jobs", "due_group", "method", "cases",
    "mk_mean", "mk_std",
    "td_old_mean", "td_old_std", "td_new_mean", "td_new_std",
    "td_total_mean", "td_total_std",
    "objective_mean", "objective_std", "runtime_ms_mean", "runtime_ms_std",
    "old_flip_mean", "old_flip_std", "old_mchg_mean", "old_mchg_std",
]


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["new_jobs"]), str(row["due_group"]), str(row["method"]))].append(row)
    output = []
    metric_names = [
        ("mk", "mk"),
        ("td_old", "td_old"),
        ("td_new", "td_new"),
        ("td_total", "td_total"),
        ("objective", "objective"),
        ("runtime_ms", "runtime_ms"),
        ("old_flip", "old_flip"),
        ("old_mchg", "old_mchg"),
    ]
    for (new_jobs, due_group, method), items in sorted(grouped.items()):
        result: dict[str, object] = {
            "new_jobs": new_jobs,
            "due_group": due_group,
            "method": method,
            "cases": len(items),
        }
        for name, source in metric_names:
            average, deviation = mean_std([float(item[source]) for item in items])
            result[f"{name}_mean"] = average
            result[f"{name}_std"] = deviation
        output.append(result)
    return output


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{float(value):.2f}"


def report(summary: list[dict[str, object]], output: Path, insertion_run: Path, ppo_run: Path) -> None:
    methods = []
    for row in summary:
        method = str(row["method"])
        if method not in methods:
            methods.append(method)
    method_order = [
        "Reference PPO", "Stability PPO", "inc_all", "inc_dual_local",
        "greedy_insertion", "frontier2",
        "inc_multistart_beam3_local", "inc_multistart_beam5_local",
    ]
    methods = [method for method in method_order if method in methods] + [
        method for method in methods if method not in method_order
    ]
    by_group = {(int(row["new_jobs"]), str(row["due_group"]), str(row["method"])): row for row in summary}
    lines = [
        "# 插單方法與兩個 PPO 比較",
        "",
        "## 比較定義",
        "",
        "- `Reference PPO`、`Stability PPO`：完整重排 post-cut 子問題，作為 PPO 基準；不受固定 Backbone 插單限制。",
        "- 其餘方法：固定舊工序機台與相對順序，只插入新工序；已開始舊工序固定，future 舊工序只允許延後。",
        "- 每個 cell 為該組案例的 `mean (std)`；時間為來源 CSV 記錄的 solver/runtime 毫秒。",
        "- `TD total = old TD + new TD`；另外保留 old/new TD 方便判斷代價來源。",
        f"- Insertion source: `{insertion_run}`",
        f"- PPO source: `{ppo_run}`",
        "",
    ]
    for new_jobs in [1, 3, 5]:
        lines += [f"## 插入 {new_jobs} 筆", ""]
        for due in ["normal", "urgent"]:
            lines += [f"### {due.title()} due", "", "| Method | MK | TD old | TD new | TD total | Runtime ms | Flip | MChg |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for method in methods:
                row = by_group.get((new_jobs, due, method))
                if row is None:
                    continue
                lines.append(
                    f"| {method} | {fmt(row['mk_mean'])} ({fmt(row['mk_std'])}) | "
                    f"{fmt(row['td_old_mean'])} ({fmt(row['td_old_std'])}) | "
                    f"{fmt(row['td_new_mean'])} ({fmt(row['td_new_std'])}) | "
                    f"{fmt(row['td_total_mean'])} ({fmt(row['td_total_std'])}) | "
                    f"{fmt(row['runtime_ms_mean'])} ({fmt(row['runtime_ms_std'])}) | "
                    f"{fmt(row['old_flip_mean'])} ({fmt(row['old_flip_std'])}) | "
                    f"{fmt(row['old_mchg_mean'])} ({fmt(row['old_mchg_std'])}) |"
                )
            lines.append("")
    lines += [
        "## 解讀注意事項",
        "",
        "- PPO 與固定 Backbone 插入法不是完全相同的可行域；PPO 可更改舊排程，因此不能只以 TD 直接宣稱插入法支配 PPO。",
        "- Runtime 來自各方法原始 benchmark 的計時邊界；適合做本專案內相對比較，若要做正式速度結論仍應在同一 runner 再跑一次。",
        "- `old_flip`、`old_mchg` 對插入方法應為 0；PPO 的非零值反映其完整重排行為，不是插入方法的穩定性錯誤。",
        "",
    ]
    (output / "ppo_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--insertion-run", default="analysis_results/insertion_optimization/20260906_220839")
    parser.add_argument("--ppo-run", default="analysis_results/urgent_insertion_benchmark_position_cap0/20260906_174040")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    insertion_run = Path(args.insertion_run)
    ppo_run = Path(args.ppo_run)
    if not insertion_run.is_absolute():
        insertion_run = ROOT / insertion_run
    if not ppo_run.is_absolute():
        ppo_run = ROOT / ppo_run
    output = Path(args.output_dir) if args.output_dir else insertion_run / "ppo_comparison"
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    insertion_raw = [normalize_insertion(row) for row in read_csv(insertion_run / "results.csv")]
    ppo_raw = [normalize_legacy(row) for row in read_csv(ppo_run / "summary.csv")
               if row["method"] in {"full_ppo_reference", "full_ppo_stability"}]
    if not insertion_raw or not ppo_raw:
        raise RuntimeError("Missing insertion or PPO rows.")

    insertion_keys = {case_key(row) for row in insertion_raw}
    ppo_keys = {case_key(row) for row in ppo_raw}
    if insertion_keys != ppo_keys:
        missing_in_ppo = sorted(insertion_keys - ppo_keys)
        missing_insertion = sorted(ppo_keys - insertion_keys)
        raise RuntimeError(
            f"Case mismatch: insertion-only={missing_in_ppo[:3]}, ppo-only={missing_insertion[:3]}"
        )
    if len(insertion_keys) != 60:
        raise RuntimeError(f"Expected 60 paired cases, found {len(insertion_keys)}")

    rows = insertion_raw + ppo_raw
    fields = ["seed", "new_jobs", "due_group", "k", "tcut_ratio", "method", "mk",
              "td_old", "td_new", "td_total", "objective", "runtime_ms", "old_flip",
              "old_mchg", "source"]
    write_csv(output / "paired_case_results.csv", rows, fields)
    summary = aggregate(rows)
    write_csv(output / "comparison_summary.csv", summary, SUMMARY_FIELDS)
    for new_jobs in [1, 3, 5]:
        write_csv(output / f"comparison_new{new_jobs}.csv",
                  [row for row in summary if int(row["new_jobs"]) == new_jobs], SUMMARY_FIELDS)
    report(summary, output, insertion_run, ppo_run)
    print(f"[DONE] paired cases={len(insertion_keys)} methods={len({str(row['method']) for row in rows})}")
    print(f"[DONE] output={output}")


if __name__ == "__main__":
    main()
