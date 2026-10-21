"""Rebase completed ep20 results onto cached state32/mch2; no simulations."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_mix_state32_comparison as shared
from analysis.run_baseline_sensitivity import check_close, read_csv, sha256, write_csv

NEW_SOURCE = ROOT / "analysis_results/ep20_e4_vs_previous_3s5_20261021/all_seed_results.csv"
OLD_SOURCE = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019/all_seed_results.csv"
OUTPUT = ROOT / "analysis_results/ep20_e4_vs_state32_mch2_3s5_20261021"
METHODS = {
    "ep20": "New state33 u200 epochs4 instance20",
    "state32": "HRL state32 (300 updates)",
    "mch2": "HRL original mch2 (300x15)",
    "slack0": "Slack<0 or no future machine work",
}


def load_results():
    rows = []
    for path, mapping in ((NEW_SOURCE, {"ep20": "ep20", "slack0": "slack0"}),
                          (OLD_SOURCE, {"state32": "state32", "mch2_300x15": "mch2"})):
        for source in read_csv(path):
            if source["Method_Key"] not in mapping:
                continue
            method = mapping[source["Method_Key"]]
            with patch.dict(shared.METHODS, METHODS):
                row = shared.canonical_row(source, method, path, "reused_no_simulation")
            check_close(row["OBJ"], source["OBJ"], "Common 50/50 objective")
            rows.append(row)
    expected = {(method, scenario, seed) for method in METHODS
                for scenario in shared.SCENARIOS for seed in shared.SEEDS}
    actual = {(r["Method_Key"], r["Scenario"], int(r["Seed"])) for r in rows}
    if len(rows) != 60 or actual != expected:
        raise ValueError("Expected 60 unique paired results")
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"]
              for r in rows if r["Method_Key"] == "ep20"}
    for row in rows:
        shared.verify_row(row, hashes)
    return rows


def main():
    before = {str(path): sha256(path) for path in (NEW_SOURCE, OLD_SOURCE)}
    rows = load_results()
    tables, numeric, paired, overview = [], [], [], []
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT / "all_seed_results.csv", rows)
    for scenario in (*shared.SCENARIOS, "All"):
        local = []
        groups = {method: [r for r in rows if r["Method_Key"] == method
                           and (scenario == "All" or r["Scenario"] == scenario)] for method in METHODS}
        for method, group in groups.items():
            raw = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            table = dict(raw)
            for field, label in shared.METRICS.items():
                mean = statistics.fmean(float(r[field]) for r in group)
                std = statistics.pstdev(float(r[field]) for r in group)
                raw[field + "_Mean"], raw[field + "_Std"] = mean, std
                table[label] = f"{mean:.2f}({std:.2f})"
            numeric.append(raw)
            tables.append(table)
            local.append(table)
        write_csv(OUTPUT / "tables" / f"{scenario}.csv", local)
        new_mean = statistics.fmean(float(r["OBJ"]) for r in groups["ep20"])
        summary = {"Scenario": scenario, "New_OBJ": new_mean}
        for reference in ("state32", "mch2", "slack0"):
            controls = {(r["Scenario"], int(r["Seed"])): r for r in groups[reference]}
            deltas = []
            for row in groups["ep20"]:
                old = controls[(row["Scenario"], int(row["Seed"]))]
                delta = float(row["OBJ"]) - float(old["OBJ"])
                deltas.append(delta)
                if scenario != "All":
                    paired.append({"Scenario": scenario, "Seed": row["Seed"], "Reference": reference,
                                   "New_OBJ": row["OBJ"], "Reference_OBJ": old["OBJ"],
                                   "OBJ_Change_Pct": 100 * (float(row["OBJ"]) / float(old["OBJ"]) - 1),
                                   **{"Delta_" + field: float(row[field]) - float(old[field])
                                      for field in shared.METRICS}})
            ref_mean = statistics.fmean(float(r["OBJ"]) for r in groups[reference])
            summary.update({reference + "_OBJ": ref_mean,
                            reference + "_Change_Pct": 100 * (new_mean / ref_mean - 1),
                            reference + "_Wins": sum(delta < 0 for delta in deltas),
                            reference + "_Cases": len(deltas)})
        overview.append(summary)
    write_csv(OUTPUT / "comparison_table.csv", tables)
    write_csv(OUTPUT / "summary_statistics.csv", numeric)
    write_csv(OUTPUT / "paired_differences.csv", paired)
    write_csv(OUTPUT / "objective_comparison.csv", overview)
    if any(sha256(path) != wanted for path, wanted in before.items()):
        raise RuntimeError("Historical inputs changed")
    (OUTPUT / "verification.json").write_text(json.dumps({
        "new_simulations": 0, "reused_results": 60, "paired_instances": 15,
        "source_sha256": before, "source_files_unchanged": True,
        "all_event_logs_and_common_objectives_verified": True,
        "methods": METHODS,
        "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
        "comparison_limit": "Historical full-method comparisons, not isolated state/hyperparameter ablations.",
    }, indent=2), encoding="utf-8")
    print(json.dumps(overview, indent=2))
    print(f"[COMPLETE] No simulations; state32/mch2 controls: {OUTPUT}")


if __name__ == "__main__":
    main()
