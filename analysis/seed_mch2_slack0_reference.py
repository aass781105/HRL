"""Seed fresh MCh=2 comparison folders with existing Slack<0-PPO results."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis_results" / "m300_s50_future" / "all_seed_results.csv"
OUTPUT_ROOTS = (
    ROOT / "analysis_results" / "m300_s50_mch2_r3",
    ROOT / "analysis_results" / "m300_s50_mch2",
)
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1200001, 1200002, 1200003)


def main() -> None:
    with SOURCE.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [row for row in reader if row["Method"] == "Slack<0-PPO"]

    expected = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
    actual = {(row["Scenario"], int(row["Seed"])) for row in rows}
    if actual != expected:
        raise ValueError(f"Expected 9 Slack<0-PPO scenario/seed rows; got {sorted(actual)}")

    for row in rows:
        obj = (
            0.5 * float(row['Makespan'])
            + 0.5 * float(row['Tardiness'])
            + 0.001 * float(row['Abs_Start_Time_Deviation'])
            + 0.1 * float(row['Pair_Flip_Count'])
            + 2.0 * float(row['Machine_Change_Count'])
        )
        row["OBJ"] = f"{obj:.9f}"

    for output_root in OUTPUT_ROOTS:
        output_root.mkdir(parents=True, exist_ok=True)
        output_path = output_root / "all_seed_results.csv"
        with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} reused reference rows: {output_path}")


if __name__ == "__main__":
    main()
