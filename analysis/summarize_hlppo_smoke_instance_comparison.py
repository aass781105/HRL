"""Combine fixed-training-instance HLPPO and slack<0 evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "analysis_results" / "smoke_train_instance_comparison"
DEFAULT_BURST_ROOT = PROJECT_ROOT / "analysis_results" / "smkc"

CASES = (
    ("urgent", 42, "HLPPO_smoke_urgent_fixed200", "urgent_model_urgent_seed42"),
    ("baseline", 42, "HLPPO_smoke_mix3_fixed200", "mix3_model_baseline_seed42"),
    ("urgent", 100042, "HLPPO_smoke_mix3_fixed200", "mix3_model_urgent_seed100042"),
    ("burst_cluster", 200042, "HLPPO_smoke_mix3_fixed200", "mix3_model_burst_cluster_seed200042"),
)

FIELDS = (
    "Scenario", "Instance_Seed", "Checkpoint", "Method", "Makespan", "Tardiness",
    "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count", "OBJ",
    "HOLD_Count", "PPO_Count", "Greedy_Count", "APP_Count", "Release_Count",
    "APP_Eligible_Events", "APP_Candidate_Job_Opportunities", "APP_Chosen_When_Eligible",
    "APP_Available_But_PPO", "APP_Available_But_Greedy", "APP_Available_But_HOLD",
    "Mean_P_APP_When_Eligible", "Mean_P_HOLD_When_Eligible", "Probe_Event",
    "Probe_From_Action", "Probe_APP_Candidates", "Probe_Buffer_Jobs", "Probe_Delta_MK",
    "Probe_Delta_TD", "Probe_Delta_OBJ", "Probe_Local_Delta_MK",
    "Probe_Local_Delta_TD", "Probe_Local_Delta_ASD", "Probe_Local_Delta_Flip",
    "Probe_Local_Delta_MCh", "Aligned_Event_Count", "Max_Time_Diff",
    "Max_Buffer_Count_Diff", "Max_Ordinary_Slack_Diff", "Arrival_Times_Aligned",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def find_row(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    for row in rows:
        if all(str(row.get(key, "")) == value for key, value in criteria.items()):
            return row
    raise KeyError(f"No row matched {criteria}")


def compare_event_stream(policy_rows: list[dict[str, str]], slack_log: Path) -> dict[str, object]:
    slack_rows = [
        row for row in read_csv(slack_log)
        if row.get("Record_Type") == "STEP"
    ]
    if len(policy_rows) != len(slack_rows):
        return {
            "Aligned_Event_Count": min(len(policy_rows), len(slack_rows)),
            "Max_Time_Diff": float("inf"),
            "Max_Buffer_Count_Diff": -1,
            "Max_Ordinary_Slack_Diff": float("inf"),
            "Arrival_Times_Aligned": False,
        }

    pairs = zip(policy_rows, slack_rows)
    time_diff = max(
        abs(float(policy["time"]) - float(rule["Time"]))
        for policy, rule in pairs
    )
    pairs = zip(policy_rows, slack_rows)
    buffer_diff = max(
        abs(int(policy["buffer_jobs"]) - int(rule["Buffer_Jobs_Before"]))
        for policy, rule in pairs
    )
    pairs = zip(policy_rows, slack_rows)
    slack_diff = max(
        abs(float(policy["buffer_min_slack"]) - float(rule["Buffer_Min_Slack"]))
        for policy, rule in pairs
    )
    return {
        "Aligned_Event_Count": len(policy_rows),
        "Max_Time_Diff": time_diff,
        "Max_Buffer_Count_Diff": buffer_diff,
        "Max_Ordinary_Slack_Diff": slack_diff,
        "Arrival_Times_Aligned": time_diff < 1e-5,
    }


def mean_probability(rows: list[dict[str, str]], field: str) -> float:
    eligible = [row for row in rows if int(row["app_eligible_count"]) > 0]
    if not eligible:
        return 0.0
    return sum(float(row[field]) for row in eligible) / len(eligible)


def append_metrics(
    *,
    output: list[dict[str, object]],
    case: tuple[str, int, str, str],
    method: str,
    metrics: dict[str, str],
    app: dict[str, object] | None,
    probe: dict[str, str] | None,
    probe_local: dict[str, float] | None,
    alignment: dict[str, object],
) -> None:
    scenario, seed, checkpoint, _ = case
    row: dict[str, object] = {
        "Scenario": scenario,
        "Instance_Seed": seed,
        "Checkpoint": checkpoint,
        "Method": method,
        "Makespan": float(metrics["makespan"] if method == "HLPPO" else metrics["Makespan"]),
        "Tardiness": float(metrics["total_tardiness"] if method == "HLPPO" else metrics["Tardiness"]),
        "Abs_Start_Time_Deviation": float(metrics["abs_start_time_deviation"] if method == "HLPPO" else metrics["Abs_Start_Time_Deviation"]),
        "Pair_Flip_Count": int(metrics["pair_flip_count"] if method == "HLPPO" else metrics["Pair_Flip_Count"]),
        "Machine_Change_Count": int(metrics["machine_change_count"] if method == "HLPPO" else metrics["Machine_Change_Count"]),
        "OBJ": float(metrics["obj"] if method == "HLPPO" else metrics["OBJ"]),
        "Release_Count": int(metrics["release_count"] if method == "HLPPO" else metrics["Release_Count"]),
        **alignment,
    }
    action_keys = ("hold", "ppo", "greedy", "app") if method == "HLPPO" else ("HOLD", "PPO", "Greedy", "App")
    for action, source_key in zip(("HOLD", "PPO", "Greedy", "APP"), action_keys):
        row[f"{action}_Count"] = int(
            metrics[f"count_{source_key.lower()}"] if method == "HLPPO"
            else metrics[f"{source_key}_Count"]
        )
    if app is not None:
        row.update({
            "APP_Eligible_Events": int(app["events_with_app_candidates"]),
            "APP_Candidate_Job_Opportunities": int(app["total_app_candidate_job_opportunities"]),
            "APP_Chosen_When_Eligible": int(app["app_chosen_when_available"]),
            "APP_Available_But_PPO": int(app["app_available_but_policy_chose_ppo"]),
            "APP_Available_But_Greedy": int(app["app_available_but_policy_chose_greedy"]),
            "APP_Available_But_HOLD": int(app["app_available_but_policy_chose_hold"]),
            "Mean_P_APP_When_Eligible": float(app["mean_prob_app_when_eligible"]),
            "Mean_P_HOLD_When_Eligible": float(app["mean_prob_hold_when_eligible"]),
        })
    if probe is not None:
        row.update({
            "Probe_Event": int(probe["forced_app_event"]),
            "Probe_From_Action": probe["forced_from_action"],
            "Probe_APP_Candidates": int(probe["app_eligible_count_at_probe"]),
            "Probe_Buffer_Jobs": int(probe["buffer_jobs_at_probe"]),
            "Probe_Delta_MK": float(probe["delta_makespan_vs_policy"]),
            "Probe_Delta_TD": float(probe["delta_tardiness_vs_policy"]),
            "Probe_Delta_OBJ": float(probe["delta_obj_vs_policy"]),
        })
    if probe_local is not None:
        row.update(probe_local)
    output.append(row)


def write_report(rows: list[dict[str, object]], output_root: Path) -> None:
    csv_path = output_root / "training_instance_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    md_path = output_root / "training_instance_comparison.md"
    columns = (
        "Scenario", "Instance_Seed", "Method", "Makespan", "Tardiness", "ASD",
        "Flip", "MCh", "OBJ", "HOLD_Count", "PPO_Count", "Greedy_Count", "APP_Count",
    )
    names = {
        "ASD": "Abs_Start_Time_Deviation",
        "Flip": "Pair_Flip_Count",
        "MCh": "Machine_Change_Count",
    }
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Smoke training-instance comparison\n\n")
        handle.write("Both methods used the same scenario/seed; all arrival timestamps were checked. Buffer and slack differences are policy-dependent.\n\n")
        handle.write("OBJ = 0.5*MK + 0.5*TD + 0.001*ASD + 0.1*Flip + MCh. Action counts are executed actions; a terminal forced release can appear as PPO.\n\n")
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            cells = []
            for column in columns:
                key = names.get(column, column)
                value = row.get(key, "")
                if isinstance(value, float):
                    value = f"{value:.3f}"
                cells.append(str(value))
            handle.write("| " + " | ".join(cells) + " |\n")
        handle.write("\nAPP availability and one-event counterfactual diagnostics are in the CSV columns.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--burst-results-root", type=Path, default=DEFAULT_BURST_ROOT)
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    slack_rows: dict[tuple[str, int], dict[str, str]] = {}
    for path in (
        results_root / "slack0" / "all_seed_results.csv",
        args.burst_results_root.resolve() / "all_seed_results.csv",
    ):
        if path.is_file():
            for row in read_csv(path):
                slack_rows[(row["Scenario"], int(row["Seed"]))] = row

    output_rows: list[dict[str, object]] = []
    for case in CASES:
        scenario, seed, _, directory = case
        case_root = results_root / directory
        policy_rows = read_csv(case_root / "scenario_summary.csv")
        policy = find_row(policy_rows, scenario="policy")
        probe = next((row for row in policy_rows if row["scenario"] != "policy"), None)
        metadata = json.loads((case_root / "run_metadata.json").read_text(encoding="utf-8"))
        trace = read_csv(case_root / "policy_event_trace.csv")
        app = metadata["app_diagnostics"]
        app["mean_prob_app_when_eligible"] = mean_probability(trace, "prob_app")
        app["mean_prob_hold_when_eligible"] = mean_probability(trace, "prob_hold")
        app["scenario"] = scenario
        app["instance_seed"] = seed
        rule = slack_rows[(scenario, seed)]
        release_logs = list(Path(rule["Output_Dir"]).glob("*_ppo_release_log.csv"))
        if len(release_logs) != 1:
            raise FileNotFoundError(f"Expected one release log for {scenario}/{seed}, found {release_logs}")
        alignment = compare_event_stream(trace, release_logs[0])
        probe_local = None
        if probe is not None:
            event_id = int(probe["forced_app_event"])
            rollout_rows = read_csv(case_root / "rollout_event_traces.csv")
            base_event = find_row(
                rollout_rows, scenario="policy", event_id=str(event_id)
            )
            app_event = find_row(
                rollout_rows, scenario=f"APP_at_{event_id:03d}", event_id=str(event_id)
            )
            local_fields = (
                ("Probe_Local_Delta_MK", "mk_after"),
                ("Probe_Local_Delta_TD", "td_after"),
                ("Probe_Local_Delta_ASD", "release_asd"),
                ("Probe_Local_Delta_Flip", "release_flip"),
                ("Probe_Local_Delta_MCh", "release_machine_change"),
            )
            probe_local = {
                output_key: float(app_event[field]) - float(base_event[field])
                for output_key, field in local_fields
            }
        append_metrics(
            output=output_rows, case=case, method="HLPPO", metrics=policy,
            app=app, probe=probe, probe_local=probe_local, alignment=alignment,
        )
        append_metrics(
            output=output_rows, case=case, method="Slack<0-PPO", metrics=rule,
            app=None, probe=None, probe_local=None, alignment=alignment,
        )
        metadata_path = case_root / "app_diagnostics.csv"
        with metadata_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(app.keys()))
            writer.writeheader()
            writer.writerow(app)

    write_report(output_rows, results_root)
    print(f"[CSV] {results_root / 'training_instance_comparison.csv'}")
    print(f"[MD] {results_root / 'training_instance_comparison.md'}")
    for row in output_rows:
        print(
            f"{row['Scenario']}/{row['Instance_Seed']} {row['Method']}: "
            f"MK={row['Makespan']:.3f} TD={row['Tardiness']:.3f} OBJ={row['OBJ']:.3f} "
            f"actions={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}/{row['APP_Count']} "
            f"arrival_times_aligned={row['Arrival_Times_Aligned']}"
        )


if __name__ == "__main__":
    main()
