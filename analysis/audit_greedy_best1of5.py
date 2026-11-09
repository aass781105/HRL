"""Audit one real insertion per Greedy and final cleanup, independent of trial solves."""

from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import inspect_run, read_csv, sha256, write_csv
from analysis.run_greedy_best1of5_comparison import OUTPUT, validate


def main():
    rows = read_csv(OUTPUT / "all_seed_results.csv")
    old = read_csv(OUTPUT / "original_results.csv")
    validate(rows, old, 160, complete=True)
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    assert all(sha256(ROOT / name) == digest for name, digest in manifest["inputs_sha256"].items())
    assert len(read_csv(OUTPUT / "all_step_results.csv")) == 800
    summaries = []
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], 160, "s050p050")
        audit = read_csv(row["Candidate_Audit_Path"])
        groups = {}
        for trial in audit:
            groups.setdefault(int(trial["Query_ID"]), []).append(trial)
        selected = [trial for trial in audit if int(trial["Selected"])]
        regular_jobs, cleanup_jobs, previous_buffer = 0, 0, 0
        for i, step in enumerate(steps):
            before, after = int(step["Buffer_Jobs_Before"]), int(step["Buffer_Jobs_After"])
            assert before == previous_buffer + 1, "Arrival/buffer accounting mismatch"
            action = int(step["Action_Executed"])
            released = 1 if action == 2 else before if action == 1 else 0
            regular_jobs += released
            extra = before - released - after
            if i < 159:
                assert extra == 0, "Nonterminal Greedy must release only one job"
            else:
                assert extra >= 0 and after == 0
                cleanup_jobs = extra
            previous_buffer = after
        assert regular_jobs + cleanup_jobs == 160
        cleanup_releases = (int(row["Release_Count"]) - 1 - int(row["Executed_PPO_Count"])
                            - int(row["Executed_Greedy_Count"]))
        assert cleanup_releases >= 0 and bool(cleanup_jobs) == bool(cleanup_releases)
        ranks = Counter(int(trial["Candidate_Rank"]) for trial in selected)
        summary = {"Seed": row["Seed"], "Greedy_Actions": len(selected), "Candidate_Trials": len(audit),
            **{f"Selected_Rank_{rank}": ranks[rank] for rank in range(1, 6)},
            "Selected_Positive_Tail_Slack": sum(float(t["Tail_Slack"]) > 0 for t in selected),
            "Skipped_Negative_Min_Slack": sum(
                int(t["Candidate_Rank"]) > 1 and float(groups[int(t["Query_ID"])][0]["Tail_Slack"]) < 0
                for t in selected),
            "Model_PPO_Choices": row["PPO_Count"], "Terminal_Cleanup_Releases_Derived": cleanup_releases,
            "Terminal_Cleanup_Jobs_Derived": cleanup_jobs, "Regular_Gate_Released_Jobs": regular_jobs,
            "Buffer_Max_Before": max(int(s["Buffer_Jobs_Before"]) for s in steps)}
        summaries.append(summary)
    write_csv(OUTPUT / "selection_and_terminal_cleanup_audit.csv", summaries)
    readme = OUTPUT / "README.md"
    note = ("\n## Cleanup Audit\n\nThe legacy Terminal_Flush_Count field counts explicit FLUSH log "
            "records. With all-step logging, terminal cleanup is folded into the final STEP and "
            "may have zero explicit records. selection_and_terminal_cleanup_audit.csv derives "
            "actual cleanup releases from total releases minus initialization and executed gate "
            "actions, and cleanup job counts from final buffer accounting. Every arrival/job is "
            "accounted for; every nonterminal Greedy commits exactly one job. Model PPO choice "
            "counts exclude automatic terminal PPO cleanup.\n")
    if "## Cleanup Audit" not in readme.read_text(encoding="utf-8"):
        readme.write_text(readme.read_text(encoding="utf-8") + note, encoding="utf-8")
    print("PASS: 5 paired runs, 800 steps, current inputs unchanged, one-job real commits, all 160 arrivals accounted for.")
    print("AUDITS", json.dumps(summaries))
    for row in read_csv(OUTPUT / "summary_statistics.csv"):
        fields = ["Makespan", "Tardiness", "Stability_Cost", "Configured_OBJ", "PPO_Count", "Greedy_Count", "Elapsed_Time_Sec"]
        print(row["Method"], *[f"{float(row[f+'_Mean']):.2f}({float(row[f+'_Std']):.2f})" for f in fields], sep=" | ")
    scores = [float(r["Configured_OBJ"]) for r in rows]
    for name in ("original_results.csv", "min1_reference_results.csv"):
        reference = read_csv(OUTPUT / name)
        index = {r["Seed"]: float(r["Configured_OBJ"]) for r in reference}
        print(name, "improvement_pct", 100*(1-statistics.fmean(scores)/statistics.fmean(index.values())),
              "seed_wins", sum(float(r["Configured_OBJ"]) < index[r["Seed"]] for r in rows))


if __name__ == "__main__":
    main()
