"""Separate insertion-risk prediction from final method preference."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import read_csv, write_csv
from analysis.validate_op1_slack_matched import OUTPUT


def auc(scores, labels):
    positive = [s for s, y in zip(scores, labels) if y]
    negative = [s for s, y in zip(scores, labels) if not y]
    if not positive or not negative:
        return None
    return sum((a > b) + .5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))


def risk_summary(rows, field):
    labels = [float(r["Candidate_TD"]) > 1e-7 for r in rows]
    scores = [-float(r[field]) for r in rows]
    predictions = [float(r[field]) < 0 for r in rows]
    tp = sum(y and p for y, p in zip(labels, predictions))
    fn = sum(y and not p for y, p in zip(labels, predictions))
    fp = sum(not y and p for y, p in zip(labels, predictions))
    tn = sum(not y and not p for y, p in zip(labels, predictions))
    return {"N": len(rows), "Signal": field, "Candidate_Tardy_N": sum(labels),
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "Recall": tp / (tp + fn) if tp + fn else None,
            "Precision": tp / (tp + fp) if tp + fp else None,
            "Specificity": tn / (tn + fp) if tn + fp else None,
            "ROC_AUC": auc(scores, labels)}


def main():
    rows = read_csv(OUTPUT / "all_native_greedy_events.csv")
    risk = []
    for name in ("all", "baseline", "urgent", "burst_cluster"):
        group = rows if name == "all" else [r for r in rows if r["Scenario"] == name]
        risk.extend({"Scenario": name, **risk_summary(group, feature)}
                    for feature in ("Ordinary_Slack", "OP1_Slack"))
    write_csv(OUTPUT / "candidate_td_signal_metrics.csv", risk)
    missed = sorted((r for r in rows if float(r["OP1_Slack"]) >= 0 and float(r["Candidate_TD"]) > 1e-7),
                    key=lambda r: float(r["Candidate_TD"]), reverse=True)
    write_csv(OUTPUT / "positive_op1_but_tardy.csv", missed)
    matched_path = OUTPUT / "matched_final_results.csv"
    paired = []
    if matched_path.exists():
        matched = read_csv(matched_path)
        for scenario in ("baseline", "urgent", "burst_cluster"):
            pair = [r for r in matched if r["Scenario"] == scenario]
            assert len(pair) == 2
            a = next(r for r in pair if r["Sign_Group"] == "negative")
            b = next(r for r in pair if r["Sign_Group"] == "positive")
            paired.append({"Scenario": scenario,
                           "Negative_Event": a["Event"], "Positive_Event": b["Event"],
                           "Ordinary_Slack_Gap": abs(float(a["Ordinary_Slack"]) - float(b["Ordinary_Slack"])),
                           "Negative_OP1_PPO_Minus_Greedy_OBJ": float(a["PPO_Minus_Greedy_Final_OBJ"]),
                           "Positive_OP1_PPO_Minus_Greedy_OBJ": float(b["PPO_Minus_Greedy_Final_OBJ"]),
                           "Both_Preferences_Match_Sign": int(a["Better_Of_PPO_Greedy"] == "PPO" and b["Better_Of_PPO_Greedy"] == "Greedy")})
        write_csv(OUTPUT / "paired_summary.csv", paired)
    print(json.dumps({"insertion_risk": risk, "matched_final_preference": paired}, indent=2))


if __name__ == "__main__":
    main()
