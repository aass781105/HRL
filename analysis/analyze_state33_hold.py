"""Read-only policy inference on saved observations; no simulations."""

import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from model.hl_ppo_gate_model import HLPPOGateNet

SOURCE = ROOT / "analysis_results/mix_state33_op1_3s5_p6_20261019"
ORDER = list(range(10)) + [14, 17, 12, 10, 11, 13, 15, 16] + list(range(18, 33))


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load(directory, dim):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    c = manifest["config_snapshot"]
    assert not c.get("hl_use_ll_buffer_embedding", False)
    model = HLPPOGateNet(
        obs_dim=dim, n_actions=3, hidden=c["hl_ppo_hidden_dim"],
        num_layers=c["hl_ppo_num_layers"], separate_trunks=c["hl_ppo_separate_trunks"],
        actor_hidden=c["hl_ppo_actor_hidden_dim"], actor_num_layers=c["hl_ppo_actor_num_layers"],
        critic_hidden=c["hl_ppo_critic_hidden_dim"], critic_num_layers=c["hl_ppo_critic_num_layers"],
        value_hidden=c.get("hl_ppo_value_hidden_dim", c["hl_ppo_hidden_dim"]),
        value_num_layers=c.get("hl_ppo_value_num_layers", 1),
        use_residual=c["hl_ppo_use_residual"], use_glu=c.get("hl_ppo_use_glu", False),
        pre_norm=c.get("hl_ppo_pre_norm", False), manual_obs_dim=dim,
    )
    model.load_state_dict(torch.load(ROOT / c["hl_ppo_model_path"], map_location="cpu", weights_only=True))
    return model.eval(), c


def observations(directory, dim):
    rows = [r for r in read(next(Path(directory).glob("*_agent_state.csv"))) if r["Event_ID"].isdigit()]
    assert len(rows) == 160
    x = torch.zeros((len(rows), dim))
    for i, row in enumerate(rows):
        for column, coordinate in zip(list(row)[5:5 + dim], ORDER[:dim]):
            x[i, coordinate] = float(row[column])
    assert x[:, 25].sum().item() == 1
    return x, rows


def main():
    torch.set_num_threads(1)
    new, c = load(SOURCE, 33)
    old, _ = load(ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019", 32)
    results = read(SOURCE / "all_seed_results.csv")
    detailed = []
    with torch.no_grad():
        for result in results:
            key = result["Method_Key"]
            if key not in {"state33", "state32"}:
                continue
            dim = 33 if key == "state33" else 32
            x, saved = observations(result["Output_Dir"], dim)
            assert torch.all(x[:, 0] > 0), "All arrival observations must have nonempty buffers"
            model = new if key == "state33" else old
            logits, _ = model(x)
            p = logits.softmax(-1)
            actions = logits.argmax(-1)
            steps = [r for r in read(next(Path(result["Output_Dir"]).glob("*_ppo_release_log.csv")))
                     if r["Record_Type"] == "STEP"]
            # Agent-state Action can include the terminal forced-PPO override.
            assert actions.tolist() == [int(r["Action_Requested"]) for r in steps], (key, result["Scenario"], result["Seed"])
            old_same = old(x[:, :32])[0].argmax(-1) if key == "state33" else actions
            for i, row in enumerate(saved):
                detailed.append({
                    "Model": key, "Scenario": result["Scenario"], "Seed": int(result["Seed"]),
                    "Event": int(row["Event_ID"]), "Action": int(actions[i]),
                    "P_HOLD": float(p[i, 0]), "P_PPO": float(p[i, 1]), "P_Greedy": float(p[i, 2]),
                    "Old_Policy_Action_On_Same_State": int(old_same[i]),
                })
    summaries = []
    for model in ("state33", "state32"):
        for scenario in ("baseline", "urgent", "burst_cluster"):
            rows = [r for r in detailed if r["Model"] == model and r["Scenario"] == scenario]
            summary = {
                "Model": model, "Scenario": scenario, "Decisions": len(rows),
                "Mean_P_HOLD": statistics.fmean(r["P_HOLD"] for r in rows),
                "Min_P_HOLD": min(r["P_HOLD"] for r in rows),
                "Max_P_HOLD": max(r["P_HOLD"] for r in rows),
                "Mean_P_PPO": statistics.fmean(r["P_PPO"] for r in rows),
                "Mean_P_Greedy": statistics.fmean(r["P_Greedy"] for r in rows),
                "HOLD_Argmax_Count": sum(r["Action"] == 0 for r in rows),
                "Old_HOLD_On_Same_State": sum(r["Old_Policy_Action_On_Same_State"] == 0 for r in rows),
            }
            summaries.append(summary)
    train = read(ROOT / "train_log/high_level" / f"train_log_{c['hl_ppo_name']}.csv")
    print("TRAIN_COLUMNS", list(train[-1]))
    print("LAST_TRAIN", train[-1])
    for row in summaries:
        print(json.dumps(row))
    for name, rows in (("hold_policy_probabilities.csv", detailed), ("hold_policy_summary.csv", summaries)):
        with (SOURCE / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
