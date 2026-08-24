"""Compare low-level reward under identical instances and action sequences."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "analysis"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "yaml_config" / "train_ll_fresh100_nostab_20_30.yml"),
    )
    parser.add_argument(
        "--old-model",
        default=str(ROOT / "trained_weights" / "lower_level" / "ll_u1030_esttd_odprog_ptscale.pth"),
    )
    parser.add_argument(
        "--new-model",
        default=str(ROOT / "trained_weights" / "lower_level" / "ll_fresh100_nostab_20_30.pth"),
    )
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--target-jobs", type=int, default=30)
    parser.add_argument("--due-mode", choices=("range3_loose", "range3_mixed", "range3_tight"), default="range3_tight")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--action-mode", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def scalar(value) -> float:
    try:
        return float(value.item())
    except AttributeError:
        return float(value)


def checkpoint_path(path_value: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def detail_from_info(info: dict) -> dict:
    detail = info.get("scheduled_op_details_all", [None])[0]
    if detail is None:
        detail = info["scheduled_op_details"]
    return detail


def reward_row(step: int, action: int, reward, info: dict, detail: dict) -> dict:
    return {
        "step": int(step),
        "action": int(action),
        "job_id": int(detail["job_id"]),
        "op_id_in_job": int(detail["op_id_in_job"]),
        "machine_id": int(detail["machine_id"]),
        "reward": scalar(np.asarray(reward)[0]),
        "reward_mk_step": scalar(np.asarray(info["reward_mk_step"])[0]),
        "reward_td_step": scalar(np.asarray(info["reward_td_step"])[0]),
        "reward_od_step": scalar(np.asarray(info["reward_od_step"])[0]),
        "reward_stability_step": scalar(np.asarray(info["reward_stability_step"])[0]),
    }


def select_action(env_state, ppo, action_mode: str) -> tuple[int, float]:
    import torch
    from common_utils import greedy_select_action, sample_action

    model_inputs = (
        env_state.fea_j_tensor,
        env_state.op_mask_tensor,
        env_state.candidate_tensor,
        env_state.fea_m_tensor,
        env_state.mch_mask_tensor,
        env_state.comp_idx_tensor,
        env_state.dynamic_pair_mask_tensor,
        env_state.fea_pairs_tensor,
    )
    with torch.no_grad():
        pi = ppo.policy.policy_only(*model_inputs)
        if action_mode == "sample":
            action_tensor, _ = sample_action(pi)
        else:
            action_tensor = greedy_select_action(pi)
    action_tensor = action_tensor.reshape(-1)
    action = int(action_tensor[0].item())
    probability = float(pi.reshape(-1)[action].item())
    return action, probability


def run_policy(env, state, ppo, action_mode: str) -> tuple[list[int], list[dict]]:
    actions: list[int] = []
    rows: list[dict] = []
    done = False
    step = 0
    while not done:
        action, probability = select_action(state, ppo, action_mode)
        state, reward, done_flags, info = env.step(np.asarray([action], dtype=np.int64))
        detail = detail_from_info(info)
        row = reward_row(step, action, reward, info, detail)
        row["action_probability"] = probability
        actions.append(action)
        rows.append(row)
        done = bool(np.asarray(done_flags, dtype=bool)[0])
        step += 1
    return actions, rows


def replay_actions(env, state, actions: list[int]) -> list[dict]:
    rows: list[dict] = []
    done = False
    for step, action in enumerate(actions):
        if done:
            raise RuntimeError("Action sequence contains steps after environment completion.")
        state, reward, done_flags, info = env.step(np.asarray([action], dtype=np.int64))
        detail = detail_from_info(info)
        rows.append(reward_row(step, action, reward, info, detail))
        done = bool(np.asarray(done_flags, dtype=bool)[0])
    if not done:
        raise RuntimeError(
            f"Action sequence ended early: replayed {len(actions)} steps without completion."
        )
    return rows


def component_sums(rows: list[dict]) -> dict[str, float]:
    names = ("reward", "reward_mk_step", "reward_td_step", "reward_od_step", "reward_stability_step")
    return {name: float(sum(float(row[name]) for row in rows)) for name in names}


def max_abs_diff(left: list[dict], right: list[dict], field: str) -> float:
    if len(left) != len(right):
        return float("inf")
    return max(
        (abs(float(a[field]) - float(b[field])) for a, b in zip(left, right)),
        default=0.0,
    )


def add_model_label(rows: list[dict], model: str) -> list[dict]:
    return [{"model": model, **row} for row in rows]


def main() -> None:
    import torch

    from train_ll_stability_finetune import (
        build_env,
        clone_policy_config,
        generate_batch,
        load_policy_checkpoint,
        load_project_config,
        set_global_config,
        set_seed,
    )
    args = parse_args()
    configured, config_path = load_project_config(args.config)
    from model.ll_ppo import LLPPO

    configured.seed_train = int(args.seed)
    configured.fea_j_input_dim = 20
    configured.fea_pair_input_dim = 8
    configured.ll_stability_enable = False
    configured.ll_stability_critic_summary = False
    set_seed(int(args.seed))
    set_global_config(configured, configured)

    policy_config = clone_policy_config(configured, stability=False)
    old_ppo = LLPPO(policy_config)
    new_ppo = LLPPO(policy_config)
    old_path = load_policy_checkpoint(old_ppo, checkpoint_path(args.old_model), torch)
    new_path = load_policy_checkpoint(new_ppo, checkpoint_path(args.new_model), torch)
    old_ppo.policy.eval()
    new_ppo.policy.eval()

    samples = generate_batch(
        configured,
        old_ppo,
        sample_index=int(args.sample_index),
        target_jobs=int(args.target_jobs),
        pattern=[True],
        due_mode=args.due_mode,
        num_envs=1,
    )

    old_env, old_state = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    new_env, new_state = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    old_actions, old_rows = run_policy(old_env, old_state, old_ppo, args.action_mode)
    new_actions, new_rows = run_policy(new_env, new_state, new_ppo, args.action_mode)

    old_replay_env_a, old_replay_state_a = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    old_replay_env_b, old_replay_state_b = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    new_replay_env_a, new_replay_state_a = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    new_replay_env_b, new_replay_state_b = build_env(configured, copy.deepcopy(samples), stability_enabled=False)
    old_replay_rows_a = replay_actions(old_replay_env_a, old_replay_state_a, old_actions)
    old_replay_rows_b = replay_actions(old_replay_env_b, old_replay_state_b, old_actions)
    new_replay_rows_a = replay_actions(new_replay_env_a, new_replay_state_a, new_actions)
    new_replay_rows_b = replay_actions(new_replay_env_b, new_replay_state_b, new_actions)

    same_action_count = sum(a == b for a, b in zip(old_actions, new_actions))
    same_action_count = int(same_action_count)
    compared_steps = min(len(old_actions), len(new_actions))

    rows = []
    for step in range(max(len(old_actions), len(new_actions))):
        old_a = old_replay_rows_a[step] if step < len(old_replay_rows_a) else None
        old_b = old_replay_rows_b[step] if step < len(old_replay_rows_b) else None
        new_a = new_replay_rows_a[step] if step < len(new_replay_rows_a) else None
        new_b = new_replay_rows_b[step] if step < len(new_replay_rows_b) else None
        rows.append(
            {
                "step": step,
                "old_action": old_actions[step] if step < len(old_actions) else "",
                "new_action": new_actions[step] if step < len(new_actions) else "",
                "same_action": int(step < compared_steps and old_actions[step] == new_actions[step]),
                "old_replay_a_reward": "" if old_a is None else old_a["reward"],
                "old_replay_b_reward": "" if old_b is None else old_b["reward"],
                "old_replay_reward_diff": "" if old_a is None or old_b is None else old_b["reward"] - old_a["reward"],
                "new_replay_a_reward": "" if new_a is None else new_a["reward"],
                "new_replay_b_reward": "" if new_b is None else new_b["reward"],
                "new_replay_reward_diff": "" if new_a is None or new_b is None else new_b["reward"] - new_a["reward"],
                "old_replay_a_mk_reward": "" if old_a is None else old_a["reward_mk_step"],
                "old_replay_b_mk_reward": "" if old_b is None else old_b["reward_mk_step"],
                "new_replay_a_mk_reward": "" if new_a is None else new_a["reward_mk_step"],
                "new_replay_b_mk_reward": "" if new_b is None else new_b["reward_mk_step"],
                "old_replay_a_td_reward": "" if old_a is None else old_a["reward_td_step"],
                "old_replay_b_td_reward": "" if old_b is None else old_b["reward_td_step"],
                "new_replay_a_td_reward": "" if new_a is None else new_a["reward_td_step"],
                "new_replay_b_td_reward": "" if new_b is None else new_b["reward_td_step"],
                "old_replay_a_od_reward": "" if old_a is None else old_a["reward_od_step"],
                "old_replay_b_od_reward": "" if old_b is None else old_b["reward_od_step"],
                "new_replay_a_od_reward": "" if new_a is None else new_a["reward_od_step"],
                "new_replay_b_od_reward": "" if new_b is None else new_b["reward_od_step"],
            }
        )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "analysis_results" / "reward_same_action_compare" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "policy_rollout_reward.csv", add_model_label(old_rows, "old") + add_model_label(new_rows, "new"))
    write_csv(output_dir / "same_action_replay_reward.csv", rows)

    summary = {
        "config": str(config_path),
        "seed": int(args.seed),
        "target_jobs": int(args.target_jobs),
        "due_mode": args.due_mode,
        "action_mode": args.action_mode,
        "old_model": str(old_path),
        "new_model": str(new_path),
        "old_policy_steps": len(old_actions),
        "new_policy_steps": len(new_actions),
        "same_action_count": same_action_count,
        "compared_action_steps": compared_steps,
        "same_action_rate": same_action_count / max(compared_steps, 1),
        "old_policy_reward": component_sums(old_rows),
        "new_policy_reward": component_sums(new_rows),
        "old_action_replay_reward": component_sums(old_replay_rows_a),
        "new_action_replay_reward": component_sums(new_replay_rows_a),
        "old_same_action_max_abs_reward_diff": max_abs_diff(old_replay_rows_a, old_replay_rows_b, "reward"),
        "old_same_action_max_abs_mk_diff": max_abs_diff(old_replay_rows_a, old_replay_rows_b, "reward_mk_step"),
        "old_same_action_max_abs_td_diff": max_abs_diff(old_replay_rows_a, old_replay_rows_b, "reward_td_step"),
        "old_same_action_max_abs_od_diff": max_abs_diff(old_replay_rows_a, old_replay_rows_b, "reward_od_step"),
        "new_same_action_max_abs_reward_diff": max_abs_diff(new_replay_rows_a, new_replay_rows_b, "reward"),
        "new_same_action_max_abs_mk_diff": max_abs_diff(new_replay_rows_a, new_replay_rows_b, "reward_mk_step"),
        "new_same_action_max_abs_td_diff": max_abs_diff(new_replay_rows_a, new_replay_rows_b, "reward_td_step"),
        "new_same_action_max_abs_od_diff": max_abs_diff(new_replay_rows_a, new_replay_rows_b, "reward_od_step"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[OUTPUT] {output_dir}")


if __name__ == "__main__":
    main()
