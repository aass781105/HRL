import os
import csv
import time
import random
from contextlib import contextmanager
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from matplotlib.ticker import PercentFormatter
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from tqdm import tqdm

from hl_gate_env import (
    HOLD_ACTION,
    HLGateEnv,
    get_hl_action_names,
    get_hl_action_dim,
    get_hl_lower_methods,
    mask_hl_action_logits,
)
from model.hl_gate_state import (
    HL_GATE_STATE_DIM,
    HL_GATE_STATE_SCHEMA,
    get_hl_is_last_step_index,
    HL_LL_BUFFER_EMBED_DIM,
    get_hl_gate_state_dim,
    get_hl_manual_state_dim,
    get_hl_manual_state_schema,
)
from model.hl_ppo_gate_model import HLPPOGateNet
from model.hl_logical_env import LogicalSlotEnv, parallel_env_count
from model.hl_checkpointing import HighLevelCheckpointWriter
from model.hl_training_resume import TrainingResume, capture_rng, restore_rng
from model.hl_validation_worker import ValidationWorkerEnv, capture_runtime, restore_runtime
from params import configs
from common_utils import high_level_log_dir, high_level_plot_dir, high_level_weight_dir
from stability_metrics import (
    ABS_START_TIME_DEVIATION_WEIGHT,
    MACHINE_CHANGE_WEIGHT,
    PAIR_FLIP_WEIGHT,
    get_objective_component_weights,
)


STABILITY_METRIC_NAMES = ("ASD", "Flip", "MCh")
STABILITY_OBJECTIVE_WEIGHTS = np.asarray(
    [
        ABS_START_TIME_DEVIATION_WEIGHT,
        PAIR_FLIP_WEIGHT,
        MACHINE_CHANGE_WEIGHT,
    ],
    dtype=np.float32,
)
OBJECTIVE_COMPONENT_NAMES = ("MK", "TD", "ASD", "Flip", "MCh")
ACTION_COLORS = ("tab:gray", "tab:blue", "tab:orange", "tab:green", "tab:red")


def configured_lower_methods():
    return tuple(get_hl_lower_methods(configs))


def configured_action_names():
    return tuple(get_hl_action_names(configs))


def stability_reward_components(stability_metrics: np.ndarray) -> np.ndarray:
    """Convert cumulative raw stability metrics to reward components."""
    raw = np.asarray(stability_metrics, dtype=np.float32)
    reward_coef = float(getattr(configs, "hl_stability_reward_coef", 0.01))
    return -reward_coef * STABILITY_OBJECTIVE_WEIGHTS * raw


def compute_training_objective(
    makespan: float,
    tardiness: float,
    stability_metrics: np.ndarray,
) -> float:
    """Compute the raw-scale objective shown in high-level training logs."""
    return float(
        np.sum(compute_objective_weighted_components(makespan, tardiness, stability_metrics))
    )


def compute_objective_weighted_components(
    makespan: float,
    tardiness: float,
    stability_metrics: np.ndarray,
) -> np.ndarray:
    """Return the non-normalized weighted contributions to the training OBJ."""
    raw_components = np.asarray(
        [
            float(makespan),
            float(tardiness),
            *np.asarray(stability_metrics, dtype=np.float32).tolist(),
        ],
        dtype=np.float32,
    )
    weights = np.asarray(get_objective_component_weights(configs), dtype=np.float32)
    return weights * raw_components


def compute_objective_component_shares(weighted_components: np.ndarray) -> np.ndarray:
    """Return each weighted OBJ component's share of the total objective."""
    weighted = np.asarray(weighted_components, dtype=np.float32)
    total = float(np.sum(weighted))
    if total <= 1e-8:
        return np.zeros_like(weighted)
    return weighted / total


def save_action_count_plot(
    plot_dir: str,
    name: str,
    x: np.ndarray,
    action_counts: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    action_names = configured_action_names()
    for action_idx, action_name in enumerate(action_names):
        ax.plot(
            x,
            action_counts[:, action_idx],
            label=action_name,
            color=ACTION_COLORS[action_idx],
            linewidth=2.0,
        )
    ax.set_title("High-Level Action Selection Count per Episode")
    ax.set_xlabel("PPO Update")
    ax.set_ylabel("Action Count (Mean over Envs)")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.2)
    ax.legend(ncol=min(len(action_names), 5))
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"actions_{name}.png"), dpi=150)
    plt.close(fig)


def save_reward_components_plot(
    plot_dir: str,
    name: str,
    x: np.ndarray,
    total_reward: np.ndarray,
    td_reward: np.ndarray,
    mk_reward: np.ndarray,
    buffer_reward: np.ndarray,
    stability_rewards: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    reward_series = (
        ("R", total_reward, "tab:red"),
        ("R_TD", td_reward, "tab:blue"),
        ("R_MK", mk_reward, "tab:green"),
        ("R_buf", buffer_reward, "tab:orange"),
    )
    for label, values, color in reward_series:
        ax.plot(x, values, label=label, color=color, linewidth=1.8)

    stability_labels = ("RStab_ASD", "RStab_Flip", "RStab_MCh")
    stability_colors = ("tab:purple", "tab:brown", "tab:pink")
    for metric_idx, (label, color) in enumerate(zip(stability_labels, stability_colors)):
        ax.plot(
            x,
            stability_rewards[:, metric_idx],
            label=label,
            color=color,
            linewidth=1.8,
        )
    ax.plot(
        x,
        np.sum(stability_rewards, axis=1),
        label="RStab_Total",
        color="black",
        linestyle="--",
        linewidth=1.5,
    )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    ax.set_title("High-Level Reward Components")
    ax.set_xlabel("PPO Update")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.2)
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"rewards_{name}.png"), dpi=150)
    plt.close(fig)


def save_objective_breakdown_plot(
    plot_dir: str,
    name: str,
    x: np.ndarray,
    objective: np.ndarray,
    weighted_components: np.ndarray,
    component_shares: np.ndarray,
) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    weight_labels = tuple(
        f"{weight:g}*{component}"
        for weight, component in zip(get_objective_component_weights(configs), OBJECTIVE_COMPONENT_NAMES)
    )
    component_colors = ("tab:blue", "tab:orange", "tab:purple", "tab:brown", "tab:pink")
    for component_idx, label in enumerate(weight_labels):
        axs[0].plot(
            x,
            weighted_components[:, component_idx],
            label=label,
            color=component_colors[component_idx],
            linewidth=1.7,
        )
    axs[0].plot(
        x,
        objective,
        label="OBJ",
        color="black",
        linewidth=2.4,
    )
    axs[0].set_title("OBJ and Weighted Contributions")
    axs[0].set_ylabel("Objective Cost")
    axs[0].set_ylim(bottom=0.0)
    axs[0].grid(True, alpha=0.2)
    axs[0].legend(ncol=3)

    axs[1].stackplot(
        x,
        *[component_shares[:, idx] for idx in range(component_shares.shape[1])],
        labels=weight_labels,
        colors=component_colors,
        alpha=0.85,
    )
    axs[1].set_title("Weighted OBJ Contribution Share")
    axs[1].set_xlabel("PPO Update")
    axs[1].set_ylabel("Share")
    axs[1].set_ylim(0.0, 1.0)
    axs[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axs[1].grid(True, alpha=0.2)
    axs[1].legend(loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"obj_breakdown_{name}.png"), dpi=150)
    plt.close(fig)


def build_env(
    scenario_slot: int = 0,
    scenario_override: str = None,
    decision_interval_override: int = None,
) -> HLGateEnv:
    return HLGateEnv(
        n_machines=configs.n_m,
        heuristic=configs.scheduler_type,
        interarrival_mean=configs.interarrival_mean,
        burst_K=configs.burst_size,
        event_horizon=int(configs.event_horizon),
        init_jobs=int(getattr(configs, "init_jobs", 0)),
        scenario_slot=int(scenario_slot),
        scenario_override=scenario_override,
        decision_interval_override=decision_interval_override,
    )


def is_release_action(action: np.ndarray) -> np.ndarray:
    actions = np.asarray(action, dtype=np.int64)
    return actions != HOLD_ACTION


def is_last_step_from_obs(obs):
    """Read Is_Last_Step without confusing it with a later appended feature."""
    last_index = get_hl_is_last_step_index(configs)
    if isinstance(obs, torch.Tensor):
        index = last_index if obs.shape[-1] > last_index else -1
        return obs[..., index] >= 0.5
    values = np.asarray(obs)
    index = last_index if values.shape[-1] > last_index else -1
    return values[..., index] >= 0.5


def make_env(rank: int, logical_num_envs: int = None, train_seed: int = None, start_episode: int = 0):
    enable_validation = int(getattr(configs, "hl_ppo_validate_every", 0)) > 0

    def _thunk():
        env = build_env(scenario_slot=int(rank))
        if logical_num_envs is not None:
            env = LogicalSlotEnv(env, rank, logical_num_envs, train_seed, start_episode=start_episode)
        if enable_validation:
            env = ValidationWorkerEnv(env, rank, build_env, validation_case_metrics, configs)
        return env
    return _thunk


def current_lr(update_idx: int, max_updates: int, lr_start: float, lr_end: float, use_decay: bool) -> float:
    if not use_decay:
        return float(lr_start)
    if max_updates <= 1:
        return float(lr_end)
    frac = min(1.0, max(0.0, (update_idx - 1) / float(max_updates - 1)))
    return float(lr_start + (lr_end - lr_start) * frac)


def current_entropy(update_idx: int, max_updates: int, entropy_start: float, entropy_end: float, use_decay: bool) -> float:
    if not use_decay:
        return float(entropy_start)
    if max_updates <= 1:
        return float(entropy_end)
    frac = min(1.0, max(0.0, (update_idx - 1) / float(max_updates - 1)))
    return float(entropy_start + (entropy_end - entropy_start) * frac)


def compute_gae_and_returns(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    t_steps = rewards.shape[0]
    advantages = np.zeros(t_steps, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(t_steps)):
        if t == t_steps - 1:
            next_value = 0.0
            next_non_terminal = 0.0 if dones[t] else 1.0
        else:
            next_value = float(values[t + 1])
            next_non_terminal = 0.0 if dones[t] else 1.0
        delta = float(rewards[t]) + gamma * next_value * next_non_terminal - float(values[t])
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values.astype(np.float32)
    return advantages, returns


def collect_episode(
    env: HLGateEnv,
    model: HLPPOGateNet,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    obs, reset_info = env.reset()
    action_mask = np.asarray(
        reset_info.get("action_mask", np.ones(get_hl_action_dim(configs), dtype=np.bool_)),
        dtype=np.bool_,
    )
    done = False
    states, actions, action_masks, logps, values, rewards, dones = [], [], [], [], [], [], []
    event_ids, actual_tds, baseline_step_tds = [], [], []
    step_td_rewards = []
    ep_buf = 0.0
    ep_td = 0.0
    ep_stab = 0.0
    ep_flush = 0.0
    ep_stability_metrics = np.zeros(len(STABILITY_METRIC_NAMES), dtype=np.float32)
    non_hold_max_prob_sum = 0.0
    non_hold_max_prob_count = 0
    lower_methods = configured_lower_methods()
    lower_method_counts = np.zeros(len(lower_methods), dtype=np.int64)
    info = {}
    while not done:
        s_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits, value = model(s_t)
            masked_logits = mask_hl_action_logits(logits, action_mask)
            dist = Categorical(logits=masked_logits)
            action = dist.sample()
            forced_last_release = (
                bool(is_last_step_from_obs(obs))
                and int(action.item()) == HOLD_ACTION
            )
            if forced_last_release:
                action = torch.ones_like(action, dtype=torch.int64)
            logp = dist.log_prob(action)
        act = int(action.item())
        if 1 <= act <= len(lower_methods):
            lower_method_counts[act - 1] += 1
        if is_release_action(act) and not forced_last_release:
            probs = torch.softmax(masked_logits, dim=1)
            non_hold_probs = probs[0, 1:]
            if non_hold_probs.numel() > 0:
                non_hold_max_prob_sum += float(torch.max(non_hold_probs).item())
                non_hold_max_prob_count += 1
        next_obs, reward, terminated, truncated, info = env.step(act)
        done = bool(terminated or truncated)

        states.append(np.asarray(obs, dtype=np.float32))
        actions.append(act)
        action_masks.append(action_mask.copy())
        logps.append(float(logp.item()))
        values.append(float(value.item()))
        rewards.append(float(reward))
        dones.append(float(done))
        event_ids.append(int(info.get("event_id", len(event_ids) + 1)))
        actual_tds.append(float(info.get("actual_td", 0.0)))
        baseline_step_tds.append(float(info.get("baseline_event_td", 0.0)))
        step_td_rewards.append(float(info.get("reward_td_penalty", 0.0)))
        ep_buf += float(info.get("reward_buffer_penalty", 0.0))
        ep_td += float(info.get("reward_td_penalty", 0.0))
        stability_reward = float(info.get("reward_stability_penalty", 0.0))
        ep_stab += stability_reward
        ep_stability_metrics += np.asarray(
            [
                float(info.get("release_abs_start_time_deviation", 0.0)),
                float(info.get("release_pair_flip_count", 0.0)),
                float(info.get("release_machine_change_count", 0.0)),
            ],
            dtype=np.float32,
        )
        ep_flush += float(info.get("reward_mk_penalty", 0.0))
        obs = next_obs
        action_mask = np.asarray(info.get("action_mask", action_mask), dtype=np.bool_)
    rewards_arr = np.asarray(rewards, dtype=np.float32)
    actions_arr = np.asarray(actions, dtype=np.int64)

    return {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "action_masks": np.asarray(action_masks, dtype=np.bool_),
        "logps": np.asarray(logps, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "rewards": rewards_arr,
        "dones": np.asarray(dones, dtype=np.float32),
        "event_ids": np.asarray(event_ids, dtype=np.int64),
        "actual_tds": np.asarray(actual_tds, dtype=np.float32),
        "baseline_step_tds": np.asarray(baseline_step_tds, dtype=np.float32),
        "td_rewards": np.asarray(step_td_rewards, dtype=np.float32),
        "episode_return": float(np.sum(rewards_arr)),
        "episode_mk": float(info.get("episode_makespan", 0.0)),
        "episode_td": float(info.get("episode_tardiness", 0.0)),
        "episode_rel": int(info.get("release_count", 0)),
        "due_date_events_planned": int(info.get("due_date_events_planned", 0)),
        "due_date_events_applied": int(info.get("due_date_events_applied", 0)),
        "hold_count": int(np.count_nonzero(actions_arr == HOLD_ACTION)),
        "lower_method_counts": lower_method_counts,
        "reward_buffer": float(ep_buf),
        "reward_td": float(ep_td),
        "reward_stability": float(ep_stab),
        "stability_metrics": ep_stability_metrics,
        "reward_flush": float(ep_flush),
        "non_hold_max_prob_sum": float(non_hold_max_prob_sum),
        "non_hold_max_prob_count": int(non_hold_max_prob_count),
    }


def get_info_value(infos: Dict[str, np.ndarray], key: str, idx: int, default=0.0):
    if key not in infos:
        return default
    mask_key = f"_{key}"
    if mask_key in infos:
        mask = infos[mask_key]
        if idx >= len(mask) or not bool(mask[idx]):
            return default
    values = infos[key]
    try:
        return values[idx]
    except Exception:
        return default


def vector_action_masks_from_info(
    infos: Dict[str, np.ndarray], num_envs: int, n_actions: int
) -> np.ndarray:
    masks = np.ones((num_envs, n_actions), dtype=np.bool_)
    if "action_mask" not in infos:
        return masks
    values = np.asarray(infos["action_mask"], dtype=np.bool_)
    present = np.asarray(infos.get("_action_mask", np.ones(num_envs)), dtype=np.bool_)
    for idx in range(num_envs):
        if idx < len(present) and present[idx] and idx < len(values):
            value = np.asarray(values[idx], dtype=np.bool_).reshape(-1)
            if value.size != n_actions:
                raise ValueError(
                    f"Environment {idx} returned {value.size} action masks; "
                    f"expected {n_actions}"
                )
            if not np.any(value):
                raise ValueError(f"Environment {idx} returned an empty action mask")
            masks[idx] = value
    return masks


def collect_episode_batch_vectorized(
    envs: gym.vector.VectorEnv,
    states: np.ndarray,
    model: HLPPOGateNet,
    device: torch.device,
    action_masks: np.ndarray = None,
    active_env_count: int = None,
) -> List[Dict[str, np.ndarray]]:
    num_envs = int(states.shape[0])
    active_count = num_envs if active_env_count is None else int(active_env_count)
    if not 1 <= active_count <= num_envs:
        raise ValueError("active_env_count must be between one and the worker count")
    completed = np.arange(num_envs) >= active_count
    ep_states = [[] for _ in range(num_envs)]
    ep_actions = [[] for _ in range(num_envs)]
    ep_action_masks = [[] for _ in range(num_envs)]
    ep_logps = [[] for _ in range(num_envs)]
    ep_values = [[] for _ in range(num_envs)]
    ep_rewards = [[] for _ in range(num_envs)]
    ep_dones = [[] for _ in range(num_envs)]
    ep_event_ids = [[] for _ in range(num_envs)]
    ep_actual_tds = [[] for _ in range(num_envs)]
    ep_baseline_step_tds = [[] for _ in range(num_envs)]
    ep_td_rewards = [[] for _ in range(num_envs)]
    ep_buf = np.zeros(num_envs, dtype=np.float32)
    ep_td = np.zeros(num_envs, dtype=np.float32)
    ep_stab = np.zeros(num_envs, dtype=np.float32)
    ep_stability_metrics = np.zeros(
        (num_envs, len(STABILITY_METRIC_NAMES)), dtype=np.float32
    )
    ep_flush = np.zeros(num_envs, dtype=np.float32)
    ep_non_hold_max_prob_sum = np.zeros(num_envs, dtype=np.float32)
    ep_non_hold_max_prob_count = np.zeros(num_envs, dtype=np.int64)
    episode_mk = np.zeros(num_envs, dtype=np.float32)
    episode_td = np.zeros(num_envs, dtype=np.float32)
    episode_rel = np.zeros(num_envs, dtype=np.int64)
    due_event_counts = np.zeros((num_envs, 2), dtype=np.int64)
    lower_methods = configured_lower_methods()
    ep_lower_method_counts = np.zeros((num_envs, len(lower_methods)), dtype=np.int64)

    curr_states = np.asarray(states, dtype=np.float32).copy()
    expected_mask_shape = (num_envs, get_hl_action_dim(configs))
    curr_action_masks = (
        np.ones(expected_mask_shape, dtype=np.bool_)
        if action_masks is None
        else np.asarray(action_masks, dtype=np.bool_).copy()
    )
    if curr_action_masks.shape != expected_mask_shape:
        raise ValueError(
            f"Expected action masks with shape {expected_mask_shape}, "
            f"got {curr_action_masks.shape}"
        )

    while not np.all(completed):
        active_mask = ~completed
        actions = np.zeros(num_envs, dtype=np.int64)
        logps = np.zeros(num_envs, dtype=np.float32)
        values = np.zeros(num_envs, dtype=np.float32)
        non_hold_max_probs = np.zeros(num_envs, dtype=np.float32)
        forced_last_mask = np.zeros(num_envs, dtype=np.bool_)

        active_idx = np.flatnonzero(active_mask)
        if active_idx.size > 0:
            obs_active = torch.as_tensor(curr_states[active_idx], dtype=torch.float32, device=device)
            action_mask_active = torch.as_tensor(
                curr_action_masks[active_idx], dtype=torch.bool, device=device
            )
            with torch.no_grad():
                logits, value = model(obs_active)
                masked_logits = mask_hl_action_logits(logits, action_mask_active)
                dist = Categorical(logits=masked_logits)
                action = dist.sample()
                last_mask = is_last_step_from_obs(obs_active) & (action == HOLD_ACTION)
                if torch.any(last_mask):
                    action = action.clone()
                    action[last_mask] = 1
                logp = dist.log_prob(action)
                probs = torch.softmax(masked_logits, dim=1)
            actions[active_idx] = action.cpu().numpy()
            logps[active_idx] = logp.cpu().numpy()
            values[active_idx] = value.cpu().numpy()
            non_hold_probs = probs[:, 1:]
            if non_hold_probs.shape[1] > 0:
                non_hold_max_probs[active_idx] = torch.max(non_hold_probs, dim=1).values.cpu().numpy()
            forced_last_mask[active_idx] = last_mask.cpu().numpy()

        used_action_masks = curr_action_masks.copy()
        next_states, rewards, terminated, truncated, infos = envs.step(actions)
        done_mask = np.logical_or(terminated, truncated)
        next_action_masks = vector_action_masks_from_info(
            infos, num_envs, get_hl_action_dim(configs)
        )
        curr_action_masks[active_idx] = next_action_masks[active_idx]

        for idx in active_idx:
            done = bool(done_mask[idx])
            ep_states[idx].append(np.asarray(curr_states[idx], dtype=np.float32).copy())
            ep_actions[idx].append(int(actions[idx]))
            ep_action_masks[idx].append(used_action_masks[idx].copy())
            ep_logps[idx].append(float(logps[idx]))
            ep_values[idx].append(float(values[idx]))
            ep_rewards[idx].append(float(rewards[idx]))
            ep_dones[idx].append(float(done))
            ep_event_ids[idx].append(int(get_info_value(infos, "event_id", idx, len(ep_event_ids[idx]) + 1)))
            ep_actual_tds[idx].append(float(get_info_value(infos, "actual_td", idx, 0.0)))
            ep_baseline_step_tds[idx].append(float(get_info_value(infos, "baseline_event_td", idx, 0.0)))
            ep_td_rewards[idx].append(float(get_info_value(infos, "reward_td_penalty", idx, 0.0)))
            action_idx = int(actions[idx]) - 1
            if 0 <= action_idx < len(lower_methods):
                ep_lower_method_counts[idx, action_idx] += 1
            if bool(is_release_action(actions[idx])) and not bool(forced_last_mask[idx]):
                ep_non_hold_max_prob_sum[idx] += float(non_hold_max_probs[idx])
                ep_non_hold_max_prob_count[idx] += 1
            ep_buf[idx] += float(get_info_value(infos, "reward_buffer_penalty", idx, 0.0))
            ep_td[idx] += float(get_info_value(infos, "reward_td_penalty", idx, 0.0))
            stability_reward = float(
                get_info_value(infos, "reward_stability_penalty", idx, 0.0)
            )
            ep_stab[idx] += stability_reward
            ep_stability_metrics[idx] += np.asarray(
                [
                    float(
                        get_info_value(
                            infos, "release_abs_start_time_deviation", idx, 0.0
                        )
                    ),
                    float(get_info_value(infos, "release_pair_flip_count", idx, 0.0)),
                    float(
                        get_info_value(
                            infos, "release_machine_change_count", idx, 0.0
                        )
                    ),
                ],
                dtype=np.float32,
            )
            ep_flush[idx] += float(get_info_value(infos, "reward_mk_penalty", idx, 0.0))
            if done:
                completed[idx] = True
                episode_mk[idx] = float(get_info_value(infos, "episode_makespan", idx, 0.0))
                episode_td[idx] = float(get_info_value(infos, "episode_tardiness", idx, 0.0))
                episode_rel[idx] = int(get_info_value(infos, "release_count", idx, 0))
                due_event_counts[idx] = [
                    get_info_value(infos, "due_date_events_planned", idx, 0),
                    get_info_value(infos, "due_date_events_applied", idx, 0),
                ]

        curr_states = np.asarray(next_states, dtype=np.float32).copy()
        if np.any(done_mask) and not np.all(completed):
            curr_states, reset_infos = envs.reset(
                options={
                    "reset_mask": done_mask.astype(np.bool_),
                    "count_episode": False,
                }
            )
            curr_states = np.asarray(curr_states, dtype=np.float32).copy()
            reset_action_masks = vector_action_masks_from_info(
                reset_infos, num_envs, get_hl_action_dim(configs)
            )
            curr_action_masks[done_mask] = reset_action_masks[done_mask]

    episodes: List[Dict[str, np.ndarray]] = []
    for idx in range(active_count):
        rewards_arr = np.asarray(ep_rewards[idx], dtype=np.float32)
        actions_arr = np.asarray(ep_actions[idx], dtype=np.int64)
        episodes.append({
            "states": np.asarray(ep_states[idx], dtype=np.float32),
            "actions": np.asarray(ep_actions[idx], dtype=np.int64),
            "action_masks": np.asarray(ep_action_masks[idx], dtype=np.bool_),
            "logps": np.asarray(ep_logps[idx], dtype=np.float32),
            "values": np.asarray(ep_values[idx], dtype=np.float32),
            "rewards": rewards_arr,
            "dones": np.asarray(ep_dones[idx], dtype=np.float32),
            "event_ids": np.asarray(ep_event_ids[idx], dtype=np.int64),
            "actual_tds": np.asarray(ep_actual_tds[idx], dtype=np.float32),
            "baseline_step_tds": np.asarray(ep_baseline_step_tds[idx], dtype=np.float32),
            "td_rewards": np.asarray(ep_td_rewards[idx], dtype=np.float32),
            "episode_return": float(np.sum(rewards_arr)),
            "episode_mk": float(episode_mk[idx]),
            "episode_td": float(episode_td[idx]),
            "episode_rel": int(episode_rel[idx]),
            "due_date_events_planned": int(due_event_counts[idx, 0]),
            "due_date_events_applied": int(due_event_counts[idx, 1]),
            "hold_count": int(np.count_nonzero(actions_arr == HOLD_ACTION)),
            "lower_method_counts": ep_lower_method_counts[idx].copy(),
            "reward_buffer": float(ep_buf[idx]),
            "reward_td": float(ep_td[idx]),
            "reward_stability": float(ep_stab[idx]),
            "stability_metrics": ep_stability_metrics[idx].copy(),
            "reward_flush": float(ep_flush[idx]),
            "non_hold_max_prob_sum": float(ep_non_hold_max_prob_sum[idx]),
            "non_hold_max_prob_count": int(ep_non_hold_max_prob_count[idx]),
        })
    return episodes


def collect_episode_batch_waves(
    envs: gym.vector.VectorEnv,
    states: np.ndarray,
    model: HLPPOGateNet,
    device: torch.device,
    action_masks: np.ndarray,
    logical_num_envs: int,
):
    """Collect every logical slot once, including a partial final wave."""
    num_parallel = int(states.shape[0])
    if parallel_env_count(logical_num_envs, num_parallel) != num_parallel:
        raise ValueError("Rollout states do not match the parallel environment count")
    episodes = []
    collect_s = reset_s = 0.0
    for offset in range(0, logical_num_envs, num_parallel):
        if offset:
            t_reset = time.perf_counter()
            states, infos = envs.reset(options={"logical_env_offset": offset})
            states = np.asarray(states, dtype=np.float32)
            action_masks = vector_action_masks_from_info(infos, num_parallel, get_hl_action_dim(configs))
            reset_s += time.perf_counter() - t_reset
        t_collect = time.perf_counter()
        active_count = min(num_parallel, logical_num_envs - offset)
        partial = {"active_env_count": active_count} if active_count < num_parallel else {}
        wave = collect_episode_batch_vectorized(envs, states, model, device, action_masks, **partial)
        if len(wave) != active_count:
            raise RuntimeError("Collector did not return one episode per active logical environment")
        episodes.extend(wave)
        collect_s += time.perf_counter() - t_collect

    if len(episodes) != logical_num_envs:
        raise RuntimeError("Rollout waves did not cover every logical environment exactly once")
    t_reset = time.perf_counter()
    reset_options = {"logical_env_offset": 0} if logical_num_envs > num_parallel else None
    states, infos = envs.reset(options=reset_options)
    states = np.asarray(states, dtype=np.float32)
    action_masks = vector_action_masks_from_info(infos, num_parallel, get_hl_action_dim(configs))
    reset_s += time.perf_counter() - t_reset
    return episodes, states, action_masks, collect_s, reset_s


def merge_episode_batch(
    episodes: List[Dict[str, np.ndarray]],
    gamma: float,
    gae_lambda: float,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict[str, float]]:
    batch = {
        "states": np.concatenate([ep["states"] for ep in episodes], axis=0),
        "actions": np.concatenate([ep["actions"] for ep in episodes], axis=0),
        "action_masks": np.concatenate([
            np.asarray(
                ep.get(
                    "action_masks",
                    np.ones(
                        (len(ep["actions"]), len(configured_action_names())),
                        dtype=np.bool_,
                    ),
                ),
                dtype=np.bool_,
            )
            for ep in episodes
        ], axis=0),
        "logps": np.concatenate([ep["logps"] for ep in episodes], axis=0),
        "values": np.concatenate([ep["values"] for ep in episodes], axis=0),
        "rewards": np.concatenate([ep["rewards"] for ep in episodes], axis=0),
        "dones": np.concatenate([ep["dones"] for ep in episodes], axis=0),
    }
    adv_list, ret_list = [], []
    for ep in episodes:
        adv, ret = compute_gae_and_returns(ep["rewards"], ep["values"], ep["dones"], gamma, gae_lambda)
        adv_list.append(adv)
        ret_list.append(ret)
    advantages = np.concatenate(adv_list, axis=0)
    returns = np.concatenate(ret_list, axis=0)
    total_non_hold_max_prob_count = int(
        sum(int(ep.get("non_hold_max_prob_count", 0)) for ep in episodes)
    )
    total_non_hold_max_prob_sum = float(
        sum(float(ep.get("non_hold_max_prob_sum", 0.0)) for ep in episodes)
    )
    lower_method_counts = np.asarray(
        [
            np.asarray(
                    ep.get("lower_method_counts", np.zeros(len(configured_lower_methods()), dtype=np.float32)),
                dtype=np.float32,
            )
            for ep in episodes
        ],
        dtype=np.float32,
    )
    hold_counts = np.asarray(
        [float(ep.get("hold_count", 0.0)) for ep in episodes],
        dtype=np.float32,
    )
    action_counts = np.mean(
        np.concatenate([hold_counts[:, None], lower_method_counts], axis=1),
        axis=0,
    )
    stability_metrics = np.asarray(
        [
            np.asarray(
                ep.get(
                    "stability_metrics",
                    np.zeros(len(STABILITY_METRIC_NAMES), dtype=np.float32),
                ),
                dtype=np.float32,
            )
            for ep in episodes
        ],
        dtype=np.float32,
    )
    stability_metrics = np.mean(stability_metrics, axis=0)
    stability_reward_components_mean = stability_reward_components(stability_metrics)
    mean_makespan = float(np.mean([ep["episode_mk"] for ep in episodes]))
    mean_tardiness = float(np.mean([ep["episode_td"] for ep in episodes]))
    weighted_objective_components = compute_objective_weighted_components(
        mean_makespan,
        mean_tardiness,
        stability_metrics,
    )
    objective = compute_training_objective(
        mean_makespan,
        mean_tardiness,
        stability_metrics,
    )
    summary = {
        "episode_return": float(np.mean([ep["episode_return"] for ep in episodes])),
        "episode_mk": float(np.mean([ep["episode_mk"] for ep in episodes])),
        "episode_td": float(np.mean([ep["episode_td"] for ep in episodes])),
        "episode_rel": float(np.mean([ep["episode_rel"] for ep in episodes])),
        "action_counts": action_counts,
        "reward_buffer": float(np.mean([ep["reward_buffer"] for ep in episodes])),
        "reward_td": float(np.mean([ep["reward_td"] for ep in episodes])),
        "reward_stability": float(np.mean([ep["reward_stability"] for ep in episodes])),
        "reward_flush": float(np.mean([ep["reward_flush"] for ep in episodes])),
        "non_hold_max_prob": (
            float(total_non_hold_max_prob_sum / total_non_hold_max_prob_count)
            if total_non_hold_max_prob_count
            else 0.0
        ),
        "lower_method_counts": np.mean(lower_method_counts, axis=0),
        "stability_metrics": stability_metrics,
        "stability_reward_components": stability_reward_components_mean,
        "objective_weighted_components": weighted_objective_components,
        "objective_component_shares": compute_objective_component_shares(
            weighted_objective_components
        ),
        "objective": float(objective),
        "samples_per_update": int(batch["states"].shape[0]),
    }
    return batch, advantages, returns, summary


def update_ppo(
    model: HLPPOGateNet,
    optimizer: Adam,
    device: torch.device,
    batch: Dict[str, np.ndarray],
    advantages: np.ndarray,
    returns: np.ndarray,
    clip_ratio: float,
    value_coef: float,
    entropy_coef: float,
    update_epochs: int,
    minibatch_size: int,
    max_grad_norm: float,
) -> Dict[str, float]:
    obs_t = torch.as_tensor(batch["states"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(batch["actions"], dtype=torch.int64, device=device)
    action_mask_t = torch.as_tensor(
        batch.get(
            "action_masks",
            np.ones(
                (len(batch["actions"]), get_hl_action_dim(configs)), dtype=np.bool_
            ),
        ),
        dtype=torch.bool,
        device=device,
    )
    expected_mask_shape = (obs_t.shape[0], get_hl_action_dim(configs))
    if tuple(action_mask_t.shape) != expected_mask_shape:
        raise ValueError(
            f"Expected PPO action masks with shape {expected_mask_shape}, "
            f"got {tuple(action_mask_t.shape)}"
        )
    if not bool(action_mask_t.gather(1, act_t.unsqueeze(1)).all().item()):
        raise ValueError("Rollout contains an action excluded by its stored mask")
    old_logp_t = torch.as_tensor(batch["logps"], dtype=torch.float32, device=device)
    raw_adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
    with torch.no_grad():
        _, value_before = model(obs_t)
        ret_var = torch.var(ret_t, unbiased=False)
        explained_var = 1.0 - torch.var(ret_t - value_before, unbiased=False) / (ret_var + 1e-8)
        raw_adv_mean = float(raw_adv_t.mean().item())
        raw_adv_std = float(raw_adv_t.std(unbiased=False).item())
        raw_adv_pos = float((raw_adv_t > 0).float().mean().item())
        return_std = float(ret_t.std(unbiased=False).item())
        value_std = float(value_before.std(unbiased=False).item())
    adv_t = (raw_adv_t - raw_adv_t.mean()) / (raw_adv_t.std(unbiased=False) + 1e-8)

    n = obs_t.shape[0]
    losses, p_losses, v_losses, entropies, approx_kls, clip_fracs = [], [], [], [], [], []
    for _ in range(int(update_epochs)):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, int(minibatch_size)):
            idx = perm[start:start + int(minibatch_size)]
            logits, value_pred = model(obs_t[idx])
            masked_logits = mask_hl_action_logits(logits, action_mask_t[idx])
            dist = Categorical(logits=masked_logits)
            new_logp = dist.log_prob(act_t[idx])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - old_logp_t[idx])
            approx_kl = (old_logp_t[idx] - new_logp).mean()
            clip_frac = ((ratio < (1.0 - clip_ratio)) | (ratio > (1.0 + clip_ratio))).float().mean()
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv_t[idx]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(value_pred, ret_t[idx])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            losses.append(float(loss.item()))
            p_losses.append(float(policy_loss.item()))
            v_losses.append(float(value_loss.item()))
            entropies.append(float(entropy.item()))
            approx_kls.append(float(approx_kl.item()))
            clip_fracs.append(float(clip_frac.item()))

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
        "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "explained_var": float(explained_var.item()),
        "raw_adv_mean": raw_adv_mean,
        "raw_adv_std": raw_adv_std,
        "raw_adv_pos": raw_adv_pos,
        "return_std": return_std,
        "value_std": value_std,
    }


def eval_same_problem_greedy(model: HLPPOGateNet, device: torch.device, eval_seed: int) -> Tuple[float, float, int]:
    env = build_env(decision_interval_override=1)
    obs, info = env.reset(seed=int(eval_seed))
    action_mask = np.asarray(
        info.get("action_mask", np.ones(get_hl_action_dim(configs))), dtype=np.bool_
    )
    done = False
    while not done:
        with torch.no_grad():
            logits, _ = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
            masked_logits = mask_hl_action_logits(logits, action_mask)
            act = int(torch.argmax(masked_logits, dim=1).item())
        if bool(is_last_step_from_obs(obs)):
            act = 1
        obs, _, terminated, truncated, info = env.step(act)
        action_mask = np.asarray(info.get("action_mask", action_mask), dtype=np.bool_)
        done = bool(terminated or truncated)
    kpi = env.orch.get_final_kpi_stats(env.all_job_due_dates)
    return float(kpi["makespan"]), float(kpi["tardiness"]), int(info.get("release_count", 0))


def validation_case_metrics(env, seed, counts, info):
    kpi = env.orch.get_final_kpi_stats(env.all_job_due_dates)
    stability = np.asarray([
        env.release_abs_start_time_deviation,
        env.release_pair_flip_count,
        env.release_machine_change_count,
    ], dtype=np.float64)
    return {
        "Scenario": str(env.resolved_hl_env_scenario), "Seed": int(seed),
        "Makespan": float(kpi["makespan"]), "Tardiness": float(kpi["tardiness"]),
        "Abs_Start_Time_Deviation": float(stability[0]), "Pair_Flip_Count": int(stability[1]),
        "Machine_Change_Count": int(stability[2]),
        "Stability_Cost": float(
            ABS_START_TIME_DEVIATION_WEIGHT * stability[0]
            + PAIR_FLIP_WEIGHT * stability[1] + MACHINE_CHANGE_WEIGHT * stability[2]
        ),
        "OBJ": compute_training_objective(kpi["makespan"], kpi["tardiness"], stability),
        "Release_Count": int(info.get("release_count", 0)),
        **({
            "Due_Events_Planned": int(info["due_date_events_planned"]),
            "Due_Events_Applied": int(info["due_date_events_applied"]),
        } if "due_date_events_planned" in info else {}),
        **{f"{name}_Count": int(count) for name, count in zip(get_hl_action_names(configs), counts)},
    }


def _validate_one_greedy(
    model: HLPPOGateNet,
    device: torch.device,
    seed: int,
    scenario_override: str = None,
) -> Dict[str, object]:
    env = build_env(
        scenario_override=scenario_override,
        decision_interval_override=1,
    )
    counts = np.zeros(get_hl_action_dim(configs), dtype=np.int64)
    try:
        obs, info = env.reset(seed=int(seed))
        action_mask = np.asarray(
            info.get("action_mask", np.ones(get_hl_action_dim(configs))), dtype=np.bool_
        )
        done = False
        while not done:
            with torch.no_grad():
                logits, _ = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                masked_logits = mask_hl_action_logits(logits, action_mask)
                act = int(torch.argmax(masked_logits, dim=1).item())
            counts[act] += 1
            # The environment owns terminal HOLD overrides and buffer flushing.
            obs, _, terminated, truncated, info = env.step(act)
            action_mask = np.asarray(info.get("action_mask", action_mask), dtype=np.bool_)
            done = bool(terminated or truncated)
        return validation_case_metrics(env, seed, counts, info)
    finally:
        env.close()


def validation_case_plan(seed: int = 999):
    scenario = str(getattr(configs, "hl_env_scenario", "baseline")).strip().lower()
    defaults = ("baseline", "urgent", "burst_cluster") if scenario == "mixed_base_urgent_burst" else (scenario,)
    scenarios = getattr(configs, "hl_ppo_validation_scenarios", None)
    seeds = getattr(configs, "hl_ppo_validation_seeds", None)
    scenarios = defaults if scenarios is None else scenarios
    seeds = (int(seed),) if seeds is None else seeds
    if isinstance(scenarios, str) or isinstance(seeds, (str, int)):
        raise ValueError("Validation scenarios and seeds must be lists")
    scenarios = tuple(str(name).strip().lower() for name in scenarios)
    seeds = tuple(int(value) for value in seeds)
    if not scenarios or not seeds:
        raise ValueError("Validation scenarios and seeds must not be empty")
    if len(set(scenarios)) != len(scenarios) or len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate validation scenarios or seeds")
    if any(value < 0 or value >= 2**32 for value in seeds):
        raise ValueError("Validation seeds must be in [0, 2**32)")
    if getattr(configs, "hl_ppo_validation_scenarios", None):
        from hl_env_scenarios import VALID_HL_ENV_SCENARIOS
        concrete = set(VALID_HL_ENV_SCENARIOS) - {"mixed3", "mixed_base_bot", "mixed_base_urgent_burst"}
        if not set(scenarios) <= concrete:
            raise ValueError("Validation must name concrete scenarios")
    train_seed = int(getattr(configs, "hl_ppo_train_seed", 42))
    instance_count = int(getattr(configs, "hl_ppo_updates", 200)) // max(
        1, int(getattr(configs, "hl_ppo_instance_episodes", 10))) + 2
    for slot in range(int(getattr(configs, "hl_ppo_num_envs", 1))):
        start = train_seed + slot * 100_000
        if any(start <= value < start + instance_count for value in seeds):
            raise ValueError("Validation seeds overlap training instances")
    return tuple((name, value) for name in scenarios for value in seeds)


def validation_config_overrides():
    candidates = getattr(configs, "hl_ppo_validation_greedy_candidates", None)
    passes = getattr(configs, "hl_ppo_validation_greedy_passes", None)
    if (candidates is None) != (passes is None):
        raise ValueError("Specify both validation relocation candidates and passes")
    if candidates is None:
        return {}
    if int(candidates) < 0 or int(passes) < 0:
        raise ValueError("Validation relocation limits must be nonnegative")
    return {
        "greedy_variant": "greedy_relocation",
        "greedy_swap_candidates": int(candidates), "greedy_relocation_candidates": int(candidates),
        "greedy_swap_passes": int(passes), "greedy_relocation_passes": int(passes),
    }


@contextmanager
def validation_session(model):
    """Validation must not change subsequent training sampling or configuration."""
    saved = capture_runtime(configs)
    modes = [(module, module.training) for module in model.modules()]
    try:
        vars(configs).update(validation_config_overrides())
        model.eval()
        yield
    finally:
        restore_runtime(configs, saved)
        for module, training in modes:
            module.training = training


def validation_summary(cases):
    fields = ("Makespan", "Tardiness", "Release_Count", "Stability_Cost", "OBJ") + tuple(
        f"{name}_Count" for name in configured_action_names())
    return {field: float(np.mean([row[field] for row in cases])) for field in fields}


def validate_greedy_details(model: HLPPOGateNet, device: torch.device, seed: int = 999):
    plan = validation_case_plan(seed)
    with validation_session(model):
        cases = [_validate_one_greedy(model, device, value, scenario_override=name) for name, value in plan]
    return validation_summary(cases), cases


def validate_greedy_in_workers(envs, model: HLPPOGateNet, device: torch.device, seed: int = 999):
    """Batch upper inference while reusing the existing rollout processes."""
    plan = validation_case_plan(seed)
    worker_count = int(envs.num_envs)
    n_actions = get_hl_action_dim(configs)
    overrides = validation_config_overrides()
    cases = []
    restored_states = restored_masks = None
    with validation_session(model):
        for offset in range(0, len(plan), worker_count):
            assignments = list(plan[offset:offset + worker_count])
            assignments.extend([None] * (worker_count - len(assignments)))
            try:
                outputs = envs.call("begin_validation", assignments, overrides)
                states = np.stack([item[0] for item in outputs])
                masks = np.asarray([
                    item[1].get("action_mask", np.ones(n_actions, dtype=np.bool_)) for item in outputs
                ], dtype=np.bool_)
                completed = np.asarray([case is None for case in assignments], dtype=np.bool_)
                while not np.all(completed):
                    active = np.flatnonzero(~completed)
                    actions = np.zeros(worker_count, dtype=np.int64)
                    with torch.no_grad():
                        logits, _ = model(torch.as_tensor(states[active], dtype=torch.float32, device=device))
                        masked_logits = mask_hl_action_logits(
                            logits, torch.as_tensor(masks[active], dtype=torch.bool, device=device))
                        actions[active] = torch.argmax(masked_logits, dim=1).cpu().numpy()
                    states, _, terminated, truncated, infos = envs.step(actions)
                    done = np.logical_or(terminated, truncated)
                    completed |= done
                    masks = vector_action_masks_from_info(infos, worker_count, n_actions)
                    if np.any(done) and not np.all(completed):
                        states, infos = envs.reset(options={"reset_mask": done.astype(np.bool_)})
                        reset_masks = vector_action_masks_from_info(infos, worker_count, n_actions)
                        masks[done] = reset_masks[done]
                results = envs.call("get_validation_result")
                for assignment, result in zip(assignments, results):
                    if assignment is None:
                        continue
                    if result is None or (result["Scenario"], int(result["Seed"])) != assignment:
                        raise RuntimeError("Worker returned the wrong validation case")
                    cases.append(result)
            finally:
                # This restores the exact cached training observations without an env reset.
                restored_states, restored_infos = envs.reset(options={"restore_training": True})
                restored_states = np.asarray(restored_states, dtype=np.float32).copy()
                restored_masks = vector_action_masks_from_info(restored_infos, worker_count, n_actions)
    if len(cases) != len(plan):
        raise RuntimeError("Missing validation results")
    return validation_summary(cases), cases, restored_states, restored_masks


def validate_greedy(model: HLPPOGateNet, device: torch.device, seed: int = 999) -> Tuple[float, float, int]:
    summary, _ = validate_greedy_details(model, device, seed)
    return summary["Makespan"], summary["Tardiness"], int(round(summary["Release_Count"]))


def train_hl_ppo_gate():
    start_ts = time.time()
    seed = int(getattr(configs, "hl_ppo_train_seed", getattr(configs, "event_seed", 42)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(getattr(configs, "device", "cpu"))
    action_names = configured_action_names()
    lower_methods = configured_lower_methods()
    model = HLPPOGateNet(
        obs_dim=get_hl_gate_state_dim(configs),
        n_actions=get_hl_action_dim(configs),
        hidden=int(getattr(configs, "hl_ppo_hidden_dim", 256)),
        num_layers=int(getattr(configs, "hl_ppo_num_layers", 3)),
        separate_trunks=bool(getattr(configs, "hl_ppo_separate_trunks", False)),
        actor_hidden=int(getattr(configs, "hl_ppo_actor_hidden_dim", getattr(configs, "hl_ppo_hidden_dim", 256))),
        actor_num_layers=int(getattr(configs, "hl_ppo_actor_num_layers", getattr(configs, "hl_ppo_num_layers", 3))),
        critic_hidden=int(getattr(configs, "hl_ppo_critic_hidden_dim", getattr(configs, "hl_ppo_hidden_dim", 256))),
        critic_num_layers=int(getattr(configs, "hl_ppo_critic_num_layers", getattr(configs, "hl_ppo_num_layers", 3))),
        value_hidden=int(getattr(configs, "hl_ppo_value_hidden_dim", getattr(configs, "hl_ppo_hidden_dim", 256))),
        value_num_layers=int(getattr(configs, "hl_ppo_value_num_layers", 1)),
        use_residual=bool(getattr(configs, "hl_ppo_use_residual", False)),
        use_glu=bool(getattr(configs, "hl_ppo_use_glu", False)),
        pre_norm=bool(getattr(configs, "hl_ppo_pre_norm", False)),
        manual_obs_dim=get_hl_manual_state_dim(configs),
        ll_embed_raw_dim=int(getattr(configs, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM)) if bool(getattr(configs, "hl_use_ll_buffer_embedding", False)) else 0,
        ll_embed_proj_dim=int(getattr(configs, "hl_ll_buffer_projection_dim", 16)),
        initial_release_prob=float(getattr(configs, "hl_initial_release_prob", -1.0)),
    ).to(device)

    updates = int(getattr(configs, "hl_ppo_updates", 200))
    lr_start = float(getattr(configs, "hl_ppo_lr", 1e-4))
    lr_end = float(getattr(configs, "hl_ppo_lr_end", 5e-5))
    lr_decay = bool(getattr(configs, "hl_ppo_lr_decay", True))
    gamma = float(getattr(configs, "hl_ppo_gamma", 0.99))
    gae_lambda = float(getattr(configs, "hl_ppo_gae_lambda", 0.95))
    clip_ratio = float(getattr(configs, "hl_ppo_clip", 0.2))
    value_coef = float(getattr(configs, "hl_ppo_value_coef", 0.5))
    entropy_start = float(getattr(configs, "hl_ppo_entropy_coef", 0.01))
    entropy_end = float(getattr(configs, "hl_ppo_entropy_end", entropy_start))
    entropy_decay = bool(getattr(configs, "hl_ppo_entropy_decay", False))
    update_epochs = int(getattr(configs, "hl_ppo_update_epochs", 5))
    minibatch_size = int(getattr(configs, "hl_ppo_minibatch_size", 64))
    max_grad_norm = float(getattr(configs, "hl_ppo_max_grad_norm", 1.0))
    num_envs = max(1, int(getattr(configs, "hl_ppo_num_envs", 1)))
    num_parallel_envs = parallel_env_count(
        num_envs, int(getattr(configs, "hl_ppo_max_parallel_envs", 0))
    )
    rollout_waves = (num_envs + num_parallel_envs - 1) // num_parallel_envs
    use_async_envs = bool(getattr(configs, "hl_ppo_use_async_envs", True))
    same_problem_eval_every = int(getattr(configs, "hl_ppo_same_problem_eval_every", 0))
    validate_every = int(getattr(configs, "hl_ppo_validate_every", 10))
    if validate_every > 0:
        validation_case_plan()
    episodes_per_instance = max(
        1,
        int(getattr(configs, "hl_ppo_instance_episodes", 10)),
    )
    optimizer = Adam(model.parameters(), lr=lr_start)
    name = str(getattr(configs, "hl_ppo_name", "hl_ppo_latest"))
    resume_dir = getattr(configs, "hl_ppo_resume_dir", "")
    checkpoint_every = int(getattr(configs, "hl_ppo_checkpoint_every", 10))
    stop_after = int(getattr(configs, "hl_ppo_stop_after_update", 0))
    if stop_after < 0 or stop_after > updates or (stop_after and not resume_dir):
        raise ValueError("stop_after_update requires a resume directory and an update within the training budget")
    resume = None
    saved = None
    completed_updates = 0
    elapsed_previous = 0.0
    if resume_dir:
        if checkpoint_every <= 0:
            raise ValueError("A positive checkpoint interval is required for resumable training")
        if (str(configs.scheduler_type).upper() != "PPO" or int(configs.ll_rollout_k) != 1
                or str(configs.ll_eval_action_selection).lower() != "greedy" or not configs.ll_ppo_model_path):
            raise ValueError("Resumable training requires fixed lower-level PPO weights and greedy single-path inference")
        resume = TrainingResume(resume_dir, name, configs)
        saved = resume.load_latest()
        if saved is not None:
            completed_updates = int(saved["update"])
            if not 1 <= completed_updates <= updates:
                raise ValueError("Invalid completed update in the resume checkpoint")
            if stop_after and stop_after <= completed_updates:
                raise ValueError("stop_after_update must be greater than the checkpoint's completed update")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            elapsed_previous = float(saved["elapsed"])
            use_async_envs = bool(saved["use_async_envs"])
            print(f"[RESUME] Update {completed_updates:04d} restored; next is {completed_updates + 1:04d}, total={updates}", flush=True)
        else:
            print(f"[RESUME] New run; checkpoint every {checkpoint_every} updates in {resume.root}", flush=True)

    use_logical_slots = rollout_waves > 1 or resume is not None
    env_fns = [
        make_env(i, num_envs, seed, start_episode=completed_updates) if use_logical_slots else make_env(i)
        for i in range(num_parallel_envs)
    ]
    seed_stride = 100_000
    seeds = [int(seed + env_idx * seed_stride) for env_idx in range(num_parallel_envs)]
    reset_kwargs = {"options": {"logical_env_offset": 0}} if use_logical_slots else {"seed": seeds}
    print(f"[INIT] {num_envs} logical envs/update; {num_parallel_envs} parallel workers; {rollout_waves} rollout wave(s)")
    if getattr(configs, "hl_due_date_change_count", 0):
        print(f"[INIT] Due-date events: {configs.hl_due_date_change_count} "
              f"({configs.hl_due_date_advance_count} advance / {configs.hl_due_date_delay_count} delay), "
              f"percentages={configs.hl_due_date_change_percentages}; "
              f"normal due range={configs.hl_due_date_k_normal_low:g}..{configs.hl_due_date_k_normal_high:g}")
    vector_kwargs = {"autoreset_mode": gym.vector.AutoresetMode.DISABLED}
    if use_async_envs:
        try:
            print(f"[INIT] creating AsyncVectorEnv with {num_parallel_envs} envs...")
            t_env_create = time.perf_counter()
            envs = gym.vector.AsyncVectorEnv(env_fns, **vector_kwargs)
            print(f"[INIT] AsyncVectorEnv created in {time.perf_counter() - t_env_create:.3f}s")
            print("[INIT] resetting envs; this may compute cadence baselines...")
            t_env_reset = time.perf_counter()
            states, reset_infos = envs.reset(**reset_kwargs)
            print(f"[INIT] env reset done in {time.perf_counter() - t_env_reset:.3f}s")
        except Exception:
            try:
                envs.close()
            except Exception:
                pass
            if saved is not None:
                raise
            print("[INIT] AsyncVectorEnv failed; falling back to SyncVectorEnv.")
            t_env_create = time.perf_counter()
            envs = gym.vector.SyncVectorEnv(env_fns, **vector_kwargs)
            print(f"[INIT] SyncVectorEnv created in {time.perf_counter() - t_env_create:.3f}s")
            print("[INIT] resetting envs; this may compute cadence baselines...")
            t_env_reset = time.perf_counter()
            states, reset_infos = envs.reset(**reset_kwargs)
            print(f"[INIT] env reset done in {time.perf_counter() - t_env_reset:.3f}s")
            use_async_envs = False
    else:
        print(f"[INIT] creating SyncVectorEnv with {num_parallel_envs} envs...")
        t_env_create = time.perf_counter()
        envs = gym.vector.SyncVectorEnv(env_fns, **vector_kwargs)
        print(f"[INIT] SyncVectorEnv created in {time.perf_counter() - t_env_create:.3f}s")
        print("[INIT] resetting envs; this may compute cadence baselines...")
        t_env_reset = time.perf_counter()
        states, reset_infos = envs.reset(**reset_kwargs)
        print(f"[INIT] env reset done in {time.perf_counter() - t_env_reset:.3f}s")
    states = np.asarray(states, dtype=np.float32)
    action_masks = vector_action_masks_from_info(
        reset_infos, num_parallel_envs, get_hl_action_dim(configs)
    )

    log_dir = high_level_log_dir() if resume is None else str(resume.root / "logs")
    plot_dir = high_level_plot_dir() if resume is None else str(resume.root / "plots")
    weight_dir = high_level_weight_dir() if resume is None else str(resume.root / "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    checkpoints = HighLevelCheckpointWriter(weight_dir, name, context={
        "Config_Path": str(getattr(configs, "config", "")),
        "Manual_State_Dim": get_hl_manual_state_dim(configs),
        "Manual_State_Schema": get_hl_manual_state_schema(configs),
        "Greedy_Buffer_Selection": str(getattr(configs, "greedy_buffer_selection", "negative_tail_slack")),
        "Greedy_Max_Orders_Per_Release": int(getattr(configs, "greedy_max_orders_per_release", 5)),
        "Validation_Every": validate_every,
        "Validation_Scenarios": getattr(configs, "hl_ppo_validation_scenarios", None),
        "Validation_Seeds": getattr(configs, "hl_ppo_validation_seeds", None),
        "Validation_Greedy_Overrides": validation_config_overrides() if validate_every > 0 else {},
        "Objective_Stability_Coef": float(getattr(configs, "hl_obj_stability_coef", 1.0)),
        "Objective_Performance_Coef": float(getattr(configs, "hl_obj_performance_coef", 1.0)),
    })
    history_ret, history_loss, history_ploss, history_vloss, history_entropy = [], [], [], [], []
    history_kl, history_clip, history_ev = [], [], []
    history_raw_adv_mean, history_raw_adv_std, history_raw_adv_pos = [], [], []
    history_return_std, history_value_std = [], []
    history_lr, history_non_hold_max_prob = [], []
    history_mk, history_td = [], []
    history_action_counts = [[] for _ in action_names]
    history_lower_method_counts = [[] for _ in lower_methods]
    history_buf, history_td_reward, history_flush = [], [], []
    history_stability_metrics = [[] for _ in STABILITY_METRIC_NAMES]
    history_stability_rewards = [[] for _ in STABILITY_METRIC_NAMES]
    history_obj = []
    history_obj_weighted = [[] for _ in OBJECTIVE_COMPONENT_NAMES]
    history_obj_shares = [[] for _ in OBJECTIVE_COMPONENT_NAMES]
    history_gmk, history_gtd, history_grel = [], [], []
    history_val_mk, history_val_td, history_val_rel = [], [], []
    history_collect_s, history_reset_s, history_merge_s, history_update_s, history_val_s = [], [], [], [], []
    val_updates, val_mk, val_td, val_rel, val_obj, val_sc = [], [], [], [], [], []
    validation_cases = []
    val_action_counts = []

    def write_validation_cases():
        if validation_cases:
            with open(os.path.join(log_dir, f"val_case_log_{name}.csv"), "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(validation_cases[0]))
                writer.writeheader()
                writer.writerows(validation_cases)

    if resume is not None:
        # Keep references to the lists used by the existing CSV and plot writers.
        histories = {key: value for key, value in locals().copy().items()
                     if isinstance(value, list) and (key.startswith(("history_", "val_")) or key == "validation_cases")}
    if saved is not None:
        if histories.keys() != saved["histories"].keys():
            raise ValueError("Unexpected history format in resume checkpoint")
        # The collector has already counted all previous episodes. Rebuild the
        # first wave at the next episode index, not at the preceding instance.
        if not (np.allclose(states, saved["next_states"].numpy(), rtol=1e-5, atol=1e-6)
                and np.array_equal(action_masks, saved["next_masks"].numpy())):
            raise RuntimeError("Could not reproduce the next rollout's starting state and action mask")
        for key, series in histories.items():
            series[:] = saved["histories"][key]
        checkpoints.restore_resume_state(saved["selection"])
        write_validation_cases()
        envs.call("restore_rollout_rng", saved["worker_rng"])
        restore_rng(saved["rng"])
        del saved

    pbar = tqdm(total=updates, initial=completed_updates, desc="PPO Gate Updates")
    for update_idx in range(completed_updates + 1, updates + 1):
        lr_now = current_lr(update_idx, updates, lr_start, lr_end, lr_decay)
        entropy_now = current_entropy(update_idx, updates, entropy_start, entropy_end, entropy_decay)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        episodes, states, action_masks, collect_s, reset_s = collect_episode_batch_waves(
            envs, states, model, device, action_masks, num_envs
        )

        t_merge = time.perf_counter()
        batch, adv, ret, ep = merge_episode_batch(
            episodes,
            gamma,
            gae_lambda,
        )
        merge_s = time.perf_counter() - t_merge

        t_update = time.perf_counter()
        upd = update_ppo(
            model=model,
            optimizer=optimizer,
            device=device,
            batch=batch,
            advantages=adv,
            returns=ret,
            clip_ratio=clip_ratio,
            value_coef=value_coef,
            entropy_coef=entropy_now,
            update_epochs=update_epochs,
            minibatch_size=minibatch_size,
            max_grad_norm=max_grad_norm,
        )
        update_s = time.perf_counter() - t_update
        val_s = 0.0

        history_ret.append(float(ep["episode_return"]))
        history_loss.append(float(upd["loss"]))
        history_ploss.append(float(upd["policy_loss"]))
        history_vloss.append(float(upd["value_loss"]))
        history_entropy.append(float(upd["entropy"]))
        history_kl.append(float(upd["approx_kl"]))
        history_clip.append(float(upd["clip_frac"]))
        history_ev.append(float(upd["explained_var"]))
        history_raw_adv_mean.append(float(upd["raw_adv_mean"]))
        history_raw_adv_std.append(float(upd["raw_adv_std"]))
        history_raw_adv_pos.append(float(upd["raw_adv_pos"]))
        history_return_std.append(float(upd["return_std"]))
        history_value_std.append(float(upd["value_std"]))
        history_lr.append(float(lr_now))
        history_non_hold_max_prob.append(float(ep["non_hold_max_prob"]))
        history_mk.append(float(ep["episode_mk"]))
        history_td.append(float(ep["episode_td"]))
        for action_idx in range(len(action_names)):
            history_action_counts[action_idx].append(
                float(ep["action_counts"][action_idx])
            )
        for method_idx in range(len(lower_methods)):
            history_lower_method_counts[method_idx].append(
                float(ep["lower_method_counts"][method_idx])
            )
        history_buf.append(float(ep["reward_buffer"]))
        history_td_reward.append(float(ep["reward_td"]))
        for metric_idx in range(len(STABILITY_METRIC_NAMES)):
            history_stability_metrics[metric_idx].append(
                float(ep["stability_metrics"][metric_idx])
            )
            history_stability_rewards[metric_idx].append(
                float(ep["stability_reward_components"][metric_idx])
            )
        history_obj.append(float(ep["objective"]))
        for component_idx in range(len(OBJECTIVE_COMPONENT_NAMES)):
            history_obj_weighted[component_idx].append(
                float(ep["objective_weighted_components"][component_idx])
            )
            history_obj_shares[component_idx].append(
                float(ep["objective_component_shares"][component_idx])
            )
        history_flush.append(float(ep["reward_flush"]))
        history_val_mk.append(float("nan"))
        history_val_td.append(float("nan"))
        history_val_rel.append(float("nan"))

        do_same_eval = (same_problem_eval_every > 0) and ((update_idx == 1) or (update_idx % same_problem_eval_every == 0))
        if do_same_eval:
            same_seed = int(seed + ((update_idx - 1) // episodes_per_instance))
            gmk, gtd, grel = eval_same_problem_greedy(model, device, same_seed)
        elif history_gmk:
            gmk, gtd, grel = history_gmk[-1], history_gtd[-1], history_grel[-1]
        else:
            gmk, gtd, grel = 0.0, 0.0, 0
        history_gmk.append(float(gmk))
        history_gtd.append(float(gtd))
        history_grel.append(int(grel))

        if (validate_every > 0) and (update_idx % validate_every == 0):
            t_val = time.perf_counter()
            validation, cases, states, action_masks = validate_greedy_in_workers(envs, model, device, seed=999)
            vmk, vtd = validation["Makespan"], validation["Tardiness"]
            vrel = validation["Release_Count"]
            saved_best = checkpoints.consider_validation(model, update_idx, validation, cases)
            val_s = time.perf_counter() - t_val
            val_updates.append(update_idx)
            val_mk.append(vmk)
            val_td.append(vtd)
            val_rel.append(vrel)
            val_obj.append(validation["OBJ"])
            val_sc.append(validation["Stability_Cost"])
            val_action_counts.append([validation[f"{action}_Count"] for action in action_names])
            validation_cases.extend({"Update": update_idx, **case} for case in cases)
            write_validation_cases()
            history_val_mk[-1] = float(vmk)
            history_val_td[-1] = float(vtd)
            history_val_rel[-1] = float(vrel)
            action_log = " | ".join(
                f"{action}={validation[f'{action}_Count']:5.1f}" for action in action_names)
            best_log = ""
            if checkpoints.best_update is not None:
                best_log = f" | BestOBJ={checkpoints.best_obj:.2f}@{checkpoints.best_update:04d}"
                if saved_best:
                    best_log += " | NewBest"
            tqdm.write(f">>> [VAL {update_idx:04d}] MK={vmk:7.1f} | TD={vtd:8.1f} | SC={validation['Stability_Cost']:8.2f} | OBJ={validation['OBJ']:9.2f} | Rel={vrel:5.1f} | {action_log} | Cases={len(cases)} | Workers={min(num_parallel_envs, len(cases))}{best_log}")

        history_collect_s.append(float(collect_s))
        history_reset_s.append(float(reset_s))
        history_merge_s.append(float(merge_s))
        history_update_s.append(float(update_s))
        history_val_s.append(float(val_s))

        avg10 = float(np.mean(history_ret[-10:]))
        line_parts = [
            f"[UPD {update_idx:04d}] R={history_ret[-1]:8.2f} (avg10={avg10:8.2f})",
            f"L={history_loss[-1]:7.4f}",
            f"PL={history_ploss[-1]:7.4f}",
            f"VL={history_vloss[-1]:7.4f}",
            f"MK={history_mk[-1]:7.1f}",
            f"TD={history_td[-1]:8.1f}",

            *[
                f"{method}={history_lower_method_counts[idx][-1]:4.0f}"
                for idx, method in enumerate(action_names[1:])
            ],
            f"R_buf={history_buf[-1]:7.2f}",
            f"RTD={history_td_reward[-1]:7.2f}",
            "RStab[A/F/M]="
            f"{history_stability_rewards[0][-1]:7.2f}/"
            f"{history_stability_rewards[1][-1]:7.2f}/"
            f"{history_stability_rewards[2][-1]:7.2f}",
            "M[A/F/M]="
            f"{history_stability_metrics[0][-1]:7.2f}/"
            f"{history_stability_metrics[1][-1]:7.2f}/"
            f"{history_stability_metrics[2][-1]:7.2f}",
            f"OBJ={history_obj[-1]:9.2f}",
            f"NonHoldMaxProb={history_non_hold_max_prob[-1]:7.3f}",
            f"KL={history_kl[-1]:7.4f}",
            f"Clip={history_clip[-1] * 100.0:5.1f}%",
            f"EV={history_ev[-1]:6.3f}",
            f"RawAdvStd={history_raw_adv_std[-1]:6.2f}",
            f"RawAdv+={history_raw_adv_pos[-1] * 100.0:5.1f}%",
            f"T[c/u/v]={collect_s:5.1f}/{update_s:4.1f}/{val_s:4.1f}s",
        ]
        if abs(history_flush[-1]) > 1e-12:
            insert_idx = len(line_parts) - 1
            line_parts.insert(insert_idx, f"RMK={history_flush[-1]:7.2f}")
        if getattr(configs, "hl_due_date_change_count", 0):
            applied = float(np.mean([episode["due_date_events_applied"] for episode in episodes]))
            planned = int(configs.hl_due_date_change_count)
            line_parts.insert(-1, f"Due={applied:.1f}/{planned}")
        tqdm.write(" | ".join(line_parts))
        if same_problem_eval_every > 0:
            tqdm.write(
                f"           GTD={history_gtd[-1]:8.1f} | GMK={history_gmk[-1]:7.1f} | GRel={history_grel[-1]:4d}"
            )
        pbar.update(1)
        pause = update_idx == stop_after and update_idx < updates
        if resume is not None and (update_idx % checkpoint_every == 0 or update_idx == updates or pause):
            path = resume.save(
                update_idx, model=model.state_dict(), optimizer=optimizer.state_dict(),
                histories=histories, selection=checkpoints.resume_state(),
                worker_rng=envs.call("rollout_rng_state"), rng=capture_rng(),
                next_states=torch.tensor(states), next_masks=torch.tensor(action_masks),
                use_async_envs=use_async_envs, elapsed=elapsed_previous + time.time() - start_ts,
            )
            tqdm.write(f"[RESUME] Saved update {update_idx:04d}: {path}")
        if pause:
            pbar.close()
            envs.close()
            print(f"[RESUME] Paused after update {update_idx:04d}; rerun without --hl_ppo_stop_after_update.", flush=True)
            return

    pbar.close()
    envs.close()

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    checkpoints.save_last(model, updates)
    tqdm.write(f"[CKPT] Last: {checkpoints.last_path}")
    if checkpoints.best_update is not None:
        tqdm.write(f"[CKPT] Best validation: {checkpoints.best_path} | Update={checkpoints.best_update} | OBJ={checkpoints.best_obj:.2f}")
    else:
        tqdm.write("[CKPT] No finite validation result; no best-validation checkpoint written this run.")

    train_log_path = os.path.join(log_dir, f"train_log_{name}.csv")
    val_log_path = os.path.join(log_dir, f"val_log_{name}.csv")
    with open(train_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Update", "Return", "Loss", "Policy_Loss", "Value_Loss", "Entropy", "Approx_KL", "Clip_Frac", "Explained_Var",
            "Raw_Adv_Mean", "Raw_Adv_Std", "Raw_Adv_Pos_Ratio", "Return_Std", "Value_Std",
            "LR", "NonHold_Max_Prob",
            "Val_Makespan", "Val_Tardiness", "Val_Release_Count",
            "Makespan", "Tardiness",
            *[f"{name}_Count" for name in action_names],
            "R_buf", "TD_Reward",
            "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count",
            "RStab_ASD", "RStab_Flip", "RStab_MCh", "OBJ",
            "OBJ_MK_Weighted", "OBJ_TD_Weighted", "OBJ_ASD_Weighted",
            "OBJ_Flip_Weighted", "OBJ_MCh_Weighted",
            "OBJ_MK_Share", "OBJ_TD_Share", "OBJ_ASD_Share",
            "OBJ_Flip_Share", "OBJ_MCh_Share", "MK_Reward",
            "Collect_Seconds", "Reset_Seconds", "Merge_Seconds", "Update_Seconds", "Validate_Seconds",
        ])
        for i in range(len(history_ret)):
            writer.writerow([
                i + 1, history_ret[i], history_loss[i], history_ploss[i], history_vloss[i], history_entropy[i],
                history_kl[i], history_clip[i], history_ev[i],
                history_raw_adv_mean[i], history_raw_adv_std[i], history_raw_adv_pos[i], history_return_std[i], history_value_std[i],
                history_lr[i], history_non_hold_max_prob[i],
                history_val_mk[i], history_val_td[i], history_val_rel[i],
                history_mk[i], history_td[i],
                *[history_action_counts[j][i] for j in range(len(action_names))],
                history_buf[i], history_td_reward[i],
                history_stability_metrics[0][i],
                history_stability_metrics[1][i],
                history_stability_metrics[2][i],
                history_stability_rewards[0][i],
                history_stability_rewards[1][i],
                history_stability_rewards[2][i],
                history_obj[i],
                *[history_obj_weighted[j][i] for j in range(len(OBJECTIVE_COMPONENT_NAMES))],
                *[history_obj_shares[j][i] for j in range(len(OBJECTIVE_COMPONENT_NAMES))],
                history_flush[i],
                history_collect_s[i], history_reset_s[i], history_merge_s[i], history_update_s[i], history_val_s[i],
            ])

    with open(val_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Update", "Makespan", "Tardiness", "Release_Count", "Stability_Cost", "OBJ",
                         *[f"{action}_Count" for action in action_names]])
        for i in range(len(val_updates)):
            writer.writerow([val_updates[i], val_mk[i], val_td[i], val_rel[i], val_sc[i], val_obj[i],
                             *val_action_counts[i]])

    x = np.arange(1, len(history_ret) + 1)
    fig, axs = plt.subplots(5, 1, figsize=(10, 20), sharex=True)
    axs[0].plot(x, history_ret, color="tab:red", alpha=0.8)
    axs[0].set_title("Training Return")
    axs[1].plot(x, history_loss, label="Total", color="tab:orange")
    axs[1].plot(x, history_ploss, label="Policy", color="tab:green")
    axs[1].plot(x, history_vloss, label="Value", color="tab:blue")
    axs[1].legend()
    axs[1].set_title("Training Loss")
    axs[2].plot(x, history_td, color="tab:green", alpha=0.8)
    axs[2].set_title("Train Tardiness")
    axs[3].plot(val_updates, val_rel, marker="o", color="tab:purple", alpha=0.8)
    axs[3].set_title("Validation Release Count")
    axs[4].plot(val_updates, val_td, marker="o", color="tab:blue", alpha=0.8)
    axs[4].set_title("Validation Tardiness")
    for ax in axs:
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"curve_{name}.png"), dpi=150)
    plt.close(fig)

    action_count_array = np.asarray(history_action_counts, dtype=np.float32).T
    stability_reward_array = np.asarray(history_stability_rewards, dtype=np.float32).T
    objective_weighted_array = np.asarray(history_obj_weighted, dtype=np.float32).T
    objective_share_array = np.asarray(history_obj_shares, dtype=np.float32).T
    save_action_count_plot(plot_dir, name, x, action_count_array)
    save_reward_components_plot(
        plot_dir,
        name,
        x,
        np.asarray(history_ret, dtype=np.float32),
        np.asarray(history_td_reward, dtype=np.float32),
        np.asarray(history_flush, dtype=np.float32),
        np.asarray(history_buf, dtype=np.float32),
        stability_reward_array,
    )
    save_objective_breakdown_plot(
        plot_dir,
        name,
        x,
        np.asarray(history_obj, dtype=np.float32),
        objective_weighted_array,
        objective_share_array,
    )

    elapsed = max(0.0, elapsed_previous + time.time() - start_ts)
    with open(os.path.join(log_dir, f"time_{name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"hl_ppo_name={name}\n")
        f.write(f"config_path={getattr(configs, 'config', '')}\n")
        f.write(f"elapsed_seconds={elapsed:.3f}\n")
        f.write(f"elapsed_hms={time.strftime('%H:%M:%S', time.gmtime(elapsed))}\n")
        f.write(f"updates={updates}\n")
        f.write(f"hl_ppo_lr={lr_start}\n")
        f.write(f"hl_ppo_lr_end={lr_end}\n")
        f.write(f"hl_ppo_gamma={gamma}\n")
        f.write(f"hl_ppo_gae_lambda={gae_lambda}\n")
        f.write(f"hl_ppo_clip={clip_ratio}\n")
        f.write(f"hl_ppo_entropy_coef={entropy_start}\n")
        f.write(f"hl_ppo_entropy_decay={entropy_decay}\n")
        f.write(f"hl_ppo_entropy_end={entropy_end}\n")
        f.write(f"hl_ppo_value_coef={value_coef}\n")
        f.write(f"hl_ppo_update_epochs={update_epochs}\n")
        f.write(f"hl_ppo_minibatch_size={minibatch_size}\n")
        f.write(f"hl_ppo_num_envs={num_envs}\n")
        f.write(f"hl_ppo_max_parallel_envs={num_parallel_envs}\n")
        f.write(f"hl_ppo_rollout_waves={rollout_waves}\n")
        f.write(f"hl_ppo_use_async_envs={use_async_envs}\n")
        f.write(f"hl_ppo_instance_episodes={episodes_per_instance}\n")

        for key in ("hl_ppo_validate_every", "hl_ppo_validation_scenarios", "hl_ppo_validation_seeds",
                    "hl_ppo_validation_greedy_candidates", "hl_ppo_validation_greedy_passes"):
            f.write(f"{key}={getattr(configs, key, None)}\n")
        f.write("hl_ppo_validation_backend=shared_training_workers\n")

    train_time_path = os.path.join(log_dir, "train_time.txt") if resume else os.path.abspath("train_time.txt")
    with open(train_time_path, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("========== HL PPO Gate Training ==========\n")
        f.write(f"hl_ppo_name={name}\n")
        f.write(f"config_path={getattr(configs, 'config', '')}\n")
        f.write(f"start_time={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_ts))}\n")
        f.write(f"end_time={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}\n")
        f.write(f"train_seconds={elapsed:.3f}\n")
        f.write(f"train_minutes={elapsed / 60.0:.3f}\n")
        f.write(f"train_hours={elapsed / 3600.0:.3f}\n")
        f.write(f"updates={updates}\n")
        f.write(f"hl_ppo_num_envs={num_envs}\n")
        f.write(f"hl_ppo_max_parallel_envs={num_parallel_envs}\n")
        f.write(f"hl_ppo_rollout_waves={rollout_waves}\n")
        f.write(f"hl_ppo_use_async_envs={use_async_envs}\n")
        f.write(f"hl_ppo_instance_episodes={episodes_per_instance}\n")
        f.write(f"avg_seconds_per_update={elapsed / max(1, updates):.3f}\n")


if __name__ == "__main__":
    train_hl_ppo_gate()
