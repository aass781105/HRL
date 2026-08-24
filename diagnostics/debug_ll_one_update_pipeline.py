"""Run one small lower-level PPO update and audit the full data pipeline.

The script is intentionally diagnostic only. It does not write a checkpoint and
does not change the production training entry point.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


STATE_FIELDS = (
    "fea_j_tensor",
    "op_mask_tensor",
    "fea_m_tensor",
    "mch_mask_tensor",
    "dynamic_pair_mask_tensor",
    "comp_idx_tensor",
    "candidate_tensor",
    "fea_pairs_tensor",
    "fea_glo_tensor",
)

REWARD_FIELDS = {
    "mk": "reward_mk_step",
    "td": "reward_td_step",
    "od": "reward_od_step",
    "wait_od": "reward_wait_od_step",
    "stability": "reward_stability_step",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "yaml_config" / "train_ll_fresh100_nostab_20_30.yml"),
    )
    parser.add_argument("--num-envs", type=int, default=3)
    parser.add_argument(
        "--freeze-critic",
        action="store_true",
        help="Use a separate critic encoder and freeze the complete critic path.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "diagnostics" / "ll_one_update_pipeline"),
    )
    return parser.parse_args()


def tensor_numpy(value):
    return value.detach().cpu().numpy()


def finite_summary(value):
    array = tensor_numpy(value) if hasattr(value, "detach") else np.asarray(value)
    numeric = np.asarray(array)
    if numeric.dtype == bool:
        numeric_float = numeric.astype(np.float64)
    else:
        numeric_float = numeric.astype(np.float64, copy=False)
    finite = np.isfinite(numeric_float)
    result = {
        "shape": list(numeric.shape),
        "dtype": str(numeric.dtype),
        "finite": bool(finite.all()),
        "finite_count": int(finite.sum()),
        "size": int(numeric.size),
        "nonzero_count": int(np.count_nonzero(numeric)),
    }
    if finite.any():
        finite_values = numeric_float[finite]
        result.update(
            {
                "min": float(finite_values.min()),
                "max": float(finite_values.max()),
                "mean": float(finite_values.mean()),
                "abs_max": float(np.abs(finite_values).max()),
            }
        )
    else:
        result.update({"min": None, "max": None, "mean": None, "abs_max": None})
    return result


def state_summary(state):
    return {
        field: finite_summary(getattr(state, field))
        for field in STATE_FIELDS
        if getattr(state, field, None) is not None
    }


def model_input_summary(model_state):
    names = (
        "fea_j",
        "op_mask",
        "candidate",
        "fea_m",
        "mch_mask",
        "comp_idx",
        "dynamic_pair_mask",
        "fea_pairs",
    )
    return {name: finite_summary(value) for name, value in zip(names, model_state)}


def as_env_array(info, key, env_count):
    value = info.get(key, np.zeros(env_count, dtype=np.float64))
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 1 and env_count > 1:
        array = np.repeat(array, env_count)
    if array.size != env_count:
        raise RuntimeError(f"{key} has shape {array.shape}, expected {env_count}")
    return array


def parameter_vector(model):
    import torch

    return torch.cat(
        [parameter.detach().reshape(-1).cpu() for parameter in model.policy.parameters()]
    )


def module_parameter_vector(module):
    import torch

    if module is None:
        return torch.empty(0)
    parameters = [parameter.detach().reshape(-1).cpu() for parameter in module.parameters()]
    return torch.cat(parameters) if parameters else torch.empty(0)


def path_parameter_vector(policy, module_names):
    import torch

    vectors = [
        module_parameter_vector(getattr(policy, name, None))
        for name in module_names
    ]
    vectors = [vector for vector in vectors if vector.numel()]
    return torch.cat(vectors) if vectors else torch.empty(0)


def freeze_critic_path(ppo):
    """Freeze both critic encoder and critic head in policy and policy_old."""
    module_names = ("critic_feature_exact", "critic")
    frozen_parameter_count = 0
    for policy in (ppo.policy, ppo.policy_old):
        for name in module_names:
            module = getattr(policy, name, None)
            if module is None:
                raise RuntimeError(
                    f"Cannot freeze critic path: policy has no module {name!r}"
                )
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
                frozen_parameter_count += int(parameter.numel())
    return module_names, frozen_parameter_count


def evaluate_value(policy, model_state):
    """Evaluate a fixed probe state without changing training-mode state."""
    import torch

    training_states = {module: module.training for module in policy.modules()}
    policy.eval()
    with torch.no_grad():
        _, values = policy(*model_state)
    for module, was_training in training_states.items():
        module.train(was_training)
    return values.detach().cpu().clone()


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def check_execution_transition(
    env,
    before_candidate_free,
    before_mch_free,
    before_queue_len,
    before_candidate,
    actions,
    done_before,
):
    """Check the append-only scheduling transition for every environment."""
    env_count = int(len(done_before))
    details = []
    passed = np.ones(env_count, dtype=bool)
    for env_idx in range(env_count):
        job_idx = int(actions[env_idx] // env.number_of_machines)
        machine_idx = int(actions[env_idx] % env.number_of_machines)
        if done_before[env_idx]:
            details.append(
                {
                    "pt": 0.0,
                    "start": 0.0,
                    "end": 0.0,
                    "candidate_free_ok": True,
                    "machine_free_ok": True,
                    "queue_increment_ok": True,
                    "start_formula_ok": True,
                    "execution_ok": True,
                }
            )
            continue

        op_idx = int(before_candidate[env_idx, job_idx])
        pt = float(env.op_pt[env_idx, op_idx, machine_idx])
        actual_end = float(env.op_ct[env_idx, op_idx])
        actual_start = actual_end - pt
        earliest = max(
            float(before_candidate_free[env_idx, job_idx]),
            float(env.release_time[env_idx, job_idx]),
        )
        expected_start = max(earliest, float(before_mch_free[env_idx, machine_idx]))
        candidate_free_ok = bool(
            np.isclose(
                float(env.candidate_free_time[env_idx, job_idx]),
                actual_end,
                atol=1e-6,
            )
        )
        machine_free_ok = bool(
            np.isclose(
                float(env.mch_free_time[env_idx, machine_idx]),
                max(float(before_mch_free[env_idx, machine_idx]), actual_end),
                atol=1e-6,
            )
        )
        queue_increment_ok = bool(
            int(env.mch_queue_len[env_idx, machine_idx])
            == int(before_queue_len[env_idx, machine_idx]) + 1
        )
        if bool(env.enable_gap_insertion):
            start_formula_ok = bool(actual_start + 1e-6 >= earliest)
        else:
            start_formula_ok = bool(np.isclose(actual_start, expected_start, atol=1e-6))
        execution_ok = bool(
            np.isfinite(pt)
            and pt > 0.0
            and np.isfinite(actual_start)
            and np.isfinite(actual_end)
            and candidate_free_ok
            and machine_free_ok
            and queue_increment_ok
            and start_formula_ok
        )
        passed[env_idx] = execution_ok
        details.append(
            {
                "pt": pt,
                "start": actual_start,
                "end": actual_end,
                "candidate_free_ok": candidate_free_ok,
                "machine_free_ok": machine_free_ok,
                "queue_increment_ok": queue_increment_ok,
                "start_formula_ok": start_formula_ok,
                "execution_ok": execution_ok,
            }
        )
    return details, passed


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Import the project training helpers only after parsing the local config.
    from train_ll_stability_finetune import (
        StabilityMemory,
        build_env,
        clone_policy_config,
        effective_due_mode,
        generate_batch,
        load_policy_checkpoint,
        load_project_config,
        safe_state_for_active_rows,
        set_seed,
    )
    configs, config_path = load_project_config(args.config)
    configs.ll_num_envs = int(args.num_envs)
    state_enabled = bool(getattr(configs, "ll_stability_enable", False))
    configs.ll_stability_enable = state_enabled
    configs.ll_stability_critic_summary = bool(
        getattr(configs, "ll_stability_critic_summary", False)
    ) if state_enabled else False
    configs.ll_stability_flip_coef = float(
        getattr(configs, "ll_stability_flip_coef", 0.0)
    )
    configs.ll_stability_machine_change_coef = float(
        getattr(configs, "ll_stability_machine_change_coef", 0.0)
    )
    configs.ll_reward_divisor = float(getattr(configs, "ll_reward_divisor", 10.0))
    set_seed(int(getattr(configs, "seed_train", 3)))

    # These modules import the project's global params object, so they must be
    # imported only after load_project_config has replaced sys.argv.
    from common_utils import sample_action
    from model.ll_ppo import LLMemory, LLPPO

    import torch

    reference_config = clone_policy_config(configs, stability=False)
    train_config = clone_policy_config(configs, stability=state_enabled)
    if args.freeze_critic:
        # This diagnostic must not reuse the actor's encoder for the critic.
        train_config.separate_actor_critic_encoder = True
    reference_ppo = LLPPO(reference_config)
    reference_path = load_policy_checkpoint(
        reference_ppo,
        getattr(configs, "ll_stability_reference_model_path"),
        torch,
    )
    train_ppo = LLPPO(train_config)
    loaded_path = load_policy_checkpoint(train_ppo, reference_path, torch)
    frozen_module_names = ()
    frozen_parameter_count = 0
    if args.freeze_critic:
        frozen_module_names, frozen_parameter_count = freeze_critic_path(train_ppo)

    low = int(getattr(configs, "ll_stability_target_jobs_low", 20))
    high = int(getattr(configs, "ll_stability_target_jobs_high", 30))
    target_rng = np.random.default_rng(int(getattr(configs, "seed_train", 3)))
    target_jobs = int(target_rng.integers(min(low, high), max(low, high) + 1))
    due_mode = effective_due_mode(configs, 0)
    samples = generate_batch(
        configs,
        reference_ppo,
        sample_index=0,
        target_jobs=target_jobs,
        due_mode=due_mode,
        num_envs=int(args.num_envs),
        allow_overdue=True,
    )
    env, state = build_env(configs, samples, stability_enabled=state_enabled)
    env_count = int(args.num_envs)
    memory = StabilityMemory(train_ppo.gamma, train_ppo.gae_lambda, LLMemory)

    trace_rows = []
    detailed_states = {}
    done = np.zeros(env_count, dtype=bool)
    max_steps = int(np.max(env.env_number_of_ops)) + 2
    reward_error_max = 0.0
    legal_action_all = True
    state_sync_all = True
    candidate_transition_all = True
    execution_all = True
    finite_all = True
    probability_all = True
    critic_probe_state = None
    critic_probe_before = None

    for step in range(max_steps):
        if bool(done.all()):
            break

        memory.push(state)
        before_state = {
            field: getattr(state, field).clone()
            for field in STATE_FIELDS
            if getattr(state, field, None) is not None
        }
        before_candidate = tensor_numpy(state.candidate_tensor).astype(np.int64, copy=True)
        before_mask = tensor_numpy(state.dynamic_pair_mask_tensor).astype(bool, copy=True)
        before_candidate_free = np.asarray(env.candidate_free_time, dtype=np.float64).copy()
        before_mch_free = np.asarray(env.mch_free_time, dtype=np.float64).copy()
        before_queue_len = np.asarray(env.mch_queue_len, dtype=np.int64).copy()
        model_state = safe_state_for_active_rows(state, done)
        if critic_probe_state is None:
            critic_probe_state = tuple(value.detach().clone() for value in model_state)
            critic_probe_before = evaluate_value(train_ppo.policy, critic_probe_state)
        model_inputs_ok = all(item["finite"] for item in model_input_summary(model_state).values())

        with torch.no_grad():
            pi, values = train_ppo.policy_old(*model_state)
            actions, log_probs = sample_action(pi)
        actions = actions.reshape(-1)
        log_probs = log_probs.reshape(-1)
        values = values.reshape(-1)

        pi_np = tensor_numpy(pi)
        action_np = tensor_numpy(actions).astype(np.int64)
        log_prob_np = tensor_numpy(log_probs)
        value_np = tensor_numpy(values)
        mask_flat = before_mask.reshape(env_count, -1)
        legal_counts = (~mask_flat).sum(axis=1)
        selected_jobs = action_np // int(configs.n_m)
        selected_machines = action_np % int(configs.n_m)
        selected_prob = pi_np[np.arange(env_count), action_np]
        invalid_mass = pi_np[mask_flat].sum() if mask_flat.any() else 0.0
        probability_sums = pi_np.sum(axis=1)
        action_legal = np.asarray(
            [
                bool(done[env_idx])
                or (
                    0 <= int(action_np[env_idx]) < mask_flat.shape[1]
                    and not bool(mask_flat[env_idx, action_np[env_idx]])
                )
                for env_idx in range(env_count)
            ],
            dtype=bool,
        )
        logprob_consistent = np.allclose(
            log_prob_np,
            np.log(np.maximum(selected_prob, 1e-30)),
            atol=2e-5,
            rtol=2e-5,
        )
        probability_ok = bool(
            np.isfinite(pi_np).all()
            and np.isfinite(value_np).all()
            and np.isfinite(log_prob_np).all()
            and np.allclose(probability_sums, 1.0, atol=2e-5)
            and invalid_mass <= 2e-5
            and logprob_consistent
        )

        selected_ops = np.full(env_count, -1, dtype=np.int64)
        for env_idx in range(env_count):
            if not done[env_idx]:
                selected_ops[env_idx] = before_candidate[env_idx, selected_jobs[env_idx]]

        next_state, reward, done_flag, info = env.step(action_np)
        done_after = np.asarray(done_flag, dtype=bool)
        reward_array = np.asarray(reward, dtype=np.float64).reshape(env_count)
        memory.action_seq.append(actions.detach())
        memory.log_probs.append(log_probs.detach())
        memory.val_seq.append(values.detach())
        memory.reward_seq.append(
            torch.as_tensor(reward_array, dtype=torch.float32, device=actions.device)
        )
        memory.done_seq.append(
            torch.as_tensor(done_after, dtype=torch.bool, device=actions.device)
        )
        component_arrays = {
            name: as_env_array(info, key, env_count)
            for name, key in REWARD_FIELDS.items()
        }
        reconstructed_reward = sum(component_arrays.values())
        reward_error = np.abs(reward_array - reconstructed_reward)
        reward_error_max = max(reward_error_max, float(reward_error.max()))

        after_candidate = tensor_numpy(next_state.candidate_tensor).astype(np.int64, copy=True)
        after_mask = tensor_numpy(next_state.dynamic_pair_mask_tensor).astype(bool, copy=True)
        expected_candidate = before_candidate.copy()
        for env_idx in range(env_count):
            if done[env_idx]:
                continue
            job_idx = int(selected_jobs[env_idx])
            op_idx = int(selected_ops[env_idx])
            last_op = int(env.job_last_op_id[env_idx, job_idx])
            expected_candidate[env_idx, job_idx] += int(op_idx != last_op)
        candidate_transition_ok = bool(np.array_equal(after_candidate, expected_candidate))
        candidate_sync_ok = bool(np.array_equal(after_candidate, env.candidate))
        mask_sync_ok = bool(np.array_equal(after_mask, env.dynamic_pair_mask))
        state_sync_ok = candidate_sync_ok and mask_sync_ok
        execution_details, execution_ok = check_execution_transition(
            env,
            before_candidate_free,
            before_mch_free,
            before_queue_len,
            before_candidate,
            action_np,
            done,
        )
        after_finite = all(
            item["finite"] for item in state_summary(next_state).values()
        )

        legal_action_all = legal_action_all and bool(action_legal.all())
        probability_all = probability_all and probability_ok
        state_sync_all = state_sync_all and state_sync_ok
        candidate_transition_all = candidate_transition_all and candidate_transition_ok
        execution_all = execution_all and bool(execution_ok.all())
        finite_all = finite_all and model_inputs_ok and after_finite

        for env_idx in range(env_count):
            trace_rows.append(
                {
                    "phase": "rollout",
                    "step": step,
                    "env": env_idx,
                    "done_before": int(done[env_idx]),
                    "done_after": int(done_after[env_idx]),
                    "legal_pairs": int(legal_counts[env_idx]),
                    "action": int(action_np[env_idx]),
                    "job": int(selected_jobs[env_idx]),
                    "machine": int(selected_machines[env_idx]),
                    "op": int(selected_ops[env_idx]),
                    "action_prob": float(selected_prob[env_idx]),
                    "log_prob": float(log_prob_np[env_idx]),
                    "value": float(value_np[env_idx]),
                    "reward": float(reward_array[env_idx]),
                    "reward_reconstructed": float(reconstructed_reward[env_idx]),
                    "reward_error": float(reward_error[env_idx]),
                    "reward_mk": float(component_arrays["mk"][env_idx]),
                    "reward_td": float(component_arrays["td"][env_idx]),
                    "reward_od": float(component_arrays["od"][env_idx]),
                    "reward_wait_od": float(component_arrays["wait_od"][env_idx]),
                    "reward_stability": float(component_arrays["stability"][env_idx]),
                    "candidate_before": int(before_candidate[env_idx, selected_jobs[env_idx]]),
                    "candidate_after": int(after_candidate[env_idx, selected_jobs[env_idx]]),
                    "action_legal_all": int(action_legal[env_idx]),
                    "probability_ok": int(probability_ok),
                    "candidate_transition_ok": int(candidate_transition_ok),
                    "state_sync_ok": int(state_sync_ok),
                    "execution_ok": int(execution_ok[env_idx]),
                    "pt": float(execution_details[env_idx]["pt"]),
                    "start": float(execution_details[env_idx]["start"]),
                    "end": float(execution_details[env_idx]["end"]),
                    "finite_ok": int(model_inputs_ok and after_finite),
                }
            )

        if step < 2 or step % 25 == 0:
            detailed_states[f"rollout_step_{step:03d}"] = {
                "before": {
                    field: finite_summary(value) for field, value in before_state.items()
                },
                "after": state_summary(next_state),
                "model_inputs": model_input_summary(model_state),
                "probability_sums": probability_sums.tolist(),
                "invalid_action_probability_mass": float(invalid_mass),
                "action_legal": action_legal.tolist(),
                "candidate_transition_ok": candidate_transition_ok,
                "state_sync_ok": state_sync_ok,
                "execution": execution_details,
            }

        done = done_after
        state = next_state

    memory.transpose_data()
    advantages, value_targets = memory.get_gae_advantages(
        normalize_vtarget=bool(getattr(configs, "ll_vtarget_norm", False))
    )
    transition_mask = memory.get_transition_mask()
    active_advantages = advantages[transition_mask]
    active_targets = value_targets[transition_mask]
    gae_ok = bool(
        torch.isfinite(advantages).all()
        and torch.isfinite(value_targets).all()
        and torch.isfinite(active_advantages).all()
        and torch.isfinite(active_targets).all()
    )
    memory_summary = {
        "rollout_steps": len(memory.reward_seq),
        "num_envs": env_count,
        "raw_transitions": int(len(memory.reward_seq) * env_count),
        "valid_transitions": int(transition_mask.sum().item()),
        "masked_transitions": int((~transition_mask).sum().item()),
        "advantage": finite_summary(active_advantages),
        "value_target": finite_summary(active_targets),
        "gae_ok": gae_ok,
    }

    before_parameters = parameter_vector(train_ppo)
    before_critic_parameters = path_parameter_vector(
        train_ppo.policy, frozen_module_names
    )
    before_actor_parameters = path_parameter_vector(
        train_ppo.policy, ("feature_exact", "actor")
    )
    loss, v_loss, p_loss = train_ppo.update(memory)
    after_parameters = parameter_vector(train_ppo)
    after_critic_parameters = path_parameter_vector(
        train_ppo.policy, frozen_module_names
    )
    after_actor_parameters = path_parameter_vector(
        train_ppo.policy, ("feature_exact", "actor")
    )
    parameter_delta = after_parameters - before_parameters
    critic_parameter_delta = after_critic_parameters - before_critic_parameters
    actor_parameter_delta = after_actor_parameters - before_actor_parameters
    critic_probe_after = (
        evaluate_value(train_ppo.policy, critic_probe_state)
        if critic_probe_state is not None
        else None
    )
    critic_probe_delta = (
        critic_probe_after - critic_probe_before
        if critic_probe_after is not None and critic_probe_before is not None
        else None
    )
    critic_requires_grad_ok = all(
        not parameter.requires_grad
        for policy in (train_ppo.policy, train_ppo.policy_old)
        for name in frozen_module_names
        for parameter in getattr(policy, name).parameters()
    ) if args.freeze_critic else True
    update_summary = {
        "loss": float(loss),
        "v_loss": float(v_loss),
        "p_loss": float(p_loss),
        "entropy": float(train_ppo.last_policy_stats.get("entropy", 0.0)),
        "clip_frac": float(train_ppo.last_policy_stats.get("clip_frac", 0.0)),
        "adv_std": float(train_ppo.last_policy_stats.get("adv_std", 0.0)),
        "grad_stats": dict(train_ppo.last_grad_stats),
        "critic_stats": dict(train_ppo.last_critic_stats),
        "parameter_l2_delta": float(torch.linalg.vector_norm(parameter_delta).item()),
        "changed_parameter_count": int(torch.count_nonzero(parameter_delta).item()),
        "parameter_count": int(after_parameters.numel()),
        "finite": bool(torch.isfinite(after_parameters).all()),
        "frozen_critic": bool(args.freeze_critic),
        "frozen_critic_modules": list(frozen_module_names),
        "frozen_critic_parameter_count": int(frozen_parameter_count),
        "critic_requires_grad_ok": critic_requires_grad_ok,
        "critic_parameter_l2_delta": float(torch.linalg.vector_norm(critic_parameter_delta).item())
        if critic_parameter_delta.numel()
        else 0.0,
        "actor_parameter_l2_delta": float(torch.linalg.vector_norm(actor_parameter_delta).item())
        if actor_parameter_delta.numel()
        else 0.0,
        "critic_probe_value_before": critic_probe_before.tolist()
        if critic_probe_before is not None
        else [],
        "critic_probe_value_after": critic_probe_after.tolist()
        if critic_probe_after is not None
        else [],
        "critic_probe_max_abs_delta": float(torch.abs(critic_probe_delta).max().item())
        if critic_probe_delta is not None and critic_probe_delta.numel()
        else 0.0,
    }

    # One post-update action verifies that the updated behavior policy still
    # receives the reset state, masks illegal pairs, and executes one step.
    post_state = env.reset()
    post_model_state = safe_state_for_active_rows(
        post_state, np.zeros(env_count, dtype=bool)
    )
    with torch.no_grad():
        post_pi, post_values = train_ppo.policy_old(*post_model_state)
        post_actions, post_log_probs = sample_action(post_pi)
    post_actions = post_actions.reshape(-1)
    post_pi_np = tensor_numpy(post_pi)
    post_actions_np = tensor_numpy(post_actions).astype(np.int64)
    post_mask = tensor_numpy(post_state.dynamic_pair_mask_tensor).astype(bool).reshape(env_count, -1)
    post_prob = post_pi_np[np.arange(env_count), post_actions_np]
    post_legal = np.asarray(
        [not bool(post_mask[i, post_actions_np[i]]) for i in range(env_count)],
        dtype=bool,
    )
    post_before_candidate = tensor_numpy(post_state.candidate_tensor).astype(np.int64, copy=True)
    post_before_candidate_free = np.asarray(env.candidate_free_time, dtype=np.float64).copy()
    post_before_mch_free = np.asarray(env.mch_free_time, dtype=np.float64).copy()
    post_before_queue_len = np.asarray(env.mch_queue_len, dtype=np.int64).copy()
    post_next_state, post_reward, post_done, post_info = env.step(post_actions_np)
    post_reward = np.asarray(post_reward, dtype=np.float64).reshape(env_count)
    post_components = {
        name: as_env_array(post_info, key, env_count)
        for name, key in REWARD_FIELDS.items()
    }
    post_reconstructed = sum(post_components.values())
    post_after_candidate = tensor_numpy(post_next_state.candidate_tensor).astype(np.int64, copy=True)
    post_execution_details, post_execution_ok = check_execution_transition(
        env,
        post_before_candidate_free,
        post_before_mch_free,
        post_before_queue_len,
        post_before_candidate,
        post_actions_np,
        np.zeros(env_count, dtype=bool),
    )
    post_rows = []
    for env_idx in range(env_count):
        post_rows.append(
            {
                "phase": "post_update",
                "step": 0,
                "env": env_idx,
                "done_before": 0,
                "done_after": int(np.asarray(post_done)[env_idx]),
                "legal_pairs": int((~post_mask[env_idx]).sum()),
                "action": int(post_actions_np[env_idx]),
                "job": int(post_actions_np[env_idx] // int(configs.n_m)),
                "machine": int(post_actions_np[env_idx] % int(configs.n_m)),
                "op": int(
                    post_before_candidate[
                        env_idx, post_actions_np[env_idx] // int(configs.n_m)
                    ]
                ),
                "action_prob": float(post_prob[env_idx]),
                "log_prob": float(tensor_numpy(post_log_probs.reshape(-1))[env_idx]),
                "value": float(tensor_numpy(post_values.reshape(-1))[env_idx]),
                "reward": float(post_reward[env_idx]),
                "reward_reconstructed": float(post_reconstructed[env_idx]),
                "reward_error": float(abs(post_reward[env_idx] - post_reconstructed[env_idx])),
                "reward_mk": float(post_components["mk"][env_idx]),
                "reward_td": float(post_components["td"][env_idx]),
                "reward_od": float(post_components["od"][env_idx]),
                "reward_wait_od": float(post_components["wait_od"][env_idx]),
                "reward_stability": float(post_components["stability"][env_idx]),
                "candidate_before": int(post_before_candidate[env_idx, post_actions_np[env_idx] // int(configs.n_m)]),
                "candidate_after": int(post_after_candidate[env_idx, post_actions_np[env_idx] // int(configs.n_m)]),
                "action_legal_all": int(post_legal[env_idx]),
                "probability_ok": int(np.isfinite(post_pi_np).all()),
                "candidate_transition_ok": 1,
                "state_sync_ok": int(
                    np.array_equal(
                        tensor_numpy(post_next_state.candidate_tensor), env.candidate
                    )
                    and np.array_equal(
                        tensor_numpy(post_next_state.dynamic_pair_mask_tensor),
                        env.dynamic_pair_mask,
                    )
                ),
                "execution_ok": int(post_execution_ok[env_idx]),
                "pt": float(post_execution_details[env_idx]["pt"]),
                "start": float(post_execution_details[env_idx]["start"]),
                "end": float(post_execution_details[env_idx]["end"]),
                "finite_ok": int(state_summary(post_next_state)["fea_j_tensor"]["finite"]),
            }
        )

    critic_freeze_invariant = True
    if args.freeze_critic:
        critic_freeze_invariant = bool(
            train_config.separate_actor_critic_encoder
            and update_summary["critic_requires_grad_ok"]
            and update_summary["critic_parameter_l2_delta"] <= 1e-10
            and update_summary["critic_probe_max_abs_delta"] <= 1e-6
            and update_summary["grad_stats"].get("critic_grad_norm", 0.0) <= 1e-10
            and update_summary["actor_parameter_l2_delta"] > 0.0
        )

    checks = {
        "state_and_model_finite": finite_all,
        "action_is_legal": legal_action_all and bool(post_legal.all()),
        "policy_probability_and_logprob": probability_all,
        "reward_reconstruction": reward_error_max <= 2e-5
        and all(float(row["reward_error"]) <= 2e-5 for row in post_rows),
        "candidate_transition": candidate_transition_all,
        "environment_execution": execution_all and bool(post_execution_ok.all()),
        "state_internal_sync": state_sync_all
        and all(bool(row["state_sync_ok"]) for row in post_rows),
        "gae_and_transition_mask": gae_ok,
        "ppo_update_finite_and_nonzero": update_summary["finite"]
        and np.isfinite(update_summary["loss"])
        and update_summary["changed_parameter_count"] > 0,
        "critic_freeze_invariant": critic_freeze_invariant,
    }
    report = {
        "config": str(config_path),
        "reference_checkpoint": str(reference_path),
        "loaded_checkpoint": str(loaded_path),
        "num_envs": env_count,
        "state_enabled": state_enabled,
        "separate_actor_critic_encoder": bool(
            getattr(train_config, "separate_actor_critic_encoder", False)
        ),
        "freeze_critic": bool(args.freeze_critic),
        "target_jobs": target_jobs,
        "due_mode": due_mode,
        "sample_kinds": [sample.get("kind") for sample in samples],
        "sample_op_counts": [int(sample["op_pt"].shape[0]) for sample in samples],
        "sample_job_counts": [int(sample["job_lengths"].shape[0]) for sample in samples],
        "state_snapshots": detailed_states,
        "memory": memory_summary,
        "update": update_summary,
        "reward_error_max": reward_error_max,
        "checks": checks,
        "overall_pass": bool(all(checks.values())),
    }

    write_csv(output_dir / "transition_trace.csv", trace_rows)
    write_csv(output_dir / "post_update_trace.csv", post_rows)
    (output_dir / "diagnostic_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )

    print(f"[CONFIG] {config_path}")
    print(f"[REFERENCE] {reference_path}")
    print(
        f"[SETUP] envs={env_count} target_jobs={target_jobs} due={due_mode} "
        f"state={state_enabled} kinds={report['sample_kinds']} "
        f"separate_encoder={report['separate_actor_critic_encoder']} "
        f"freeze_critic={report['freeze_critic']}"
    )
    print(
        f"[ROLLOUT] steps={memory_summary['rollout_steps']} "
        f"valid={memory_summary['valid_transitions']}/"
        f"{memory_summary['raw_transitions']} "
        f"reward_error_max={reward_error_max:.3e}"
    )
    print(
        f"[UPDATE] loss={loss:.6f} v_loss={v_loss:.6f} p_loss={p_loss:.6f} "
        f"entropy={update_summary['entropy']:.6f} "
        f"clip={update_summary['clip_frac'] * 100:.2f}% "
        f"parameter_delta={update_summary['parameter_l2_delta']:.6e}"
    )
    if args.freeze_critic:
        print(
            f"[FROZEN CRITIC] modules={frozen_module_names} "
            f"critic_param_delta={update_summary['critic_parameter_l2_delta']:.3e} "
            f"critic_probe_delta={update_summary['critic_probe_max_abs_delta']:.3e} "
            f"actor_param_delta={update_summary['actor_parameter_l2_delta']:.3e}"
        )
    for name, passed in checks.items():
        print(f"[CHECK] {name}: {'PASS' if passed else 'FAIL'}")
    print(f"[REPORT] {output_dir / 'diagnostic_report.json'}")
    print(f"[TRACE] {output_dir / 'transition_trace.csv'}")
    print(f"[POST] {output_dir / 'post_update_trace.csv'}")


if __name__ == "__main__":
    main()
