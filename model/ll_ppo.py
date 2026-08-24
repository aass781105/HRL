# from model.main_model_dynamic import *
from model.ll_dan_model import *
from common_utils import eval_actions
import torch.nn as nn
import torch
from copy import deepcopy
from params import configs
import numpy as np


class LLMemory:
    def __init__(self, gamma, gae_lambda):
        """
            the memory used for collect trajectories for PPO training
        :param gamma: discount factor
        :param gae_lambda: GAE parameter for PPO algorithm
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        # input variables of DANIEL
        self.fea_j_seq = []  # [N, tensor[sz_b, N, 8]]
        self.op_mask_seq = []  # [N, tensor[sz_b, N, 3]]
        self.fea_m_seq = []  # [N, tensor[sz_b, M, 6]]
        self.mch_mask_seq = []  # [N, tensor[sz_b, M, M]]
        self.dynamic_pair_mask_seq = []  # [N, tensor[sz_b, J, M]]
        self.comp_idx_seq = []  # [N, tensor[sz_b, M, M, J]]
        self.candidate_seq = []  # [N, tensor[sz_b, J]]
        self.fea_pairs_seq = []  # [N, tensor[sz_b, J]]

        # other variables
        self.action_seq = []  # action index with shape [N, tensor[sz_b]]
        self.reward_seq = []  # reward value with shape [N, tensor[sz_b]]
        self.val_seq = []  # state value with shape [N, tensor[sz_b]]
        self.done_seq = []  # done flag with shape [N, tensor[sz_b]]
        self.log_probs = []  # log(p_{\theta_old}(a_t|s_t)) with shape [N, tensor[sz_b]]

    def clear_memory(self):
        self.clear_state()
        del self.action_seq[:]
        del self.reward_seq[:]
        del self.val_seq[:]
        del self.done_seq[:]
        del self.log_probs[:]

    def clear_state(self):
        del self.fea_j_seq[:]
        del self.op_mask_seq[:]
        del self.fea_m_seq[:]
        del self.mch_mask_seq[:]
        del self.dynamic_pair_mask_seq[:]
        del self.comp_idx_seq[:]
        del self.candidate_seq[:]
        del self.fea_pairs_seq[:]

    def push(self, state):
        """
            push a state into the memory
        :param state: the MDP state
        :return:
        """
        # EnvState reuses internal buffers across steps, so memory must snapshot tensors.
        self.fea_j_seq.append(state.fea_j_tensor.clone())
        self.op_mask_seq.append(state.op_mask_tensor.clone())
        self.fea_m_seq.append(state.fea_m_tensor.clone())
        self.mch_mask_seq.append(state.mch_mask_tensor.clone())
        self.dynamic_pair_mask_seq.append(state.dynamic_pair_mask_tensor.clone())
        self.comp_idx_seq.append(state.comp_idx_tensor.clone())
        self.candidate_seq.append(state.candidate_tensor.clone())
        self.fea_pairs_seq.append(state.fea_pairs_tensor.clone())

    def transpose_data(self):
        """
            transpose the first and second dimension of collected variables
        """
        # 14
        t_Fea_j_seq = torch.stack(self.fea_j_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_op_mask_seq = torch.stack(self.op_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_Fea_m_seq = torch.stack(self.fea_m_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_mch_mask_seq = torch.stack(self.mch_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_dynamicMask_seq = torch.stack(self.dynamic_pair_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_Compete_m_seq = torch.stack(self.comp_idx_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_candidate_seq = torch.stack(self.candidate_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_pairMessage_seq = torch.stack(self.fea_pairs_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_action_seq = torch.stack(self.action_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_reward_seq = torch.stack(self.reward_seq, dim=0).transpose(0, 1).flatten(0, 1)
        self.t_old_val_seq = torch.stack(self.val_seq, dim=0).transpose(0, 1)
        t_val_seq = self.t_old_val_seq.flatten(0, 1)
        t_done_seq = torch.stack(self.done_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_logprobs_seq = torch.stack(self.log_probs, dim=0).transpose(0, 1).flatten(0, 1)

        return t_Fea_j_seq, t_op_mask_seq, t_Fea_m_seq, t_mch_mask_seq, t_dynamicMask_seq, \
               t_Compete_m_seq, t_candidate_seq, t_pairMessage_seq, \
               t_action_seq, t_reward_seq, t_val_seq, t_done_seq, t_logprobs_seq

    def get_gae_advantages(self, normalize_vtarget=False):
        """
            Compute the generalized advantage estimates
        :return: advantage sequences, state value sequence
        """

        reward_arr = torch.stack(self.reward_seq, dim=0)
        values = self.t_old_val_seq.transpose(0, 1)
        len_trajectory, len_envs = reward_arr.shape

        advantage = torch.zeros(len_envs, device=values.device)
        advantage_seq = []
        for i in reversed(range(len_trajectory)):

            if i == len_trajectory - 1:
                delta_t = reward_arr[i] - values[i]
            else:
                delta_t = reward_arr[i] + self.gamma * values[i + 1] - values[i]
            advantage = delta_t + self.gamma * self.gae_lambda * advantage
            advantage_seq.insert(0, advantage)

        # [sz_b, N]
        t_advantage_seq = torch.stack(advantage_seq, dim=0).transpose(0, 1).to(torch.float32)

        # [sz_b, N]
        v_target_seq = t_advantage_seq + self.t_old_val_seq

        if normalize_vtarget:
            v_target_seq = (v_target_seq - v_target_seq.mean(dim=1, keepdim=True)) \
                           / (v_target_seq.std(dim=1, keepdim=True) + 1e-8)

        # normalization
        t_advantage_seq = (t_advantage_seq - t_advantage_seq.mean(dim=1, keepdim=True)) \
                          / (t_advantage_seq.std(dim=1, keepdim=True) + 1e-8)

        return t_advantage_seq.flatten(0, 1), v_target_seq.flatten(0, 1)


class LLPPO:
    def __init__(self, config):
        """
            The implementation of PPO algorithm
        :param config: a package of parameters
        """
        self.lr = config.ll_lr
        self.gamma = config.ll_gamma
        self.gae_lambda = config.ll_gae_lambda
        self.eps_clip = config.ll_eps_clip
        self.k_epochs = config.ll_k_epochs
        self.tau = config.ll_tau

        self.ploss_coef = config.ll_ploss_coef
        self.vloss_coef = config.ll_vloss_coef
        self.entloss_coef = config.ll_entloss_coef
        self.minibatch_size = config.ll_minibatch_size
        self.normalize_vtarget = bool(getattr(config, "ll_vtarget_norm", False))
        self.critic_loss_type = str(getattr(config, "ll_critic_loss", "mse")).strip().lower()

        self.policy = LLMLPNet(config)
        self.policy_old = deepcopy(self.policy)

        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        self.V_loss_2 = nn.MSELoss()
        self.huber_delta = 1.0
        self.V_loss_huber = nn.HuberLoss(delta=self.huber_delta)
        self.device = torch.device(config.device)
        self.last_grad_stats = {
            "shared_grad_norm": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "critic_actor_ratio": 0.0,
        }
        self.last_critic_stats = {
            "delta_threshold": self.huber_delta,
            "over_delta_ratio": 0.0,
            "error_mean": 0.0,
            "error_std": 0.0,
        }

    @staticmethod
    def _module_grad_l2_norm(module):
        total_sq = 0.0
        for p in module.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            total_sq += float(torch.sum(g * g).item())
        return float(np.sqrt(total_sq))

    def update(self, memory):
        '''
        :param memory: data used for PPO training
        :return: total_loss and critic_loss
        '''

        t_data = memory.transpose_data()

        t_advantage_seq, v_target_seq = memory.get_gae_advantages(normalize_vtarget=self.normalize_vtarget)
        transition_mask = None
        get_transition_mask = getattr(memory, "get_transition_mask", None)
        if callable(get_transition_mask):
            transition_mask = get_transition_mask().to(
                device=t_advantage_seq.device,
                dtype=torch.bool,
            )

        full_batch_size = len(t_data[-1])
        num_batch = np.ceil(full_batch_size / self.minibatch_size)

        loss_epochs = 0.0
        v_loss_epochs = 0.0
        p_loss_epochs = 0.0
        num_effective_updates = 0
        grad_shared_epochs = 0.0
        grad_actor_epochs = 0.0
        grad_critic_epochs = 0.0
        err_mean_epochs = 0.0
        err_std_epochs = 0.0
        over_delta_ratio_epochs = 0.0
        entropy_epochs = 0.0
        clip_frac_epochs = 0.0
        adv_std_epochs = 0.0
        huber_delta = self.huber_delta

        for _ in range(self.k_epochs):

            # Split into multiple batches of updates due to memory limitations
            for i in range(int(num_batch)):
                if i + 1 < num_batch:
                    start_idx = i * self.minibatch_size
                    end_idx = (i + 1) * self.minibatch_size
                else:
                    # the last batch
                    start_idx = i * self.minibatch_size
                    end_idx = full_batch_size

                batch_dynamic_mask = t_data[4][start_idx:end_idx]
                valid_rows = ~batch_dynamic_mask.reshape(batch_dynamic_mask.size(0), -1).all(dim=1)
                if transition_mask is not None:
                    valid_rows = valid_rows & transition_mask[start_idx:end_idx]
                if not valid_rows.any():
                    continue

                policy_inputs = {
                    "fea_j": t_data[0][start_idx:end_idx][valid_rows],
                    "op_mask": t_data[1][start_idx:end_idx][valid_rows],
                    "candidate": t_data[6][start_idx:end_idx][valid_rows],
                    "fea_m": t_data[2][start_idx:end_idx][valid_rows],
                    "mch_mask": t_data[3][start_idx:end_idx][valid_rows],
                    "comp_idx": t_data[5][start_idx:end_idx][valid_rows],
                    "dynamic_pair_mask": batch_dynamic_mask[valid_rows],
                    "fea_pairs": t_data[7][start_idx:end_idx][valid_rows],
                }
                pis, vals = self.policy(**policy_inputs)

                action_batch = t_data[8][start_idx: end_idx][valid_rows]
                logprobs, entropy = eval_actions(pis, action_batch)
                ratios = torch.exp(logprobs - t_data[12][start_idx: end_idx][valid_rows].detach())

                advantages = t_advantage_seq[start_idx: end_idx][valid_rows]
                entropy_epochs += float(entropy.detach().item())
                clip_frac_epochs += float(((ratios < 1 - self.eps_clip) | (ratios > 1 + self.eps_clip)).float().mean().item())
                adv_std_epochs += float(advantages.detach().std(unbiased=False).item())
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

                if self.critic_loss_type == "huber":
                    v_loss = self.V_loss_huber(vals.squeeze(1), v_target_seq[start_idx: end_idx][valid_rows])
                else:
                    v_loss = self.V_loss_2(vals.squeeze(1), v_target_seq[start_idx: end_idx][valid_rows])
                critic_errors = (vals.squeeze(1) - v_target_seq[start_idx: end_idx][valid_rows]).detach()
                err_mean_epochs += float(critic_errors.mean().item())
                err_std_epochs += float(critic_errors.std(unbiased=False).item())
                over_delta_ratio_epochs += float((critic_errors.abs() > huber_delta).float().mean().item())
                p_loss = - torch.min(surr1, surr2)
                ent_loss = - entropy.clone()
                loss = self.vloss_coef * v_loss + self.ploss_coef * p_loss + self.entloss_coef * ent_loss

                self.optimizer.zero_grad()
                loss_epochs += loss.mean().detach()
                v_loss_epochs += v_loss.mean().detach()
                p_loss_epochs += p_loss.mean().detach()
                loss.mean().backward()
                feature_grad = self._module_grad_l2_norm(self.policy.feature_exact)
                critic_feature = getattr(self.policy, "critic_feature_exact", None)
                if critic_feature is not None:
                    feature_grad += self._module_grad_l2_norm(critic_feature)
                grad_shared_epochs += feature_grad
                grad_actor_epochs += self._module_grad_l2_norm(self.policy.actor)
                grad_critic_epochs += self._module_grad_l2_norm(self.policy.critic)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
                self.optimizer.step()
                num_effective_updates += 1
        # soft update
        for policy_old_params, policy_params in zip(self.policy_old.parameters(), self.policy.parameters()):
            policy_old_params.data.copy_(self.tau * policy_old_params.data + (1 - self.tau) * policy_params.data)

        if num_effective_updates == 0:
            self.last_grad_stats = {
                "shared_grad_norm": 0.0,
                "actor_grad_norm": 0.0,
                "critic_grad_norm": 0.0,
                "critic_actor_ratio": 0.0,
            }
            self.last_critic_stats = {
                "delta_threshold": huber_delta,
                "over_delta_ratio": 0.0,
                "error_mean": 0.0,
                "error_std": 0.0,
            }
            self.last_policy_stats = {
                "entropy": 0.0,
                "clip_frac": 0.0,
                "adv_std": 0.0,
            }
            return 0.0, 0.0, 0.0

        avg_shared = float(grad_shared_epochs) / num_effective_updates
        avg_actor = float(grad_actor_epochs) / num_effective_updates
        avg_critic = float(grad_critic_epochs) / num_effective_updates
        ratio = (avg_critic / max(avg_actor, 1e-12))
        self.last_grad_stats = {
            "shared_grad_norm": avg_shared,
            "actor_grad_norm": avg_actor,
            "critic_grad_norm": avg_critic,
            "critic_actor_ratio": float(ratio),
        }
        self.last_critic_stats = {
            "delta_threshold": huber_delta,
            "over_delta_ratio": float(over_delta_ratio_epochs) / num_effective_updates,
            "error_mean": float(err_mean_epochs) / num_effective_updates,
            "error_std": float(err_std_epochs) / num_effective_updates,
        }
        self.last_policy_stats = {
            "entropy": float(entropy_epochs) / num_effective_updates,
            "clip_frac": float(clip_frac_epochs) / num_effective_updates,
            "adv_std": float(adv_std_epochs) / num_effective_updates,
        }

        return float(loss_epochs) / num_effective_updates, float(v_loss_epochs) / num_effective_updates, float(p_loss_epochs) / num_effective_updates


def ll_ppo_initialize():
    ppo = LLPPO(config=configs)
    return ppo
