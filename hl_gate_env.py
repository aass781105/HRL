import math
import copy
import json
import os
from collections import deque
import numpy as np
from typing import Optional, Tuple, Dict

import gymnasium as gym
from gymnasium import spaces
import torch
from params import configs
from data_utils import SD2_instance_generator
from due_date_events import DueDateChangeSettings, DueDateStateMemory, apply_due_date_event
from dynamic_job_stream import register_initial_jobs, sample_initial_jobs
from hrl_orchestrator import GlobalTimelineOrchestrator, EventBurstGenerator
from ll_fjsp_env import LLFJSPEnv
from model.ll_dan_model import LLMLPNet
from model.hl_gate_state import (
    CumulativeArrivalStats,
    HL_DUE_DATE_GREEDY_STATE_DIM,
    HL_DUE_DATE_MEMORY_STATE_DIM,
    HL_LL_BUFFER_EMBED_DIM,
    HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY,
    calculate_hl_gate_state,
    compute_buffer_slack_stats,
    compute_wip_machine_tail_stats,
    get_hl_gate_state_dim,
    project_hl_manual_state,
)
from hl_env_scenarios import make_burst_sampler, resolve_hl_env_scenario, scenario_config
from common_utils import resolve_lower_level_weight_path, setup_seed
from stability_metrics import compute_dynamic_stability_counts, compute_release_stability_cost


_LL_ENCODER_MODEL = None
_LL_ENCODER_LOAD_FAILED = False

HOLD_ACTION = 0
LEGACY_LOWER_METHODS = ("ppo_reschedule", "greedy_insertion")
PPO_ANCHOR_METHODS = ("PPO_00", "PPO_30", "PPO_60", "PPO_90")
PPO_ANCHOR_RATIOS = (0.00, 0.30, 0.60, 0.90)
ACTION_MODE_LOWER_METHODS = "lower_methods"
ACTION_MODE_PPO_ANCHOR_METHODS = "ppo_anchor_methods"
SUPPORTED_HL_ACTION_MODES = (
    ACTION_MODE_LOWER_METHODS,
    ACTION_MODE_PPO_ANCHOR_METHODS,
)

# Keep the anchor names as the module-level default for older imports. Runtime
# callers should use get_hl_lower_methods() because the YAML selects the mode.
LOWER_METHODS = PPO_ANCHOR_METHODS
DEFAULT_LOWER_METHODS = PPO_ANCHOR_METHODS
HL_ACTION_DIM = 1 + len(DEFAULT_LOWER_METHODS)


def resolve_hl_action_mode(config=configs) -> str:
    mode = str(getattr(config, "hl_action_mode", "ppo_anchor_methods")).strip().lower()
    if mode not in SUPPORTED_HL_ACTION_MODES:
        raise ValueError(
            "hl_action_mode must be one of lower_methods or ppo_anchor_methods"
        )
    interval = int(getattr(config, "hl_gate_decision_interval", 1))
    if interval < 1:
        raise ValueError("hl_gate_decision_interval must be a positive integer")
    scheduler = str(getattr(config, "scheduler_type", "PPO")).strip().upper()
    if scheduler != "PPO":
        raise ValueError(f"hl_action_mode={mode} requires scheduler_type=PPO")
    return mode


def get_hl_lower_methods(config=configs):
    mode = resolve_hl_action_mode(config)
    if mode == ACTION_MODE_LOWER_METHODS:
        return LEGACY_LOWER_METHODS
    return PPO_ANCHOR_METHODS


def get_hl_action_names(config=configs):
    mode = resolve_hl_action_mode(config)
    if mode == ACTION_MODE_LOWER_METHODS:
        return ("HOLD", "PPO", "Greedy")
    return ("HOLD", *PPO_ANCHOR_METHODS)


def get_hl_action_mask(orch, t_now: float, config=configs, *, greedy_pending_job_ids=()) -> np.ndarray:
    """Return actions that have an eligible lower-level job at this state."""
    names = get_hl_action_names(config)
    mask = np.ones(len(names), dtype=np.bool_)
    if resolve_hl_action_mode(config) != ACTION_MODE_LOWER_METHODS:
        return mask

    if greedy_pending_job_ids:
        selected, repair_job_id = orch.greedy_due_date_candidates(t_now, greedy_pending_job_ids)
        mask[names.index("Greedy")] = bool(selected or repair_job_id is not None)
    else:
        mask[names.index("Greedy")] = bool(orch.greedy_buffer_candidates(t_now))
    return mask


def mask_hl_action_logits(logits: torch.Tensor, action_mask) -> torch.Tensor:
    """Apply an availability mask before constructing a categorical policy."""
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
    if mask.shape[-1] != logits.shape[-1]:
        raise ValueError(
            f"Action mask size {mask.shape[-1]} does not match logits size "
            f"{logits.shape[-1]}"
        )
    while mask.ndim < logits.ndim:
        mask = mask.unsqueeze(0)
    mask = torch.broadcast_to(mask, logits.shape)
    if torch.any(~mask.any(dim=-1)):
        raise ValueError("Each state must have at least one available high-level action")
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def lower_method_for_action(action: int, config=configs) -> Optional[str]:
    methods = get_hl_lower_methods(config)
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
        raise ValueError(f"high-level action must be an integer in [0, {len(methods)}]; got {action!r}")
    if int(action) < HOLD_ACTION or int(action) >= 1 + len(methods):
        raise ValueError(f"high-level action must be in [0, {len(methods)}]; got {action!r}")
    if int(action) == HOLD_ACTION:
        return None
    return methods[int(action) - 1]


def ppo_anchor_ratio_for_method(lower_method: str) -> float:
    try:
        return float(PPO_ANCHOR_RATIOS[PPO_ANCHOR_METHODS.index(lower_method)])
    except ValueError as exc:
        raise ValueError(f"Unknown PPO anchor method {lower_method!r}") from exc


def get_hl_action_dim(config=configs) -> int:
    return 1 + len(get_hl_lower_methods(config))


def release_with_lower_method(orch, t_event: float, event_id=None, lower_method: str = None,
                              *, select_buffer: bool = True, greedy_pending_job_ids=()):
    """Dispatch the lower scheduler selected by the configured action mode."""
    if lower_method is None:
        return orch.event_release_and_reschedule(t_event, event_id=event_id)
    configured_methods = get_hl_lower_methods(configs)
    if lower_method not in configured_methods:
        raise ValueError(f"Unknown lower method {lower_method!r}")
    if lower_method in LEGACY_LOWER_METHODS:
        selection = (
            {"greedy_pending_job_ids": greedy_pending_job_ids}
            if lower_method == "greedy_insertion" and greedy_pending_job_ids else {}
        )
        result = orch.event_release_and_reschedule(
            t_event,
            event_id=event_id,
            lower_method=lower_method,
            select_buffer=select_buffer,
            **selection,
        )
    else:
        result = orch.event_release_and_reschedule(
            t_event,
            event_id=event_id,
            lower_method="ppo_reschedule",
            ppo_anchor_ratio=ppo_anchor_ratio_for_method(lower_method),
            select_buffer=select_buffer,
        )
    result["lower_method"] = lower_method
    if lower_method in PPO_ANCHOR_METHODS:
        result["ppo_anchor_ratio"] = ppo_anchor_ratio_for_method(lower_method)
    return result


def terminal_ppo_flush(orch, t_event: float, event_id=None):
    """Finish all residual buffer work with full PPO, preserving Greedy limits."""
    return orch.event_release_and_reschedule(
        t_event,
        event_id=event_id,
        lower_method="ppo_reschedule",
        select_buffer=False,
    )


def _zero_ll_buffer_embedding(config=configs) -> np.ndarray:
    dim = int(getattr(config, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM))
    return np.zeros(dim, dtype=np.float32)


def _get_global_ll_encoder_model(config=configs):
    global _LL_ENCODER_MODEL, _LL_ENCODER_LOAD_FAILED
    if _LL_ENCODER_MODEL is not None:
        return _LL_ENCODER_MODEL
    if _LL_ENCODER_LOAD_FAILED:
        return None

    model_path = resolve_lower_level_weight_path(str(getattr(config, "ll_ppo_model_path", "") or ""), getattr(config, "data_source", "SD2"))
    if not model_path or not os.path.exists(model_path):
        _LL_ENCODER_LOAD_FAILED = True
        return None

    try:
        device = torch.device(getattr(config, "device", "cpu"))
        model = LLMLPNet(config).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _LL_ENCODER_MODEL = model
        return _LL_ENCODER_MODEL
    except Exception as exc:
        _LL_ENCODER_LOAD_FAILED = True
        if bool(getattr(config, "debug_hl_ll_buffer_embedding", False)):
            print(f"[HL-LL-EMB-WARN] failed to load low-level encoder: {exc}")
        return None


def compute_hl_ll_buffer_embedding(orch, t_now: float, n_machines: int, config=configs) -> np.ndarray:
    if not bool(getattr(config, "hl_use_ll_buffer_embedding", False)):
        return np.zeros(0, dtype=np.float32)
    if not orch or not getattr(orch, "buffer", None):
        return _zero_ll_buffer_embedding(config)

    model = _get_global_ll_encoder_model(config)
    if model is None:
        return _zero_ll_buffer_embedding(config)

    target_dim = int(getattr(config, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM))
    try:
        jobs = list(orch.buffer)
        jl_list, pt_list = orch._build_batch(jobs)
        due_rel = [float(job.meta.get("due_date", t_now)) - float(t_now) for job in jobs]
        release_rel = [0.0 for _ in jobs]
        env = LLFJSPEnv(n_j=len(jobs), n_m=int(n_machines))
        state = env.set_initial_data(
            jl_list,
            pt_list,
            due_date_list=[due_rel],
            true_due_date_list=[due_rel],
            release_time_list=[release_rel],
        )
        device = torch.device(getattr(config, "device", "cpu"))
        with torch.no_grad():
            _, _, fea_j_global, fea_m_global = model.feature_exact(
                state.fea_j_tensor.to(device),
                state.op_mask_tensor.to(device),
                state.candidate_tensor.to(device),
                state.fea_m_tensor.to(device),
                state.mch_mask_tensor.to(device),
                state.comp_idx_tensor.to(device),
                state.dynamic_pair_mask_tensor.to(device),
                state.fea_pairs_tensor.to(device),
            )
            emb = torch.cat((fea_j_global[0], fea_m_global[0]), dim=-1).detach().float().cpu().numpy()
        if emb.size < target_dim:
            emb = np.pad(emb, (0, target_dim - emb.size), mode="constant")
        elif emb.size > target_dim:
            emb = emb[:target_dim]
        return emb.astype(np.float32)
    except Exception as exc:
        if bool(getattr(config, "debug_hl_ll_buffer_embedding", False)):
            print(f"[HL-LL-EMB-WARN] failed to compute buffer embedding: {exc}")
        return _zero_ll_buffer_embedding(config)


def _baseline_cache_key(
    instance_seed: int,
    cadence: int,
    n_machines: int,
    init_jobs: int,
    event_horizon: int,
    interarrival_mean: float,
    burst_k: int,
    hl_env_scenario: str,
    hl_burst_size_mode: str,
    hl_burst_size_low: int,
    hl_burst_size_high: int,
    hl_bottleneck_order_prob: float,
    hl_bottleneck_order_machine_count: int,
    hl_bottleneck_exclude_urgent: bool,
    hl_bottleneck_group_sampling: str,
    hl_bottleneck_avoid_prev_machines: bool,
    ll_eval_action_selection: str,
    arrival_mode: str,
    interarrival_uniform_low: float,
    interarrival_uniform_high: float,
    due_date_tightness: float,
    due_date_mode: str,
    due_date_k_low: float,
    due_date_k_high: float,
    urgent_prob: float,
    urgent_k_low: float,
    urgent_k_high: float,
    normal_k_low: float,
    normal_k_high: float,
    pt_low: float,
    pt_high: float,
    op_per_job: float,
) -> str:
    return "|".join(
        [
            "baseline-v4",
            str(int(instance_seed)),
            str(int(cadence)),
            str(int(n_machines)),
            str(int(init_jobs)),
            str(int(event_horizon)),
            f"{float(interarrival_mean):.12g}",
            str(int(burst_k)),
            str(hl_env_scenario),
            str(hl_burst_size_mode),
            str(int(hl_burst_size_low)),
            str(int(hl_burst_size_high)),
            f"{float(hl_bottleneck_order_prob):.12g}",
            str(int(hl_bottleneck_order_machine_count)),
            str(bool(hl_bottleneck_exclude_urgent)),
            str(hl_bottleneck_group_sampling),
            str(bool(hl_bottleneck_avoid_prev_machines)),
            str(ll_eval_action_selection),
            str(arrival_mode),
            f"{float(interarrival_uniform_low):.12g}",
            f"{float(interarrival_uniform_high):.12g}",
            f"{float(due_date_tightness):.12g}",
            str(due_date_mode),
            f"{float(due_date_k_low):.12g}",
            f"{float(due_date_k_high):.12g}",
            f"{float(urgent_prob):.12g}",
            f"{float(urgent_k_low):.12g}",
            f"{float(urgent_k_high):.12g}",
            f"{float(normal_k_low):.12g}",
            f"{float(normal_k_high):.12g}",
            f"{float(pt_low):.12g}",
            f"{float(pt_high):.12g}",
            f"{float(op_per_job):.12g}",
        ]
    )


def compute_cadence_baseline_for_seed(
    instance_seed: int,
    *,
    n_machines: int,
    interarrival_mean: float,
    burst_k: int,
    event_horizon: int,
    init_jobs: int,
    cadence: int = 1,
    scenario: Optional[str] = None,
) -> Dict[str, float]:
    setup_seed(int(instance_seed))
    setattr(configs, "ll_eval_action_selection", "greedy")
    rng = np.random.default_rng(int(instance_seed))
    scenario = str(scenario).strip().lower() if scenario else resolve_hl_env_scenario(configs, rng)
    base_cfg = scenario_config(configs, scenario)
    gen = EventBurstGenerator(
        SD2_instance_generator,
        copy.deepcopy(base_cfg),
        int(n_machines),
        float(getattr(base_cfg, "interarrival_mean", interarrival_mean)),
        make_burst_sampler(base_cfg),
        rng,
    )
    orch = GlobalTimelineOrchestrator(int(n_machines), gen, t0=0.0)
    all_job_due_dates: Dict[int, float] = {}
    release_count = 0
    t_now = 0.0

    if int(init_jobs) > 0:
        init_cfg = copy.deepcopy(base_cfg)
        setattr(init_cfg, "init_jobs", int(init_jobs))
        init_job_specs = sample_initial_jobs(init_cfg, rng=rng, base_job_id=0, t_arrive=0.0)
        release_count += register_initial_jobs(orch, gen, init_job_specs, all_job_due_dates, t0=0.0)

    t_next = float(gen.sample_next_time(t_now))
    t_now = float(t_next)
    new_jobs = gen.generate_burst(t_now)
    if new_jobs:
        for job in new_jobs:
            all_job_due_dates[job.job_id] = job.meta["due_date"]
        orch.buffer.extend(new_jobs)
    t_next = float(gen.sample_next_time(t_now))

    events_done = 1
    cadence = max(1, int(cadence))
    event_td = []
    while True:
        if events_done % cadence == 0:
            orch.event_release_and_reschedule(float(t_now))
            release_count += 1
        else:
            orch.tick_without_release(float(t_now))
        event_td.append(float(orch.get_total_tardiness_estimate(all_job_due_dates)))

        if events_done >= int(event_horizon):
            break

        t_now = float(t_next)
        new_jobs = gen.generate_burst(t_now)
        if new_jobs:
            for job in new_jobs:
                all_job_due_dates[job.job_id] = job.meta["due_date"]
            orch.buffer.extend(new_jobs)
        t_next = float(gen.sample_next_time(t_now))
        events_done += 1

    while len(orch.buffer) > 0:
        orch.event_release_and_reschedule(t_next)
        release_count += 1

    final = orch.get_final_kpi_stats(all_job_due_dates)
    return {
        "td": float(final["tardiness"]),
        "mk": float(final["makespan"]),
        "release_count": int(release_count),
        "event_td": [float(x) for x in event_td],
    }


class HLGateEnv(gym.Env):
    _baseline_cache: Dict[str, Dict[str, object]] = {}
    _baseline_cache_loaded_paths = set()

    def __init__(self,
                 n_machines: int,
                 heuristic: str = "SPT",
                 interarrival_mean: float = 0.1,
                 burst_K: int = 10,
                 event_horizon: int = 200,
                 init_jobs: int = 0,
                 obs_buffer_cap: Optional[int] = None,
                 scenario_slot: Optional[int] = None,
                 scenario_override: Optional[str] = None,
                 decision_interval_override: Optional[int] = None):
        super().__init__()
        self.M = int(n_machines)
        self.interarrival_mean = float(interarrival_mean)
        self.burst_K = int(burst_K)
        self.event_horizon = int(event_horizon)
        self.init_jobs = int(init_jobs)
        self.due_date_settings = DueDateChangeSettings.from_config(configs)
        self.due_date_event_log = []
        self._pending_due_changes = []
        self._pending_arrival = True
        self._due_date_state_memory = None
        if self.due_date_settings.count:
            if self.event_horizon < 2:
                raise ValueError("Due-date events require at least two arrivals")
            if (self._resolve_td_credit_mode(), self._resolve_td_signal_source()) != ("step_only", "agent_only"):
                raise ValueError("Due-date events require step_only / agent_only TD credit")
            if resolve_hl_action_mode(configs) != ACTION_MODE_LOWER_METHODS:
                raise ValueError("Due-date events require hl_action_mode=lower_methods")
        self.scenario_slot = None if scenario_slot is None else int(scenario_slot)
        self.scenario_override = (
            str(scenario_override).strip().lower() if scenario_override is not None else None
        )
        if decision_interval_override is None:
            self.decision_interval_override = None
        else:
            self.decision_interval_override = int(decision_interval_override)
            if self.decision_interval_override < 1:
                raise ValueError("decision_interval_override must be a positive integer")
        self.resolved_hl_env_scenario = ""
        self.mean_pt = (float(configs.low) + float(configs.high)) / 2.0
        self.time_scale = self.mean_pt
        self.reward_base_scale = self.mean_pt
        self.gen = None
        self.orch = None
        self.t_now = 0.0
        self.t_next = 0.0
        self.events_done = 0
        self.episode_tardiness = 0.0
        self.release_count = 0
        self.agent_release_count = 0
        self.release_stability_cost_total = 0.0
        self.release_abs_start_time_deviation = 0.0
        self.release_pair_flip_count = 0
        self.release_machine_change_count = 0
        self.all_job_due_dates = {}
        self.arrival_history = CumulativeArrivalStats()
        self.baseline_final_td = 0.0
        self.baseline_final_mk = 0.0
        self.baseline_release_count = 0
        self.baseline_event_td = []
        setattr(configs, "ll_eval_action_selection", "greedy")
        self.baseline_cadence = int(getattr(configs, "baseline_cadence", 1))
        self.baseline_event_cadence = self._effective_baseline_event_cadence(self.baseline_cadence)
        self._last_release_event_idx = 0
        self._last_release_td = 0.0
        self._last_release_mk = 0.0
        self._prev_arrival_time = 0.0
        self.instance_seed = 0
        self.steps_since_last_release = 0
        self.use_ll_buffer_embedding = bool(getattr(configs, "hl_use_ll_buffer_embedding", False))
        self.ll_buffer_embedding_dim = int(getattr(configs, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM))
        self._ll_encoder_model = None
        self._ll_encoder_load_failed = False
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(get_hl_gate_state_dim(configs),),
            dtype=np.float32,
        )
        self.hl_action_mode = resolve_hl_action_mode(configs)
        self.action_space = spaces.Discrete(get_hl_action_dim(configs))

    @staticmethod
    def _resolve_td_signal_source() -> str:
        source = str(
            getattr(configs, "hl_td_signal_source", "baseline_gap_final")
        ).strip().lower()
        return source or "baseline_gap_final"

    def get_action_mask(self) -> np.ndarray:
        due_memory = getattr(self, "_due_date_state_memory", None)
        pending = due_memory.pending_job_ids() if due_memory is not None else ()
        mask = get_hl_action_mask(self.orch, float(self.t_now), greedy_pending_job_ids=pending)
        if not getattr(self, "_pending_arrival", True) and not self.orch.buffer:
            mask[1] = any(float(row["start"]) >= self.t_now and float(row["end"]) > self.t_now
                          for row in self.orch._last_full_rows)
        return mask

    @staticmethod
    def _resolve_td_credit_mode() -> str:
        mode = str(
            getattr(configs, "hl_td_credit_mode", "terminal_only")
        ).strip().lower()
        return mode or "terminal_only"

    @staticmethod
    def _resolve_td_coef() -> float:
        return float(getattr(configs, "hl_td_reward_coef", 0.0))

    @staticmethod
    def _compress_rel_tail(raw_value: float, threshold: float = 2.0, tail_scale: float = 1.0) -> float:
        abs_value = abs(float(raw_value))
        if abs_value <= threshold:
            return float(raw_value)
        tail = np.log1p((abs_value - threshold) / tail_scale)
        return float(np.sign(raw_value) * (threshold + tail))

    def _decision_interval(self) -> int:
        """Return the interval for this environment instance.

        Training environments use the configurable YAML interval. Evaluation
        environments can override it to one decision on every arrival without
        mutating the process-wide training configuration.
        """
        decision_interval_override = getattr(self, "decision_interval_override", None)
        if decision_interval_override is not None:
            return int(decision_interval_override)
        return max(1, int(getattr(configs, "hl_gate_decision_interval", 1)))

    def _is_decision_event(self, event_idx: int) -> bool:
        K = self._decision_interval()
        horizon = int(getattr(self, "event_horizon", getattr(configs, "event_horizon", 1)))
        event_idx = int(event_idx)
        return bool(event_idx >= horizon or event_idx % K == 0)

    def _effective_baseline_event_cadence(self, decision_cadence: int) -> int:
        decision_interval = self._decision_interval()
        return max(1, int(decision_cadence)) * decision_interval

    def _advance_sim_to_next_arrival(self, gen, orch, all_job_due_dates, t_next: float,
                                     *, arrival_history=None):
        t_event = float(t_next)
        new_jobs = gen.generate_burst(t_event)
        if new_jobs:
            for j in new_jobs:
                all_job_due_dates[j.job_id] = j.meta["due_date"]
            orch.buffer.extend(new_jobs)
        if arrival_history is not None:
            arrival_history.record(t_event, new_jobs, all_job_due_dates)
        return t_event, float(gen.sample_next_time(t_event))

    def _advance_to_next_arrival(self):
        self.t_now, self.t_next = self._advance_sim_to_next_arrival(
            self.gen, self.orch, self.all_job_due_dates, self.t_next,
            arrival_history=self.arrival_history,
        )

    def _reset_due_date_timeline(self):
        self.due_date_event_log = []
        self._pending_due_changes = []
        self._pending_arrival = True  # The first arrival has already been admitted.
        self._due_date_state_memory = (
            DueDateStateMemory() if getattr(configs, "hl_use_due_date_memory_state", False) else None
        )
        if not self.due_date_settings.count:
            return
        self._changed_job_ids = set()
        self._due_job_rng = np.random.default_rng([self.instance_seed, 7141])
        self._future_arrivals = deque()
        # Preserve the legacy arrival RNG sequence and keep future jobs out of the live system.
        time = self.t_next
        for _ in range(self.event_horizon - 1):
            jobs = self.gen.generate_burst(time)
            next_time = float(self.gen.sample_next_time(time))
            self._future_arrivals.append((time, jobs, next_time))
            time = next_time
        self._due_events = self.due_date_settings.draw_plan(
            self.instance_seed, self.t_now, self._future_arrivals[-1][0],
        )

    def _advance_mixed_timeline(self):
        """Admit the next arrival and/or due-date events at one timestamp."""
        while self._future_arrivals or self._due_events:
            next_arrival = self._future_arrivals[0][0] if self._future_arrivals else math.inf
            next_change = self._due_events[0].time if self._due_events else math.inf
            self.t_now = min(next_arrival, next_change)
            self._pending_arrival = self.t_now == next_arrival
            self._pending_due_changes = []
            if self._due_date_state_memory is not None:
                self._due_date_state_memory.forget_completed(self.orch, self.t_now)
            if self._pending_arrival:
                _, jobs, self.t_next = self._future_arrivals.popleft()
                self.orch.buffer.extend(jobs)
                for job in jobs:
                    self.all_job_due_dates[job.job_id] = job.meta["due_date"]
                self.arrival_history.record(self.t_now, jobs, self.all_job_due_dates)
            while self._due_events and self._due_events[0].time == self.t_now:
                record = apply_due_date_event(
                    self._due_events.popleft(), self.orch, self.all_job_due_dates,
                    self._changed_job_ids, self._due_job_rng,
                )
                self.due_date_event_log.append(record)
                if record["applied"]:
                    self._pending_due_changes.append(record)
                    if self._due_date_state_memory is not None:
                        self._due_date_state_memory.record_change(record)
            if self._pending_due_changes:
                self.orch.tick_without_release(self.t_now)
            if self._pending_arrival or self._pending_due_changes:
                return
        raise RuntimeError("Due-date timeline exhausted before the last arrival")

    def _mixed_event_requires_decision(self):
        return bool(self._pending_due_changes) or (
            self._pending_arrival and self._is_decision_event(self.events_done + 1)
        )

    def _execute_mixed_event(self, action):
        return self._single_arrival_step(
            action, is_mixed=True, is_arrival=self._pending_arrival,
            due_changes=self._pending_due_changes,
        )

    def _step_due_date_timeline(self, action):
        reward, info, done = self._execute_mixed_event(action)
        while not done:
            self._advance_mixed_timeline()
            if self._mixed_event_requires_decision():
                break
            auto_reward, auto_info, done = self._execute_mixed_event(HOLD_ACTION)
            reward += auto_reward
            info["reward_buffer_penalty"] += auto_info["reward_buffer_penalty"]
        info["action_mask"] = self.get_action_mask()
        return self._observe(), reward, done, False, info

    def _build_simulation(self, instance_seed: int, scenario_index: Optional[int] = None):
        setup_seed(int(instance_seed))
        setattr(configs, "ll_eval_action_selection", "greedy")
        rng = np.random.default_rng(int(instance_seed))
        if self.scenario_override:
            scenario = self.scenario_override
        else:
            scenario = resolve_hl_env_scenario(configs, rng, scenario_index=scenario_index)
        self.resolved_hl_env_scenario = str(scenario).strip().lower()
        base_cfg = scenario_config(configs, scenario)
        gen = EventBurstGenerator(
            SD2_instance_generator,
            copy.deepcopy(base_cfg),
            self.M,
            float(getattr(base_cfg, "interarrival_mean", self.interarrival_mean)),
            make_burst_sampler(base_cfg),
            rng,
        )
        orch = GlobalTimelineOrchestrator(self.M, gen, t0=0.0)
        all_job_due_dates = {}
        release_count = 0
        t_now = 0.0
        if self.init_jobs > 0:
            init_cfg = copy.deepcopy(base_cfg)
            setattr(init_cfg, "init_jobs", self.init_jobs)
            init_jobs = sample_initial_jobs(init_cfg, rng=rng, base_job_id=0, t_arrive=0.0)
            release_count += register_initial_jobs(orch, gen, init_jobs, all_job_due_dates, t0=0.0)
        t_next = float(gen.sample_next_time(t_now))
        t_now, t_next = self._advance_sim_to_next_arrival(
            gen, orch, all_job_due_dates, t_next, arrival_history=self.arrival_history)
        return rng, gen, orch, all_job_due_dates, t_now, t_next, release_count

    def _run_cadence_baseline(self, instance_seed: int, cadence: Optional[int] = None) -> Dict[str, object]:
        decision_cadence = max(1, int(self.baseline_cadence if cadence is None else cadence))
        event_cadence = self._effective_baseline_event_cadence(decision_cadence)
        cache_key = _baseline_cache_key(
            int(instance_seed),
            int(event_cadence),
            int(self.M),
            int(self.init_jobs),
            int(self.event_horizon),
            float(self.interarrival_mean),
            int(self.burst_K),
            str(getattr(self, "resolved_hl_env_scenario", getattr(configs, "hl_env_scenario", "baseline"))),
            str(getattr(configs, "hl_burst_size_mode", "fixed")),
            int(getattr(configs, "hl_burst_size_low", 1)),
            int(getattr(configs, "hl_burst_size_high", 5)),
            float(getattr(configs, "hl_bottleneck_order_prob", 0.0)),
            int(getattr(configs, "hl_bottleneck_order_machine_count", 1)),
            bool(getattr(configs, "hl_bottleneck_exclude_urgent", False)),
            str(getattr(configs, "hl_bottleneck_group_sampling", "random")),
            bool(getattr(configs, "hl_bottleneck_avoid_prev_machines", False)),
            str(getattr(configs, "ll_eval_action_selection", "greedy")),
            str(getattr(configs, "arrival_mode", "exponential")),
            float(getattr(configs, "interarrival_uniform_low", 10.0)),
            float(getattr(configs, "interarrival_uniform_high", 50.0)),
            float(getattr(configs, "hl_due_date_tightness", 1.2)),
            str(getattr(configs, "ll_due_date_mode", "k")),
            float(getattr(configs, "due_date_k_low", 1.2)),
            float(getattr(configs, "due_date_k_high", 2.0)),
            float(getattr(configs, "hl_due_date_urgent_prob", 0.0)),
            float(getattr(configs, "hl_due_date_k_urgent_low", 1.2)),
            float(getattr(configs, "hl_due_date_k_urgent_high", 2.0)),
            float(getattr(configs, "hl_due_date_k_normal_low", 1.2)),
            float(getattr(configs, "hl_due_date_k_normal_high", 2.0)),
            float(getattr(configs, "low", 1.0)),
            float(getattr(configs, "high", 99.0)),
            float(getattr(configs, "op_per_job", 5.0)),
        )
        cache_path = str(os.environ.get("PPO_GATE_BASELINE_CACHE_PATH", "ppo_gate_baseline_cache.json")).strip()
        if cache_path and cache_path not in self._baseline_cache_loaded_paths and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                for key, value in payload.items():
                    self._baseline_cache[key] = {
                        "td": float(value["td"]),
                        "mk": float(value["mk"]),
                        "release_count": int(value["release_count"]),
                        "event_td": [float(x) for x in value.get("event_td", [])],
                    }
                self._baseline_cache_loaded_paths.add(cache_path)
            except Exception:
                pass
        cached = self._baseline_cache.get(cache_key)
        if cached is not None:
            return cached

        baseline = compute_cadence_baseline_for_seed(
            int(instance_seed),
            n_machines=int(self.M),
            interarrival_mean=float(self.interarrival_mean),
            burst_k=int(self.burst_K),
            event_horizon=int(self.event_horizon),
            init_jobs=int(self.init_jobs),
            cadence=int(event_cadence),
            scenario=str(getattr(self, "resolved_hl_env_scenario", getattr(configs, "hl_env_scenario", "baseline"))),
        )
        result = {
            "td": float(baseline["td"]),
            "mk": float(baseline["mk"]),
            "release_count": int(baseline["release_count"]),
            "event_td": [float(x) for x in baseline.get("event_td", [])],
        }
        self._baseline_cache[cache_key] = result

        if cache_path:
            try:
                current_data = {}
                if os.path.exists(cache_path):
                    with open(cache_path, "r", encoding="utf-8") as f:
                        current_data = json.load(f)
                for key, val in self._baseline_cache.items():
                    current_data[key] = val
                temp_path = cache_path + ".tmp"
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(current_data, f, indent=2)
                if os.path.exists(temp_path):
                    try:
                        os.replace(temp_path, cache_path)
                    except OSError:
                        os.remove(temp_path)
                        with open(cache_path, "w", encoding="utf-8") as f:
                            json.dump(current_data, f, indent=2)
            except Exception:
                pass
        return result

    def _observe(self) -> np.ndarray:
        t_now = self.t_now
        rem = np.maximum(0.0, self.orch.machine_free_time - t_now)
        mx_l = np.max(rem)
        w_idle, u_idle = self.orch.compute_idle_stats(t_now, mx_l)
        buf_stats = self._get_buffer_stats(t_now)
        wip_job_stats = self.orch.get_wip_job_stats(t_now)
        wip_machine_tail_stats = compute_wip_machine_tail_stats(
            self.orch.machine_free_time,
            t_now,
            self.M,
        )
        inter_arrival_scaled = float((t_now - self._prev_arrival_time) / self.time_scale) if self.time_scale > 0 else 0.0
        is_last_step = getattr(self, "_pending_arrival", True) and (self.events_done + 1) >= self.event_horizon
        due_date_td_increase = None
        due_date_memory_state = None
        due_date_greedy_candidate_state = None
        if getattr(configs, "hl_use_due_date_memory_state", False):
            memory = getattr(self, "_due_date_state_memory", None)
            due_date_memory_state = (
                memory.features(self.orch, t_now) if memory is not None
                else (0.0,) * HL_DUE_DATE_MEMORY_STATE_DIM
            )
            if getattr(configs, "hl_use_due_date_greedy_candidate_state", False):
                due_date_greedy_candidate_state = (
                    self.orch.greedy_due_date_repair_state(t_now, memory.pending_job_ids())
                    if memory is not None else (0.0,) * HL_DUE_DATE_GREEDY_STATE_DIM
                )
        elif getattr(configs, "hl_use_due_date_td_increase_state", False):
            due_date_td_increase = sum(
                record["td_change"] for record in getattr(self, "_pending_due_changes", ())
            )
        obs = calculate_hl_gate_state(
            len(self.orch.buffer),
            self.orch.machine_free_time,
            t_now,
            self.M,
            0,
            self.time_scale,
            w_idle,
            u_idle,
            buf_stats,
            wip_job_stats,
            wip_op_count=wip_job_stats.get("wip_op_count", 0.0),
            wip_machine_tail_stats=wip_machine_tail_stats,
            inter_arrival_scaled=inter_arrival_scaled,
            is_last_step=is_last_step,
            buffer_jobs=self.orch.buffer,
            arrival_history_stats=self.arrival_history.snapshot(t_now),
            buffer_tail_slack_stats=self.orch.get_buffer_tail_slack_stats(t_now),
            due_date_td_increase=due_date_td_increase,
            due_date_memory_state=due_date_memory_state,
            due_date_greedy_candidate_state=due_date_greedy_candidate_state,
            wip_optimistic_negative_slack_sum=wip_job_stats.get(HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY),
            include_wip_td_gap=bool(getattr(configs, "hl_use_wip_td_gap_state", False)),
        )
        obs = project_hl_manual_state(obs, configs, current_time_scaled=t_now / self.time_scale)
        if self.use_ll_buffer_embedding:
            obs = np.concatenate((obs, self._compute_ll_buffer_embedding()), axis=0).astype(np.float32)
        return obs

    def _current_plan_makespan(self, t_now: Optional[float] = None) -> float:
        """Return the current absolute plan makespan at a release checkpoint."""
        reference_now = self.t_now if t_now is None else float(t_now)
        machine_free_time = getattr(self.orch, "machine_free_time", None)
        if machine_free_time is not None:
            values = np.asarray(machine_free_time, dtype=float).reshape(-1)
            finite = values[np.isfinite(values)]
            if finite.size:
                return max(reference_now, float(np.max(finite)))
        try:
            return max(
                reference_now,
                float(self.orch.get_final_kpi_stats(self.all_job_due_dates)["makespan"]),
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return reference_now

    def _get_ll_encoder_model(self):
        if self._ll_encoder_model is not None:
            return self._ll_encoder_model
        if self._ll_encoder_load_failed:
            return None

        model_path = resolve_lower_level_weight_path(str(getattr(configs, "ll_ppo_model_path", "") or ""), getattr(configs, "data_source", "SD2"))
        if not model_path or not os.path.exists(model_path):
            self._ll_encoder_load_failed = True
            return None

        try:
            device = torch.device(getattr(configs, "device", "cpu"))
            model = LLMLPNet(configs).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            self._ll_encoder_model = model
            return self._ll_encoder_model
        except Exception as exc:
            self._ll_encoder_load_failed = True
            if bool(getattr(configs, "debug_hl_ll_buffer_embedding", False)):
                print(f"[HL-LL-EMB-WARN] failed to load low-level encoder: {exc}")
            return None

    def _zero_ll_buffer_embedding(self) -> np.ndarray:
        return np.zeros(self.ll_buffer_embedding_dim, dtype=np.float32)

    def _compute_ll_buffer_embedding(self) -> np.ndarray:
        return compute_hl_ll_buffer_embedding(self.orch, self.t_now, self.M, configs)

    def _get_buffer_stats(self, t_now: float):
        current_stats = compute_buffer_slack_stats(
            self.orch.buffer,
            self.all_job_due_dates,
            t_now,
        )
        return {
            "buffer_neg_slack_ratio": current_stats["negative_slack_ratio"],
            "min_slack": current_stats["min_slack"],
            "avg_slack": current_stats["avg_slack"],
            "slack_std": current_stats["slack_std"],
            "slack_q25": current_stats["slack_q25"],
            "neg_slack_sum": current_stats["negative_slack_sum"],
            "total_work": current_stats["total_work"],
        }

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        options = options or {}
        count_episode = bool(options.get("count_episode", True))
        if seed is not None:
            self.master_seed = int(seed)
            self.internal_episode_counter = 0
        elif not hasattr(self, 'master_seed'):
            self.master_seed = int(getattr(configs, "event_seed", 42))
            self.internal_episode_counter = 0

        episodes_per_instance = max(1, int(getattr(configs, "hl_ppo_instance_episodes", 10)))
        episode_counter = int(self.internal_episode_counter)
        instance_seed = int(self.master_seed + (episode_counter // episodes_per_instance))
        instance_index = episode_counter // episodes_per_instance
        scenario_index = None
        if self.scenario_slot is not None and str(getattr(configs, "hl_env_scenario", "baseline")).strip().lower() == "mixed_base_urgent_burst":
            scenario_index = int(self.scenario_slot) + int(instance_index)
        if count_episode:
            self.internal_episode_counter += 1
        self.instance_seed = int(instance_seed)
        
        # Call super().reset for Gymnasium compliance (manages self.np_random)
        super().reset(seed=instance_seed)
        
        self.arrival_history = CumulativeArrivalStats()
        _, self.gen, self.orch, self.all_job_due_dates, self.t_now, self.t_next, self.release_count = self._build_simulation(
            instance_seed,
            scenario_index=scenario_index,
        )
        self.episode_tardiness, self.events_done = 0.0, 0
        self.agent_release_count = 0
        self.release_stability_cost_total = 0.0
        self.release_abs_start_time_deviation = 0.0
        self.release_pair_flip_count = 0
        self.release_machine_change_count = 0
        setattr(configs, "ll_eval_action_selection", "greedy")
        self.baseline_cadence = int(getattr(configs, "baseline_cadence", 1))
        self.baseline_event_cadence = self._effective_baseline_event_cadence(self.baseline_cadence)
        td_signal_source = self._resolve_td_signal_source()
        needs_baseline = td_signal_source in ("baseline_gap_final", "baseline_gap_release_interval")
        if options.get("needs_baseline", True) is False:
            needs_baseline = False
        if needs_baseline:
            baseline = self._run_cadence_baseline(instance_seed)
            self.baseline_final_td = float(baseline["td"])
            self.baseline_final_mk = float(baseline["mk"])
            self.baseline_release_count = int(baseline["release_count"])
            self.baseline_event_td = [float(x) for x in baseline.get("event_td", [])]
        else:
            self.baseline_final_td = 0.0
            self.baseline_final_mk = 0.0
            self.baseline_release_count = 0
            self.baseline_event_td = []

        # The first release compares against the episode's initial global TD,
        # not zero. Later releases replace this checkpoint after each release.
        initial_td = self.orch.get_total_tardiness_estimate(self.all_job_due_dates)
        self._last_release_event_idx = 0
        self._last_release_td = float(initial_td)
        self._last_release_mk = self._current_plan_makespan(self.t_now)
        self._prev_arrival_time = 0.0
        self.steps_since_last_release = 0

        self._reset_due_date_timeline()
        if self.due_date_settings.count:
            while not self._mixed_event_requires_decision():
                self._execute_mixed_event(HOLD_ACTION)
                self._advance_mixed_timeline()
        else:
            while not self._is_decision_event(self.events_done + 1):
                _, _, done = self._single_arrival_step(0)
                if done:
                    break

        return self._observe(), {
            "t_now": self.t_now,
            "instance_seed": instance_seed,
            "hl_scenario": self.resolved_hl_env_scenario,
            "action_mask": self.get_action_mask(),
        }

    def step(self, action: int):
        if self.due_date_settings.count:
            return self._step_due_date_timeline(action)
        K = self._decision_interval()

        while not self._is_decision_event(self.events_done + 1):
            _, _, done = self._single_arrival_step(0)
            if done:
                return self._observe(), 0.0, done, False, {
                    "event_id": self.events_done,
                    "executed_action": 0,
                    "auto_hold_to_decision": True,
                    "action_mask": self.get_action_mask(),
                }
        
        # 1. Execute the decision step
        reward, info, done = self._single_arrival_step(action)
        
        # Accumulators for skipped steps
        accumulated_reward = float(reward)
        accumulated_info = info.copy()
        
        # 2. Loop and auto-hold (action=0) for intermediate steps
        while not done:
            if self._is_decision_event(self.events_done + 1):
                break
                
            reward_auto, info_auto, done = self._single_arrival_step(0)
            accumulated_reward += float(reward_auto)
            
            # Accumulate info metrics
            for k in [
                "reward_buffer_penalty", "reward_td_penalty",
                "reward_stability_penalty",
                "release_stability_cost", "release_abs_start_time_deviation",
                "release_pair_flip_count", "release_machine_change_count",
                "release_common_operation_count",
                "reward_mk_penalty"
            ]:
                if k in accumulated_info and k in info_auto:
                    accumulated_info[k] = float(accumulated_info[k]) + float(info_auto[k])
            
            # For terminal state information, overwrite with latest
            for k in ["time", "inter_arrival", "event_id", "actual_td", "baseline_event_td"]:
                if k in info_auto:
                    accumulated_info[k] = info_auto[k]
                    
            if done:
                for k in ["episode_tardiness", "episode_makespan", "release_count", "agent_final_td", "stability_cost_total"]:
                    if k in info_auto:
                        accumulated_info[k] = info_auto[k]
                        
        accumulated_info["action_mask"] = self.get_action_mask()
        return self._observe(), accumulated_reward, done, False, accumulated_info

    def _single_arrival_step(self, action: int, *, is_mixed=False, is_arrival=True, due_changes=()):
        t_event = float(self.t_now)
        t_next = float(self.t_next)
        current_event_idx = int(self.events_done + int(is_arrival))
        inter_arrival = float(t_event - self._prev_arrival_time)
        due_change_delta_td = sum(record["td_change"] for record in due_changes)
        executed_action = int(action)
        action_dim = get_hl_action_dim(configs)
        if executed_action < HOLD_ACTION or executed_action >= action_dim:
            raise ValueError(
                f"high-level action must be in [0, {action_dim - 1}]; got {action!r}"
            )
        if (lower_method_for_action(executed_action) == "greedy_insertion"
                and not self.get_action_mask()[executed_action]):
            raise ValueError("Greedy is unavailable: no eligible buffer job or pending repair")
        if is_mixed and not is_arrival and not self.get_action_mask()[executed_action]:
            raise ValueError("Action is unavailable at this due-date event")
        forced_last_release = bool(
            is_arrival and current_event_idx >= self.event_horizon and executed_action == HOLD_ACTION
        )
        if forced_last_release:
            executed_action = HOLD_ACTION + 1
        release = executed_action != HOLD_ACTION
        lower_method = lower_method_for_action(executed_action)
        td_signal_source = self._resolve_td_signal_source()
        td_credit_mode = self._resolve_td_credit_mode()
        td_coef = self._resolve_td_coef()

        release_stability_metrics = {
            "abs_start_time_deviation": 0.0,
            "pair_flip_count": 0,
            "machine_change_count": 0,
            "common_operation_count": 0,
        }
        release_stability_cost = 0.0
        released_jobs = 0
        repaired_job_ids = []
        pure_reschedule = False
        due_memory = getattr(self, "_due_date_state_memory", None)
        dispatch = None
        if release:
            before_plan_rows = [
                dict(row) for row in getattr(self.orch, "_last_full_rows", [])
            ]
            selection = {}
            if due_memory is not None and lower_method == "greedy_insertion":
                pending = due_memory.pending_job_ids()
                if pending:
                    selection["greedy_pending_job_ids"] = pending
            dispatch = release_with_lower_method(
                self.orch, t_event, lower_method=lower_method, **selection,
            )
            if due_memory is not None:
                due_memory.on_dispatch(lower_method, dispatch)
            repaired_job_ids = dispatch.get("repaired_job_ids", [])
            if selection and dispatch.get("event") == "tick":
                release = False
            if due_changes:
                released_jobs = len(dispatch["released_job_ids"])
                pure_reschedule = not released_jobs and dispatch.get("operations_count", 0) > 0
        if release:
            self.release_count += 1
            self.agent_release_count += 1
            self.steps_since_last_release = 0
            after_plan_rows = [
                dict(row) for row in getattr(self.orch, "_last_full_rows", [])
            ]
            release_stability_metrics = compute_dynamic_stability_counts(
                before_plan_rows,
                after_plan_rows,
                t_event,
            )
            release_stability_cost = compute_release_stability_cost(
                release_stability_metrics
            )
            self.release_stability_cost_total = float(
                getattr(self, "release_stability_cost_total", 0.0)
            ) + release_stability_cost
            self.release_abs_start_time_deviation = float(
                getattr(self, "release_abs_start_time_deviation", 0.0)
            ) + float(
                release_stability_metrics["abs_start_time_deviation"]
            )
            self.release_pair_flip_count = int(
                getattr(self, "release_pair_flip_count", 0)
            ) + int(
                release_stability_metrics["pair_flip_count"]
            )
            self.release_machine_change_count = int(
                getattr(self, "release_machine_change_count", 0)
            ) + int(
                release_stability_metrics["machine_change_count"]
            )
        else:
            if dispatch is None:
                self.orch.tick_without_release(t_event)
            self.steps_since_last_release += 1
        actual_td_now = float(self.orch.get_total_tardiness_estimate(self.all_job_due_dates))
        actual_mk_now = self._current_plan_makespan(t_event)
        if due_changes:
            # The external TD shock is charged now, not again at the next release.
            self._last_release_td += due_change_delta_td

        # Buffer and release-level schedule stability rewards.
        scale = self.time_scale
        stability_reward_coef = float(
            getattr(configs, "hl_stability_reward_coef", 0.01)
        )
        r_stab = (
            -stability_reward_coef * release_stability_cost
            if release
            else 0.0
        )
        total_neg_slack = 0.0
        for job_state in self.orch.buffer:
            due_abs = float(job_state.meta.get("due_date", t_event))
            rem_work = 0.0
            for op in job_state.operations:
                v = np.array(op.time_row)
                rem_work += float(np.mean(v[v > 0])) if v[v > 0].size else 0.0
            slack = due_abs - t_event - rem_work
            if slack < 0.0:
                total_neg_slack += float(-slack)
        r_buf = -(total_neg_slack * float(getattr(configs, "hl_buffer_penalty_coef", 0.0))) / self.time_scale
        if not is_arrival:
            r_buf = 0.0

        self.events_done = current_event_idx
        done = bool(is_arrival and self.events_done >= self.event_horizon)

        r_td = 0.0
        r_mk = 0.0
        ep_mk = 0.0
        phi_before = 0.0
        phi_after = 0.0
        td_gap = 0.0
        baseline_step_td = float(self.baseline_event_td[current_event_idx - 1]) if current_event_idx - 1 < len(self.baseline_event_td) else 0.0
        prev_release_event_idx = int(self._last_release_event_idx)
        prev_agent_release_td = float(self._last_release_td)
        prev_agent_release_mk = float(self._last_release_mk)
        prev_baseline_td = float(self.baseline_event_td[prev_release_event_idx - 1]) if prev_release_event_idx > 0 and (prev_release_event_idx - 1) < len(self.baseline_event_td) else 0.0
        agent_td_delta = 0.0
        agent_mk_delta = 0.0
        baseline_td_delta = 0.0
        if done:
            while len(self.orch.buffer) > 0:
                before_flush = [dict(row) for row in self.orch._last_full_rows]
                dispatch = terminal_ppo_flush(self.orch, t_next)
                if due_memory is not None:
                    due_memory.on_dispatch("ppo_reschedule", dispatch)
                self.release_count += 1
                flush_metrics = compute_dynamic_stability_counts(
                    before_flush, self.orch._last_full_rows, t_next)
                flush_cost = compute_release_stability_cost(flush_metrics)
                release_stability_cost += flush_cost
                self.release_stability_cost_total += flush_cost
                for key in release_stability_metrics:
                    release_stability_metrics[key] += flush_metrics[key]
                self.release_abs_start_time_deviation += flush_metrics["abs_start_time_deviation"]
                self.release_pair_flip_count += flush_metrics["pair_flip_count"]
                self.release_machine_change_count += flush_metrics["machine_change_count"]
            r_stab = -stability_reward_coef * release_stability_cost
            
            final = self.orch.get_final_kpi_stats(self.all_job_due_dates)
            self.episode_tardiness = final["tardiness"]
            # Settle against the completed plan, including terminal buffer flush.
            actual_td_now = float(self.episode_tardiness)
            baseline_step_td = float(self.baseline_final_td)
            ep_mk = final["makespan"]
            actual_mk_now = float(ep_mk)
            terminal_scale = max(scale, 1e-8)
            td_gap = float(self.episode_tardiness - self.baseline_final_td)
            if td_credit_mode == "terminal_only" and abs(td_coef) > 1e-12:
                if td_signal_source == "baseline_gap_final":
                    r_td = float((-(td_gap) / terminal_scale) * td_coef)
                elif td_signal_source == "agent_only":
                    r_td = float((-(self.episode_tardiness) / terminal_scale) * td_coef)
            
            if td_credit_mode != "step_only":
                mk_norm = max(scale * float(self.event_horizon), scale)
                mk_ratio = (ep_mk / mk_norm)
                r_mk_raw = -(((mk_ratio + 1.0) ** 2) - 1.0) * float(
                    getattr(configs, "hl_mk_reward_coef", 0.0)
                )
                r_mk = float(r_mk_raw)
        elif not is_mixed:
            self._advance_to_next_arrival()
        if is_arrival:
            self._prev_arrival_time = t_event

        if (release or done) and td_credit_mode == "step_only" and abs(td_coef) > 1e-12:
            agent_td_delta = float(actual_td_now - self._last_release_td)
            baseline_td_delta = float(baseline_step_td - prev_baseline_td)
            if td_signal_source == "agent_only":
                td_signal_value = float(agent_td_delta)
            elif td_signal_source == "baseline_gap_release_interval":
                td_signal_value = float(agent_td_delta - baseline_td_delta)
            else:
                td_signal_value = 0.0
            r_td = float((-(td_signal_value) / scale) * td_coef)
            self._last_release_event_idx = int(current_event_idx)
            self._last_release_td = float(actual_td_now)
            if bool(getattr(configs, "debug_reward_trace", False)) and r_td > float(getattr(configs, "debug_reward_positive_threshold", 0.5)):
                print(
                    "[REWARD+]"
                    f" seed={self.instance_seed}"
                    f" event={current_event_idx}"
                    f" action=RELEASE"
                    f" prev_rel={prev_release_event_idx}"
                    f" agent_prev_td={prev_agent_release_td:.2f}"
                    f" agent_now_td={actual_td_now:.2f}"
                    f" agent_delta={agent_td_delta:.2f}"
                    f" base_prev_td={prev_baseline_td:.2f}"
                    f" base_now_td={baseline_step_td:.2f}"
                    f" base_delta={baseline_td_delta:.2f}"
                    f" r_td={r_td:.4f}"
                )

        if (release or done) and td_credit_mode == "step_only":
            mk_coef = float(getattr(configs, "hl_mk_reward_coef", 0.0))
            if abs(mk_coef) > 1e-12:
                agent_mk_delta = float(actual_mk_now - self._last_release_mk)
                r_mk = float((-(agent_mk_delta) / scale) * mk_coef)
                self._last_release_mk = float(actual_mk_now)
        if due_changes:
            r_td -= due_change_delta_td / scale * td_coef
            for record in due_changes:
                record.update(
                    action=get_hl_action_names(configs)[executed_action],
                    released_jobs=released_jobs, pure_reschedule=pure_reschedule,
                    repaired_job_ids=repaired_job_ids,
                )
        reward = r_stab + r_buf + r_td + r_mk

        info = {
            "event_id": current_event_idx,
            "time": t_event,
            "inter_arrival": inter_arrival,
            "forced_last_release": bool(forced_last_release),
            "requested_action": int(action),
            "executed_action": int(executed_action),
            "lower_method": lower_method,
            "repaired_job_ids": repaired_job_ids,
            "actual_td": actual_td_now,
            "baseline_td": float(self.baseline_final_td),
            "baseline_event_td": float(baseline_step_td),
            "episode_tardiness": self.episode_tardiness, 
            "episode_makespan": ep_mk,
            "release_count": self.release_count, 
            "reward_buffer_penalty": r_buf, 
            "reward_td_penalty": r_td,
            "reward_stability_penalty": r_stab,
            "release_stability_cost": float(release_stability_cost),
            "release_abs_start_time_deviation": float(
                release_stability_metrics["abs_start_time_deviation"]
            ),
            "release_pair_flip_count": int(
                release_stability_metrics["pair_flip_count"]
            ),
            "release_machine_change_count": int(
                release_stability_metrics["machine_change_count"]
            ),
            "release_common_operation_count": int(
                release_stability_metrics["common_operation_count"]
            ),
            "stability_cost_total": float(
                getattr(self, "release_stability_cost_total", 0.0)
            ),
            "reward_mk_penalty": r_mk,
            "phi_before": float(phi_before),
            "phi_after": float(phi_after),
            "agent_prev_release_event_id": int(prev_release_event_idx),
            "agent_last_release_td": float(prev_agent_release_td),
            "agent_td_delta": float(agent_td_delta),
            "agent_last_release_mk": float(prev_agent_release_mk),
            "agent_mk_delta": float(agent_mk_delta),
            "current_mk": float(actual_mk_now),
            "agent_final_td": float(self.episode_tardiness if done else 0.0),
            "baseline_prev_release_event_id": int(prev_release_event_idx),
            "baseline_last_release_td": float(prev_baseline_td),
            "baseline_td_delta": float(baseline_td_delta),
            "baseline_final_td": float(self.baseline_final_td),
            "baseline_final_mk": float(self.baseline_final_mk),
            "baseline_release_count": int(self.baseline_release_count),
            "baseline_cadence": int(self.baseline_cadence),
            "baseline_event_cadence": int(getattr(self, "baseline_event_cadence", self._effective_baseline_event_cadence(self.baseline_cadence))),
            "td_gap_vs_baseline_cadence": float(td_gap),
        }
        if is_mixed:
            info.update(
                is_arrival=is_arrival,
                due_date_changes_this_step=len(due_changes),
                due_date_td_change=float(due_change_delta_td),
                due_date_events_planned=self.due_date_settings.count,
                due_date_events_seen=len(self.due_date_event_log),
                due_date_events_applied=len(self._changed_job_ids),
            )
        
        return float(reward), info, done
