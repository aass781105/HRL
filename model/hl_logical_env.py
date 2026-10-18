"""Reuse one rollout worker for multiple independent logical HLGateEnv slots."""

import gymnasium as gym


def parallel_env_count(num_envs: int, max_parallel_envs: int) -> int:
    if num_envs < 1 or max_parallel_envs < 0:
        raise ValueError("Environment count must be positive; parallel limit must be nonnegative")
    parallel = min(num_envs, max_parallel_envs or num_envs)
    if num_envs % parallel:
        raise ValueError("hl_ppo_num_envs must be divisible by hl_ppo_max_parallel_envs")
    return parallel


class LogicalSlotEnv(gym.Wrapper):
    """Switch slots only at episode resets; retain each slot's instance counter."""

    def __init__(self, env, worker_rank: int, num_envs: int, train_seed: int):
        super().__init__(env)
        self.worker_rank = int(worker_rank)
        self.logical_num_envs = int(num_envs)
        self.train_seed = int(train_seed)
        self._active_slot = self.worker_rank
        self._episode_counters = {}
        self._master_seeds = {}

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        offset = options.pop("logical_env_offset", None)
        slot = self._active_slot if offset is None else int(offset) + self.worker_rank
        if not 0 <= slot < self.logical_num_envs:
            raise ValueError(f"Logical environment slot out of range: {slot}")
        if seed is not None:
            self._master_seeds[slot] = int(seed)
            self._episode_counters[slot] = 0
        master_seed = self._master_seeds.setdefault(slot, self.train_seed + slot * 100_000)
        episode_index = self._episode_counters.get(slot, 0)
        self._active_slot = slot
        # HLGateEnv.reset owns seed progression and mixed-scenario rotation.
        self.env.scenario_slot = slot
        self.env.master_seed = master_seed
        self.env.internal_episode_counter = episode_index
        state, info = self.env.reset(options=options)
        self._episode_counters[slot] = int(self.env.internal_episode_counter)
        info = dict(info)
        info.update(logical_env_id=slot, logical_episode_index=episode_index)
        return state, info
