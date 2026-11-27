"""Reuse one rollout worker for multiple independent logical HLGateEnv slots."""

import gymnasium as gym
import numpy as np

from model.hl_training_resume import capture_rng, restore_rng


def parallel_env_count(num_envs: int, max_parallel_envs: int) -> int:
    if num_envs < 1 or max_parallel_envs < 0:
        raise ValueError("Environment count must be positive; parallel limit must be nonnegative")
    return min(num_envs, max_parallel_envs or num_envs)


class LogicalSlotEnv(gym.Wrapper):
    """Switch slots only at episode resets; retain each slot's instance counter."""

    def __init__(self, env, worker_rank: int, num_envs: int, train_seed: int, start_episode: int = 0):
        super().__init__(env)
        self.worker_rank = int(worker_rank)
        self.logical_num_envs = int(num_envs)
        self.train_seed = int(train_seed)
        self.start_episode = int(start_episode)
        self._active_slot = self.worker_rank
        self._inactive = False
        self._last_observation = None
        self._episode_counters = {}
        self._master_seeds = {}

    def _idle_output(self):
        observation = self._last_observation
        if observation is None:
            observation = np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)
        mask = np.zeros(self.action_space.n, dtype=np.bool_)
        mask[0] = True
        return observation.copy(), {
            "action_mask": mask, "logical_env_active": False,
            "logical_env_id": -1, "logical_episode_index": -1,
        }

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        offset = options.pop("logical_env_offset", None)
        if offset is not None and not 0 <= int(offset) < self.logical_num_envs:
            raise ValueError(f"Logical environment offset out of range: {offset}")
        if offset is None and self._inactive:
            return self._idle_output()
        slot = self._active_slot if offset is None else int(offset) + self.worker_rank
        self._inactive = slot >= self.logical_num_envs
        if self._inactive:
            # A trailing worker has no slot in this wave. Do not reset its env,
            # consume RNG, or advance a real slot's instance/episode counter.
            return self._idle_output()
        if seed is not None:
            self._master_seeds[slot] = int(seed)
            self._episode_counters[slot] = 0
        master_seed = self._master_seeds.setdefault(slot, self.train_seed + slot * 100_000)
        episode_index = self._episode_counters.get(slot, self.start_episode)
        self._active_slot = slot
        # HLGateEnv.reset owns seed progression and mixed-scenario rotation.
        self.env.scenario_slot = slot
        self.env.master_seed = master_seed
        self.env.internal_episode_counter = episode_index
        state, info = self.env.reset(options=options)
        self._last_observation = np.asarray(state).copy()
        self._episode_counters[slot] = int(self.env.internal_episode_counter)
        info = dict(info)
        info.update(logical_env_id=slot, logical_episode_index=episode_index, logical_env_active=True)
        return state, info

    def rollout_rng_state(self):
        return capture_rng()

    def restore_rollout_rng(self, worker_rng):
        restore_rng(worker_rng[self.worker_rank])

    def step(self, action):
        if self._inactive:
            observation, info = self._idle_output()
            return observation, 0., False, False, info
        result = self.env.step(action)
        self._last_observation = np.asarray(result[0]).copy()
        return result
