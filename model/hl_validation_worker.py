"""Run temporary validation episodes inside an existing rollout worker."""

import copy
import random

import gymnasium as gym
import numpy as np
import torch


def capture_runtime(config):
    return {
        "config": copy.deepcopy(vars(config)),
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_runtime(config, saved):
    vars(config).clear()
    vars(config).update(saved["config"])
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda"])


class ValidationWorkerEnv(gym.Wrapper):
    """Keep the training env untouched while a temporary validation env runs."""

    def __init__(self, env, worker_rank, validation_factory, metric_fn, config):
        super().__init__(env)
        self.worker_rank = int(worker_rank)
        self.validation_factory = validation_factory
        self.metric_fn = metric_fn
        self.config = config
        self._training_obs = None
        self._training_info = None
        self._saved_runtime = None
        self._validation_env = None
        self._validation_obs = None
        self._validation_done = False
        self._validation_result = None

    def _remember_training(self, observation, info):
        self._training_obs = np.asarray(observation).copy()
        self._training_info = copy.deepcopy(info)

    def _idle_output(self):
        mask = np.zeros(self.action_space.n, dtype=np.bool_)
        mask[0] = True
        return self._validation_obs.copy(), {"action_mask": mask}

    def begin_validation(self, assignments, overrides):
        if self._saved_runtime is not None:
            raise RuntimeError("Validation is already active")
        if self._training_obs is None:
            raise RuntimeError("Initialize training before reusing its workers")
        self._saved_runtime = capture_runtime(self.config)
        self._validation_obs = self._training_obs.copy()
        self._validation_done = False
        self._validation_result = None
        self._validation_counts = np.zeros(self.action_space.n, dtype=np.int64)
        try:
            vars(self.config).update(overrides)
            case = assignments[self.worker_rank]
            if case is None:
                return self._idle_output()
            scenario, self._validation_seed = case
            self._validation_env = self.validation_factory(
                scenario_override=scenario, decision_interval_override=1)
            if self._validation_env.observation_space != self.observation_space:
                raise ValueError("Training and validation observation spaces differ")
            if self._validation_env.action_space != self.action_space:
                raise ValueError("Training and validation action spaces differ")
            observation, info = self._validation_env.reset(seed=int(self._validation_seed))
            self._validation_obs = np.asarray(observation).copy()
            return observation, info
        except Exception:
            self.end_validation()
            raise

    def get_validation_result(self):
        if self._validation_env is not None and not self._validation_done:
            raise RuntimeError("Validation case has not finished")
        return copy.deepcopy(self._validation_result)

    def end_validation(self):
        if self._saved_runtime is None:
            return
        saved = self._saved_runtime
        try:
            if self._validation_env is not None:
                self._validation_env.close()
        finally:
            self._validation_env = None
            self._saved_runtime = None
            self._validation_done = False
            self._validation_result = None
            restore_runtime(self.config, saved)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if options.pop("restore_training", False):
            self.end_validation()
            if self._training_obs is None:
                raise RuntimeError("No training state to restore")
            return self._training_obs.copy(), copy.deepcopy(self._training_info)
        if self._saved_runtime is not None:
            if self._validation_env is None or self._validation_done:
                return self._idle_output()
            raise RuntimeError("Do not reset an unfinished validation case")
        observation, info = self.env.reset(seed=seed, options=options)
        self._remember_training(observation, info)
        return observation, info

    def step(self, action):
        if self._saved_runtime is None:
            result = self.env.step(action)
            self._remember_training(result[0], result[4])
            return result
        if self._validation_env is None or self._validation_done:
            observation, info = self._idle_output()
            return observation, 0., False, False, info
        self._validation_counts[int(action)] += 1
        result = self._validation_env.step(action)
        self._validation_obs = np.asarray(result[0]).copy()
        if result[2] or result[3]:
            self._validation_done = True
            self._validation_result = self.metric_fn(
                self._validation_env, self._validation_seed, self._validation_counts, result[4])
        return result

    def close(self):
        try:
            self.end_validation()
        finally:
            self.env.close()
