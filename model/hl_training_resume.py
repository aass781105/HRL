"""Checkpoint upper-level PPO at completed update boundaries."""

import os
import random
from pathlib import Path

import numpy as np
import torch

from model.hl_checkpointing import _atomic_write


def capture_rng():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    kind, keys, pos, has_gauss, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((kind, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count changed since the checkpoint")
        torch.cuda.set_rng_state_all(state["cuda"])


def resume_config(config):
    excluded = {"config", "hl_ppo_resume_dir", "hl_ppo_checkpoint_every", "hl_ppo_stop_after_update"}
    return {key: value for key, value in vars(config).items() if key not in excluded}


class TrainingResume:
    version = 1

    def __init__(self, directory, name, config):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths = tuple(str(self.root / f"{name}_resume_{slot}.pth") for slot in (1, 2))
        self.config = resume_config(config)
        self.slot = None

    def load_latest(self):
        found = False
        latest = None
        for slot, path in enumerate(self.paths):
            if not os.path.exists(path):
                continue
            found = True
            try:
                saved = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as error:
                print(f"[RESUME] Cannot read {path}: {error}", flush=True)
                continue
            if saved.get("version") != self.version:
                raise ValueError(f"Unsupported checkpoint version in {path}")
            if latest is None or saved["update"] > latest["update"]:
                latest, self.slot = saved, slot
        if latest is None:
            if found:
                raise RuntimeError("No readable resume checkpoint; refusing to start a new run")
            return None
        saved_config = latest["config"]
        changed = sorted(key for key in self.config.keys() | saved_config.keys()
                         if self.config.get(key) != saved_config.get(key))
        if changed:
            raise ValueError(f"Resume requires the same training config; changed: {', '.join(changed)}")
        return latest

    def save(self, update, **fields):
        slot = 0 if self.slot is None else 1 - self.slot
        path = self.paths[slot]
        saved = dict(fields, version=self.version, config=self.config, update=int(update))
        _atomic_write(path, lambda temporary: torch.save(saved, temporary))
        self.slot = slot
        return path
