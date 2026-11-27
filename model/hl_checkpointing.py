"""Save inference-compatible final and best-validation high-level weights."""

import json
import math
import os

import torch


def _atomic_write(path, write):
    temporary = path + ".tmp"
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


class HighLevelCheckpointWriter:
    def __init__(self, directory, name, context=None):
        os.makedirs(directory, exist_ok=True)
        self.best_path = os.path.join(directory, f"{name}_best_val.pth")
        self.last_path = os.path.join(directory, f"{name}_last.pth")
        self.legacy_path = os.path.join(directory, f"{name}.pth")
        self.metadata_path = os.path.join(directory, f"{name}_checkpoints.json")
        self.best_obj = math.inf
        self.best_update = None
        self.metadata = {
            "Model_Name": name,
            "Selection_Criterion": "minimum mean validation OBJ; ties keep earlier update",
            "Context": context or {}, "Best_Validation": None, "Last": None,
        }

    def _save_state(self, model, path):
        # Serialize immediately; retaining state_dict references would track later updates.
        _atomic_write(path, lambda temporary: torch.save(model.state_dict(), temporary))

    def _save_metadata(self):
        def write(temporary):
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(self.metadata, handle, indent=2, allow_nan=False)

        _atomic_write(self.metadata_path, write)

    def consider_validation(self, model, update, summary, cases):
        objective = float(summary["OBJ"])
        if not math.isfinite(objective) or objective >= self.best_obj:
            return False
        if not cases:
            raise ValueError("Cannot select a best checkpoint without validation cases")
        self._save_state(model, self.best_path)
        self.best_obj = objective
        self.best_update = int(update)
        self.metadata["Best_Validation"] = {
            "Update": self.best_update, "OBJ": objective,
            "Weight_Path": os.path.abspath(self.best_path),
            "Case_Count": len(cases),
            "Case_Plan": [{"Scenario": str(case["Scenario"]), "Seed": int(case["Seed"])}
                          for case in cases],
            "Summary": {key: float(value) for key, value in summary.items()},
        }
        self._save_metadata()
        return True

    def save_last(self, model, update):
        self._save_state(model, self.last_path)
        # Keep existing HRL_MAIN/evaluation callers on the original final-weight path.
        self._save_state(model, self.legacy_path)
        self.metadata["Last"] = {
            "Update": int(update), "Weight_Path": os.path.abspath(self.last_path),
            "Legacy_Weight_Path": os.path.abspath(self.legacy_path),
        }
        self._save_metadata()

    def resume_state(self):
        weights = None if self.best_update is None else torch.load(
            self.best_path, map_location="cpu", weights_only=True)
        return {"best": self.metadata["Best_Validation"], "weights": weights}

    def restore_resume_state(self, state):
        best = state["best"]
        if best is not None:
            self.best_update = int(best["Update"])
            self.best_obj = float(best["OBJ"])
            self.metadata["Best_Validation"] = {**best, "Weight_Path": os.path.abspath(self.best_path)}
            _atomic_write(self.best_path, lambda temporary: torch.save(state["weights"], temporary))
        elif os.path.exists(self.best_path):
            os.replace(self.best_path, self.best_path + ".uncommitted")
        self._save_metadata()
