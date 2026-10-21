"""Best/final snapshots must stay independent and directly loadable."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from model.hl_checkpointing import HighLevelCheckpointWriter


class HighLevelCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.writer = HighLevelCheckpointWriter(self.directory.name, "gate")
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.cases = [{"Scenario": "baseline", "Seed": 999}]

    def set_weight(self, value):
        with torch.no_grad():
            self.model.weight.fill_(value)

    def saved_weight(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)["weight"].item()

    def test_first_and_strict_improvements_only(self):
        for update, obj, weight, wanted in ((20, 30., 1., True), (40, 40., 2., False),
                                             (60, 30., 3., False), (80, 20., 4., True)):
            self.set_weight(weight)
            self.assertEqual(self.writer.consider_validation(
                self.model, update, {"OBJ": obj, "Tardiness": 5.}, self.cases), wanted)
        self.assertEqual(self.writer.best_update, 80)
        self.assertEqual(self.saved_weight(self.writer.best_path), 4.)
        metadata = json.loads(Path(self.writer.metadata_path).read_text())
        self.assertEqual(metadata["Best_Validation"]["OBJ"], 20.)
        self.assertEqual(metadata["Best_Validation"]["Case_Plan"], self.cases)

    def test_last_does_not_replace_best_and_legacy_stays_last(self):
        self.set_weight(1.)
        self.writer.consider_validation(self.model, 120, {"OBJ": 10.}, self.cases)
        self.set_weight(2.)
        self.writer.save_last(self.model, 200)
        self.assertEqual(self.saved_weight(self.writer.best_path), 1.)
        self.assertEqual(self.saved_weight(self.writer.last_path), 2.)
        self.assertEqual(self.saved_weight(self.writer.legacy_path), 2.)
        metadata = json.loads(Path(self.writer.metadata_path).read_text())
        self.assertEqual(metadata["Best_Validation"]["Update"], 120)
        self.assertEqual(metadata["Last"]["Update"], 200)

    def test_no_validation_and_nonfinite_obj_do_not_create_best(self):
        for objective in (float("nan"), float("inf"), -float("inf")):
            self.assertFalse(self.writer.consider_validation(
                self.model, 20, {"OBJ": objective}, self.cases))
        self.writer.save_last(self.model, 200)
        self.assertFalse(Path(self.writer.best_path).exists())
        self.assertIsNone(self.writer.best_update)
        self.assertIsNone(json.loads(Path(self.writer.metadata_path).read_text())["Best_Validation"])

    def test_failed_atomic_save_preserves_previous_best(self):
        self.set_weight(1.)
        self.writer.consider_validation(self.model, 20, {"OBJ": 10.}, self.cases)
        with patch("model.hl_checkpointing.torch.save", side_effect=OSError("disk full")), \
             self.assertRaisesRegex(OSError, "disk full"):
            self.writer.consider_validation(self.model, 40, {"OBJ": 5.}, self.cases)
        self.assertEqual(self.writer.best_update, 20)
        self.assertEqual(self.saved_weight(self.writer.best_path), 1.)
        self.assertFalse(Path(self.writer.best_path + ".tmp").exists())

    def test_no_cases_cannot_select_a_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "without validation cases"):
            self.writer.consider_validation(self.model, 20, {"OBJ": 1.}, [])
        self.assertFalse(Path(self.writer.best_path).exists())


if __name__ == "__main__":
    unittest.main()
