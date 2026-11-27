from argparse import Namespace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from model.hl_training_resume import TrainingResume, capture_rng, restore_rng


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def test_rotates_and_uses_previous_if_latest_is_corrupt(self):
        config = Namespace(hl_ppo_updates=300, hl_ppo_checkpoint_every=10)
        writer = TrainingResume(self.directory, "smoke", config)
        self.assertIsNone(writer.load_latest())
        first = writer.save(10, model={"parameter": torch.zeros(1)})
        second = writer.save(20, model={"parameter": torch.ones(1)})
        self.assertNotEqual(first, second)
        self.assertEqual(TrainingResume(self.directory, "smoke", config).load_latest()["update"], 20)
        Path(second).write_bytes(b"incomplete checkpoint")
        self.assertEqual(TrainingResume(self.directory, "smoke", config).load_latest()["update"], 10)
        Path(first).write_bytes(b"incomplete checkpoint")
        with self.assertRaisesRegex(RuntimeError, "refusing to start a new run"):
            TrainingResume(self.directory, "smoke", config).load_latest()

    def test_rejects_changed_budget_but_allows_checkpoint_controls(self):
        config = Namespace(hl_ppo_updates=300, hl_ppo_stop_after_update=10)
        TrainingResume(self.directory, "smoke", config).save(10)
        config.hl_ppo_stop_after_update = 0
        self.assertEqual(TrainingResume(self.directory, "smoke", config).load_latest()["update"], 10)
        config.hl_ppo_updates = 290
        with self.assertRaisesRegex(ValueError, "hl_ppo_updates"):
            TrainingResume(self.directory, "smoke", config).load_latest()

    def test_rng_round_trip_with_weights_only_checkpoint(self):
        rng = capture_rng()
        self.addCleanup(restore_rng, rng)
        writer = TrainingResume(self.directory, "smoke", Namespace())
        writer.save(10, rng=rng)
        expected = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng(writer.load_latest()["rng"])
        self.assertEqual((random.random(), np.random.rand()), expected[:2])
        self.assertTrue(torch.equal(torch.rand(4), expected[2]))
