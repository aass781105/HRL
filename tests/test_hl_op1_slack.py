"""Historical read-only OP1 diagnostics and replacement state compatibility."""

import json
from pathlib import Path
import pickle
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "argv", [sys.argv[0]]):
    import torch
    import greedy_insertion as greedy
    from hrl_orchestrator import GlobalTimelineOrchestrator
    from model.hl_gate_state import calculate_hl_gate_state

from tests.test_greedy_insertion import job


class CandidateOP1SlackTests(unittest.TestCase):
    def make_orch(self):
        orch = object.__new__(GlobalTimelineOrchestrator)
        orch.M, orch.t = 1, 1.
        orch.machine_free_time = np.array([7.])
        orch._last_jobs_snapshot = [job(1, [{0: 5}], due=100), job(2, [{0: 2}], due=100)]
        orch._last_full_rows = [dict(job=1, op=0, machine=0, start=0., end=5.),
                                dict(job=2, op=0, machine=0, start=5., end=7.)]
        orch.buffer = [job(9, [{0: 3}, {0: 1}], due_date=4, total_proc_time=4)]
        orch._release_count = 2
        return orch

    def test_probes_queue_insertion_without_requiring_idle(self):
        orch = self.make_orch()
        with patch.object(greedy, "_prepare_incremental_evaluator", wraps=greedy._prepare_incremental_evaluator) as prepare, \
             patch.object(greedy, "_greedy_relocation_search", side_effect=AssertionError("No relocation")):
            margin = orch.get_candidate_op1_slack(1.)
        self.assertEqual(prepare.call_count, 1)
        # OP1 starts after the locked operation at 5, pushing the old next OP.
        self.assertEqual(margin, 4. - 5. - 4.)
        self.assertEqual(orch._last_full_rows[1]["start"], 5.)

    def test_no_orchestrator_or_global_rng_side_effects(self):
        orch = self.make_orch()
        before = pickle.dumps(vars(orch))
        py_rng, np_rng, torch_rng = random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone()
        first = orch.get_candidate_op1_slack(1.)
        self.assertEqual(first, orch.get_candidate_op1_slack(1.))
        self.assertEqual(before, pickle.dumps(vars(orch)))
        self.assertEqual(py_rng, random.getstate())
        self.assertEqual(np_rng, pickle.dumps(np.random.get_state()))
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))

    def test_minimum_ordinary_slack_and_stable_tie_selection(self):
        orch = self.make_orch()
        orch.buffer = [job(10, [{0: 1}], due_date=100, total_proc_time=1),
                       job(9, [{0: 3}], due_date=10, total_proc_time=3),
                       job(8, [{0: 3}], due_date=10, total_proc_time=3)]
        with patch.object(greedy, "greedy_op1_start", return_value=5.) as probe:
            self.assertEqual(orch.get_candidate_op1_slack(1.), 2.)
        self.assertEqual(probe.call_args.args[2].job_id, 9)

    def test_empty_buffer_has_zero_and_does_not_probe(self):
        orch = self.make_orch()
        orch.buffer = []
        with patch.object(greedy, "greedy_op1_start", side_effect=AssertionError("No work")):
            self.assertEqual(orch.get_candidate_op1_slack(), 0.)

    def test_history_rows_are_not_passed_as_active_backbone(self):
        orch = self.make_orch()
        orch._last_full_rows.append(dict(job=99, op=0, machine=0, start=-3., end=-1.))
        self.assertEqual(orch.get_candidate_op1_slack(1.), -5.)

    def test_pending_operations_are_retained_and_probe_matches_old_analysis(self):
        from analysis.check_op1_slack_signal import op1_probe
        orch = self.make_orch()
        candidate = job(9, [{0: 2}, {0: 4}, {0: 1}], due=10)
        expected, _ = op1_probe(orch._last_full_rows, orch._last_jobs_snapshot, candidate, 1., 1)
        self.assertEqual(greedy.greedy_op1_start(orch._last_full_rows, orch._last_jobs_snapshot,
                                               candidate, 1., 1), expected)
        self.assertEqual(len(candidate.operations), 3)
        with self.assertRaises(ValueError):
            greedy.greedy_op1_start([], [], job(9, []), 0., 1)
        with self.assertRaises(RuntimeError):
            greedy.greedy_op1_start([], [], job(9, [{0: 0}]), 0., 1)

    def test_scaling_and_existing_coordinates_unchanged(self):
        kwargs = dict(buffer_size=0, machine_free_time=[0.], t_now=1., n_machines=1,
                      obs_buffer_cap=0, time_scale=5., weighted_idle=0., unweighted_idle=0.)
        before = calculate_hl_gate_state(**kwargs)
        after = calculate_hl_gate_state(**kwargs, buffer_tail_slack_stats={
            "negative_slack_count": 2, "negative_slack_sum": 25.})
        self.assertEqual(after.shape, (34,))
        np.testing.assert_array_equal(before[:32], after[:32])
        np.testing.assert_allclose(after[32:], [np.log1p(2), 5.], atol=1e-6)

    def test_saved_six_events_match_the_validated_signal(self):
        from analysis.check_op1_slack_signal import restore_job, work_estimate
        root = Path(__file__).resolve().parents[1] / "analysis_results/s32_cf2_20261019/boundaries"
        if not root.exists():
            self.skipTest("Local diagnostic snapshots are not part of the portable test fixture")
        expected = {"b3e85": -631.7633017784517, "u2e63": -1024.3638027679453,
                    "u4e138": -725.0036823836114, "m1e140": 122.05599795694312,
                    "m2e144": -1075.2111086389145, "m3e133": 455.5335667321114}
        for case, margin in expected.items():
            with self.subTest(case=case):
                boundary = json.loads((root / f"{case}_Greedy.json").read_text())
                state = boundary["Before"]["Snapshot"]
                jid = boundary["After"]["Released_IDs"][0]
                candidate = next(j for j in state["buffer"] if j["id"] == jid)
                old_jobs = [restore_job(j) for j in state["scheduled_jobs"]]
                ids = {j.job_id for j in old_jobs}
                rows = [r for r in state["last_rows"] if int(r["job"]) in ids]
                start = greedy.greedy_op1_start(rows, old_jobs, restore_job(candidate), state["time"], len(state["mft"]))
                actual = candidate["meta"]["due_date"] - start - work_estimate(candidate)
                self.assertAlmostEqual(actual, margin, places=6)


if __name__ == "__main__":
    unittest.main()
