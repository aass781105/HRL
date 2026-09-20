"""Integration smoke with the project's actual frozen lower PPO checkpoint."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "argv", [sys.argv[0]]):
    import hrl_orchestrator as h
from lower_schedule_validation import validate_schedule


class RealPPOIntegrationTests(unittest.TestCase):
    def test_three_methods_on_one_dynamic_stream(self):
        checkpoint = Path(__file__).resolve().parents[1] / "trained_weights/lower_level/referencePPO.pth"
        if not checkpoint.exists():
            self.skipTest("referencePPO.pth is not installed")
        rng = np.random.default_rng(921)
        all_jobs = []

        def make_job(jid, arrival):
            pt = rng.integers(2, 16, size=(3, 3)).astype(float)
            pt[rng.random(pt.shape) < 0.3] = 0
            for row in pt:
                if not np.any(row > 0):
                    row[0] = 4
            j = h.JobSpec(jid, [h.OperationSpec(time_row=row.tolist()) for row in pt],
                          {"t_arrive": arrival, "due_date": arrival + 17,
                           "op_offset": 0, "total_ops": 3})
            all_jobs.append(j)
            return j

        with patch.multiple(h.configs, scheduler_type="PPO", ll_ppo_model_path=str(checkpoint),
                            enable_gap_insertion=True, ll_rollout_k=2,
                            ll_eval_action_selection="greedy"):
            orch = h.GlobalTimelineOrchestrator(3, None)
            orch.buffer = [make_job(i * 7, 0) for i in range(5)]
            orch.event_release_and_reschedule(0, lower_method="ppo_reschedule")
            for index, mode in enumerate(("greedy_insertion", "ppo_append", "ppo_reschedule",
                                          "ppo_append", "greedy_insertion", "ppo_reschedule")):
                event_time = 2.75 + 2.5 * index
                before = copy.deepcopy(orch._last_full_rows)
                orch.buffer = [make_job(100 + index, event_time)]
                result = orch.event_release_and_reschedule(
                    event_time,
                    lower_method=mode,
                    select_buffer=(mode != "ppo_append"),
                )
                fixed_before = None
                if mode == "ppo_append" and orch.last_batch_manifest is not None:
                    fixed_before = orch.last_batch_manifest.get("append_floor_abs")
                validate_schedule(
                    orch._last_full_rows,
                    all_jobs,
                    3,
                    before,
                    event_time,
                    mode,
                    fixed_before=fixed_before,
                )
                self.assertEqual(len(orch._last_full_rows), 3 * len(all_jobs))
                self.assertEqual(result["lower_method"], mode)
                self.assertEqual(orch.buffer, [])
            due = {j.job_id: j.meta["due_date"] for j in all_jobs}
            kpi = orch.get_final_kpi_stats(due)
            self.assertTrue(np.isfinite(kpi["makespan"]))
            self.assertTrue(np.isfinite(kpi["tardiness"]))


if __name__ == "__main__":
    unittest.main()
