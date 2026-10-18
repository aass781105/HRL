"""Exercise real static environment conversion and dynamic plan commits."""
import copy
import math
import sys
import unittest
import greedy_insertion
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(sys, "argv", [sys.argv[0]]):
    import hrl_orchestrator as h
from lower_schedule_validation import validate_schedule
from model.hl_gate_state import (
    HL_GATE_STATE_DIM,
    calculate_hl_gate_state,
    compute_buffer_slack_stats,
    compute_wip_machine_tail_stats,
)


class MaskPolicy:
    def policy_only(self, **kwargs):
        valid = ~kwargs["dynamic_pair_mask"].flatten(1)
        return valid.float() / valid.sum(1, keepdim=True)


def job(jid, pts, due=40, arrival=0):
    return h.JobSpec(jid, [h.OperationSpec(time_row=row) for row in pts],
                     {"due_date": due, "t_arrive": arrival, "total_ops": len(pts)})


def row(jid, op, machine, start, end):
    return dict(job=jid, op=op, machine=machine, start=start, end=end, duration=end-start)


class DynamicLowerMethodsTests(unittest.TestCase):
    def setUp(self):
        self.config_patch = patch.multiple(
            h.configs,
            scheduler_type="SPT",
            ll_rollout_k=1,
            enable_gap_insertion=True,
            ll_eval_action_selection="greedy",
        )
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.orch = h.GlobalTimelineOrchestrator(2, None)
        self.orch.method = "PPO"
        self.orch._ppo = SimpleNamespace(policy=MaskPolicy())
        self.old = job(17, [[10, 0], [0, 5]])
        self.orch._last_jobs_snapshot = [self.old]
        self.orch._last_full_rows = [row(17, 0, 0, 0, 10), row(17, 1, 1, 20, 25)]
        self.new = job(91, [[0, 3], [4, 0]], due=9, arrival=5)
        self.orch.buffer = [self.new]

    def _check_relocation_dispatch(self, settings, expected):
        self.new.meta["total_proc_time"] = 7.0
        with patch.dict(vars(h.configs), settings):
            for name in ("greedy_relocation_candidates", "greedy_relocation_passes",
                         "greedy_relocation_seed", "greedy_relocation_continue_on_stagnation"):
                if name not in settings:
                    vars(h.configs).pop(name, None)
            with patch.object(greedy_insertion, "greedy_insert", wraps=greedy_insertion.greedy_insert) as insert:
                result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
            self.assertEqual(result["released_job_ids"], [91])
            self.assertEqual(insert.call_args.kwargs["relocation_candidates"], expected[0])
            self.assertEqual(insert.call_args.kwargs["relocation_passes"], expected[1])
            future = next(r for r in self.orch._last_full_rows if r["job"] == 17 and r["op"] == 1)
            self.assertEqual(future["start"], 10.0)
            validate_schedule(self.orch._last_full_rows, [self.old, self.new], 2,
                              [row(17, 0, 0, 0, 10), row(17, 1, 1, 20, 25)], 5)

    def test_legacy_training_zero_settings_disable_relocation(self):
        self._check_relocation_dispatch(
            dict(greedy_variant="greedy_swap", greedy_swap_candidates=0, greedy_swap_passes=0), (0, 0))

    def test_legacy_evaluation_50_settings_enable_relocation(self):
        self._check_relocation_dispatch(
            dict(greedy_variant="greedy_swap", greedy_swap_candidates=50, greedy_swap_passes=50), (50, 50))

    def test_explicit_relocation_settings_override_legacy_zero(self):
        self._check_relocation_dispatch(
            dict(greedy_variant="greedy_relocation", greedy_swap_candidates=0, greedy_swap_passes=0,
                 greedy_relocation_candidates=7, greedy_relocation_passes=2), (7, 2))

    def test_full_reschedule_running_prefix_and_absolute_due(self):
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        rows = self.orch._last_full_rows
        self.assertEqual(rows[0], row(17, 0, 0, 0, 10))
        self.assertEqual(rows[1]["start"], 10)
        manifest = self.orch.last_batch_manifest
        self.assertEqual(manifest["due_date_list"], [[35.0, 4.0]])
        self.assertEqual(manifest["true_due_date_list"], [[40.0, 9.0]])
        self.assertEqual(manifest["candidate_free_time_abs"], [10.0, 5.0])
        self.assertEqual(manifest["jobs"][0]["started_ops"], 1)
        self.assertEqual(result["lower_method"], "ppo_reschedule")
        self.assertEqual(len(rows), 4)

    def test_ppo_reschedule_preserves_prefix_after_makespan_anchor(self):
        before = copy.deepcopy(self.orch._last_full_rows)
        result = self.orch.event_release_and_reschedule(
            5,
            lower_method="ppo_reschedule",
            ppo_anchor_ratio=0.60,
            select_buffer=False,
        )

        anchor = self.orch.last_batch_manifest["ppo_reschedule_floor_abs"]
        self.assertAlmostEqual(anchor, 15.0)
        rows_by_key = {(r["job"], r["op"]): r for r in self.orch._last_full_rows}
        for old_row in before:
            if old_row["start"] < anchor:
                self.assertEqual(rows_by_key[(old_row["job"], old_row["op"])], old_row)
        self.assertEqual(result["lower_method"], "ppo_reschedule")
        self.assertTrue(self.orch.last_batch_manifest["ppo_partial_reschedule"])
        self.assertEqual(self.orch.last_batch_manifest["ppo_fixed_prefix_row_count"], 1)

    def test_legacy_release_keeps_legacy_result_shape(self):
        self.orch.method = "SPT"
        self.orch._ppo = None
        with patch.object(h.configs, "scheduler_type", "SPT"):
            result = self.orch.event_release_and_reschedule(5)
        self.assertNotIn("lower_method", result)
        self.assertEqual(self.orch.buffer, [])
        self.assertEqual(len(self.orch._last_full_rows), 4)

    def test_removed_append_is_rejected_without_mutating_schedule(self):
        before = copy.deepcopy(self.orch._last_full_rows)
        with self.assertRaisesRegex(ValueError, "Unknown lower scheduling method"):
            self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(self.orch._last_full_rows, before)
        self.assertEqual(self.orch.t, 0)
        self.assertEqual(self.orch._release_count, 0)
        self.assertEqual(self.orch.buffer, [self.new])

    def test_wip_job_and_operation_stats_use_distinct_scopes(self):
        unstarted = job(21, [[3, 0], [0, 4]], due=40)
        started = job(22, [[2, 0], [0, 3]], due=40)
        no_rows = job(23, [[1, 0]], due=40)
        buffered = job(24, [[1, 0]], due=40, arrival=10)
        unstarted.operations[0].avg_proc_time = 3.0
        unstarted.operations[1].avg_proc_time = 4.0
        self.orch._last_jobs_snapshot = [unstarted, started, no_rows]
        self.orch._last_full_rows = [
            row(21, 0, 0, 12, 15),
            row(21, 1, 1, 15, 19),
            row(22, 0, 0, 5, 7),
            row(22, 1, 1, 12, 15),
        ]
        self.orch.buffer = [buffered]

        stats = self.orch.get_wip_job_stats(10)

        self.assertEqual(stats["wip_job_count"], 2)
        self.assertAlmostEqual(stats["wip_total_remaining_work"], 10.0)
        self.assertEqual(stats["wip_op_count"], 3)
        self.assertEqual(stats["wip_job_tardy_ratio"], 0.0)
        self.assertAlmostEqual(stats["wip_job_min_slack"], 23.0)

        state = calculate_hl_gate_state(
            buffer_size=0,
            machine_free_time=[0.0, 0.0],
            t_now=10.0,
            n_machines=2,
            obs_buffer_cap=0,
            time_scale=1.0,
            weighted_idle=0.0,
            unweighted_idle=0.0,
            wip_job_stats=stats,
            wip_op_count=stats["wip_op_count"],
        )
        self.assertEqual(HL_GATE_STATE_DIM, 36)
        self.assertEqual(len(state), HL_GATE_STATE_DIM)
        self.assertAlmostEqual(float(state[16]), 10.0)
        self.assertAlmostEqual(float(state[17]), math.log1p(3.0))

    def test_wip_average_machine_tail_drives_buffer_slack_features(self):
        buffered = job(24, [[1, 0]], due=30)
        buffered.meta["total_proc_time"] = 10.0
        due_dates = {buffered.job_id: 30.0}
        current = compute_buffer_slack_stats([buffered], due_dates, 10.0)
        wip_tail = compute_wip_machine_tail_stats([20.0, 30.0], 10.0, 2)
        tail = compute_buffer_slack_stats(
            [buffered],
            due_dates,
            wip_tail["avg_machine_last_completion_time"],
        )
        buffer_stats = {
            "buffer_neg_slack_ratio": current["negative_slack_ratio"],
            "min_slack": current["min_slack"],
            "avg_slack": current["avg_slack"],
            "slack_std": current["slack_std"],
            "slack_q25": current["slack_q25"],
            "neg_slack_sum": current["negative_slack_sum"],
            "total_work": current["total_work"],
            "buffer_wip_tail_negative_slack_ratio": tail["negative_slack_ratio"],
            "buffer_wip_tail_min_slack": tail["min_slack"],
            "buffer_wip_tail_avg_slack": tail["avg_slack"],
            "buffer_wip_tail_slack_std": tail["slack_std"],
            "buffer_wip_tail_slack_q25": tail["slack_q25"],
            "buffer_wip_tail_negative_slack_sum": tail["negative_slack_sum"],
        }
        state = calculate_hl_gate_state(
            buffer_size=1,
            machine_free_time=[20.0, 30.0],
            t_now=10.0,
            n_machines=2,
            obs_buffer_cap=0,
            time_scale=1.0,
            weighted_idle=0.0,
            unweighted_idle=0.0,
            buffer_stats=buffer_stats,
            wip_machine_tail_stats=wip_tail,
        )

        self.assertAlmostEqual(wip_tail["avg_machine_last_completion_time"], 25.0)
        self.assertAlmostEqual(wip_tail["avg_machine_tail_gap"], 15.0)
        self.assertAlmostEqual(float(state[28]), 1.0)
        self.assertAlmostEqual(float(state[29]), -5.0)
        self.assertAlmostEqual(float(state[30]), -5.0)
        self.assertAlmostEqual(float(state[31]), 0.0)
        self.assertAlmostEqual(float(state[32]), -5.0)
        self.assertAlmostEqual(float(state[33]), 5.0)
        self.assertAlmostEqual(float(state[34]), 25.0)
        self.assertAlmostEqual(float(state[35]), 15.0)

    def test_exact_cut_op_is_rescheduled_without_self_wait(self):
        self.orch._last_full_rows[1] = row(17, 1, 1, 10, 15)
        self.orch.buffer = []
        self.orch.event_release_and_reschedule(10, lower_method="ppo_reschedule")
        self.assertEqual(self.orch._last_full_rows[1]["start"], 10)

    def test_multiple_rollouts_and_repeated_switching(self):
        for index, method in enumerate(("ppo_reschedule", "greedy_insertion", "ppo_reschedule")):
            with patch.object(h.configs, "ll_rollout_k", 2):
                self.orch.event_release_and_reschedule(
                    5 + index,
                    lower_method=method,
                )
            self.assertEqual(len(self.orch.buffer), 0)
            validate_schedule(self.orch._last_full_rows,
                              [self.old, self.new] + list(getattr(self, "extra", [])), 2,
                              self.orch._last_full_rows, 5 + index)
            if index < 2:
                extra = job(100 + index, [[2, 3]], due=10, arrival=6 + index)
                self.extra = list(getattr(self, "extra", [])) + [extra]
                self.orch.buffer.append(extra)
        self.assertEqual(len(self.orch._last_full_rows), 6)
        keys = [(r["job"], r["op"]) for r in self.orch._global_rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_invalid_solver_output_rolls_back_buffer_and_history(self):
        before = copy.deepcopy(self.orch._last_full_rows)
        with patch.object(self.orch, "solve_current_batch_static", return_value=([], 0)):
            with self.assertRaisesRegex(ValueError, "Missing operation"):
                self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(self.orch.t, 0)
        self.assertEqual(self.orch._release_count, 0)
        self.assertEqual(self.orch._last_full_rows, before)
        self.assertEqual(len(self.orch.buffer), 1)
        self.assertEqual(self.orch._global_rows, [])

    def test_duplicate_job_id_rejected_before_mutation(self):
        self.orch.buffer = [self.old]
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(self.orch.t, 0)

    def test_empty_buffer_partial_ppo_noop_and_completed_pruning(self):
        self.orch.buffer = []
        before = copy.deepcopy(self.orch._last_full_rows)
        result = self.orch.event_release_and_reschedule(
            30, lower_method="ppo_reschedule", ppo_anchor_ratio=0.6)
        self.assertEqual(result["event"], "tick")
        self.assertEqual(self.orch._last_full_rows, before)
        self.assertEqual(self.orch._last_jobs_snapshot, [])

    def test_machine_times_mapping_supported(self):
        self.orch.buffer = [h.JobSpec(99, [h.OperationSpec(machine_times={1: 2})],
                                     {"due_date": 12, "t_arrive": 5})]
        self.orch.event_release_and_reschedule(
            5, lower_method="ppo_reschedule", select_buffer=False)
        self.assertEqual(self.orch.last_batch_rows[0]["machine"], 1)


if __name__ == "__main__":
    unittest.main()
