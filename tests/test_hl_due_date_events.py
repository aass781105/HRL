import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from due_date_events import DueDateChangeSettings, DueDateEvent, DueDateStateMemory, apply_due_date_event
from hl_env_scenarios import scenario_config

with patch.object(sys, "argv", [sys.argv[0]]):
    import hl_gate_env as gate
    from dynamic_job_stream import sample_initial_jobs


class DueDateEventsTests(unittest.TestCase):
    def test_settings_plan_and_validation(self):
        config = SimpleNamespace(
            hl_due_date_change_count=40, hl_due_date_advance_count=20, hl_due_date_delay_count=20,
            hl_due_date_change_percentages=[30, 50, 70],
        )
        settings = DueDateChangeSettings.from_config(config)
        plan = list(settings.draw_plan(1, 10.0, 100.0))
        self.assertEqual(plan, list(settings.draw_plan(1, 10.0, 100.0)))
        self.assertEqual(len(plan), 40)
        self.assertEqual(sum(event.sign < 0 for event in plan), 20)
        self.assertTrue(all(10 < e.time < 100 and e.fraction in (0.3, 0.5, 0.7) for e in plan))
        self.assertEqual([e.time for e in plan], sorted(e.time for e in plan))
        config.hl_due_date_delay_count = 19
        with self.assertRaises(ValueError):
            DueDateChangeSettings.from_config(config)
        config.hl_due_date_delay_count = 20
        config.hl_due_date_change_percentages = [100]
        with self.assertRaises(ValueError):
            DueDateChangeSettings.from_config(config)

    def test_normal_due_override_is_opt_in(self):
        c = SimpleNamespace(hl_due_date_k_normal_low=6, hl_due_date_k_normal_high=10)
        for scenario in ("baseline", "urgent", "burst_cluster"):
            legacy = scenario_config(c, scenario)
            with patch.dict(vars(c), {"hl_use_yaml_normal_due_range": True}):
                enabled = scenario_config(c, scenario)
            self.assertEqual((legacy.hl_due_date_k_normal_low, legacy.hl_due_date_k_normal_high), (8, 12))
            self.assertEqual((enabled.hl_due_date_k_normal_low, enabled.hl_due_date_k_normal_high), (6, 10))
            self.assertEqual(enabled.hl_due_date_urgent_prob, legacy.hl_due_date_urgent_prob)

    def test_experiment_yaml_applies_to_initial_and_arriving_normal_jobs(self):
        folder = Path(__file__).resolve().parents[1] / "yaml_config"
        for low, high, state_dim in ((8, 12, 40), (6, 10, 44)):
            data = yaml.safe_load((folder / f"HLPPO_DueChange_{low}to{high}.yml").read_text(encoding="utf-8"))
            config = SimpleNamespace(**{**vars(gate.configs), **data})
            self.assertEqual(gate.get_hl_gate_state_dim(config), state_dim)
            self.assertTrue(config.hl_ppo_name.endswith(f"_State{state_dim}"))
            settings = DueDateChangeSettings.from_config(config)
            self.assertEqual((settings.count, settings.advances, settings.delays), (40, 20, 20))
            for scenario in ("baseline", "urgent", "burst_cluster"):
                cfg = scenario_config(config, scenario)
                rng = np.random.default_rng(22)
                initial = sample_initial_jobs(cfg, rng=rng)
                gen = gate.EventBurstGenerator(
                    gate.SD2_instance_generator, cfg, cfg.n_m, cfg.interarrival_mean,
                    gate.make_burst_sampler(cfg), rng,
                )
                for job in initial:
                    if not job.meta["is_urgent"]:
                        self.assertTrue(low <= job.meta["due_date_k"] <= high)
                seen_normal = False
                for i in range(40):
                    arrivals = gen.generate_burst(100.0 + i)
                    scale = 1.0 + (len(arrivals) - 1) / 4.0 if scenario == "burst_cluster" else 1.0
                    for job in arrivals:
                        if not job.meta["is_urgent"]:
                            seen_normal = True
                            self.assertTrue(low <= job.meta["due_date_k"] / scale <= high)
                self.assertTrue(seen_normal)

    def test_only_eligible_jobs_are_changed(self):
        def job(jid, due):
            return SimpleNamespace(job_id=jid, meta={"due_date": due})

        initial = job(0, 70.0)
        buffer_job = job(21, 90.0)
        completed = job(1, 100.0)
        overdue = job(22, 30.0)
        exact = job(23, 30.0)
        orch = SimpleNamespace(
            _last_full_rows=[dict(job=0, end=80.0), dict(job=1, end=30.0), dict(job=23, end=100.0)],
            _last_jobs_snapshot=[initial, completed, exact],
            buffer=[buffer_job, overdue],
        )
        dates = {j.job_id: j.meta["due_date"] for j in (initial, buffer_job, completed, overdue, exact)}
        rng = np.random.default_rng(1)
        changed = set()
        records = [apply_due_date_event(DueDateEvent(i, 30.0, -1, 0.5), orch, dates, changed, rng)
                   for i in (1, 2, 3)]
        by_id = {record["job_id"]: record for record in records}
        self.assertEqual(changed, {0, 21})
        self.assertEqual(by_id[0]["td_change"], 20)
        self.assertEqual(by_id[21]["td_change"], 0)
        self.assertFalse(by_id[None]["applied"])
        self.assertEqual(initial.meta["due_date"], 50)
        self.assertEqual(buffer_job.meta["due_date"], 60)

    def test_same_time_arrival_and_change_is_one_decision(self):
        env = gate.HLGateEnv(n_machines=1, event_horizon=3, decision_interval_override=2)
        new_job = SimpleNamespace(job_id=10, meta={"due_date": 90.0})
        env.arrival_history = SimpleNamespace(record=lambda *args: None)
        env.orch = SimpleNamespace(
            buffer=[], _last_full_rows=[], _last_jobs_snapshot=[],
            tick_without_release=lambda _: None,
        )
        env._future_arrivals = deque([(30.0, [new_job], 90.0)])
        env._due_events = deque([DueDateEvent(1, 30.0, -1, 0.5)])
        env._due_job_rng = np.random.default_rng(1)
        env._changed_job_ids = set()
        env._advance_mixed_timeline()
        self.assertTrue(env._pending_arrival)
        self.assertEqual(env.events_done, 0)
        self.assertEqual(env.all_job_due_dates[10], 60.0)
        self.assertTrue(env._mixed_event_requires_decision())
        with patch.object(env, "_single_arrival_step") as step:
            env._execute_mixed_event(0)
        step.assert_called_once_with(0, is_mixed=True, is_arrival=True,
                                     due_changes=env._pending_due_changes)

    def test_td_shock_is_charged_once_and_pure_ppo_is_allowed(self):
        with patch.dict(vars(gate.configs), dict(
            hl_action_mode="lower_methods", hl_td_credit_mode="step_only",
            hl_td_signal_source="agent_only", hl_td_reward_coef=1.0,
            hl_due_date_change_count=1, hl_due_date_advance_count=1,
            hl_due_date_delay_count=0, hl_stability_reward_coef=0.0,
            hl_mk_reward_coef=0.0, hl_buffer_penalty_coef=0.0,
        )):
            for action, expected in ((gate.HOLD_ACTION, -20.0), (1, 0.0)):
                with self.subTest(action=action):
                    env = gate.HLGateEnv(n_machines=1, event_horizon=3)
                    env.time_scale = 1.0
                    env.t_now = 30.0
                    env.events_done = 1
                    env._last_release_td = 10.0
                    env._pending_arrival = False
                    env._changed_job_ids = {0}
                    env.orch = SimpleNamespace(
                        buffer=[], _last_full_rows=[dict(start=40.0, end=80.0)],
                        greedy_buffer_candidates=lambda _: [],
                        tick_without_release=lambda _: None,
                        machine_free_time=np.array([80.0]),
                        get_total_tardiness_estimate=lambda _: 30.0,
                    )
                    env._pending_due_changes = [dict(td_change=20.0)]
                    metrics = dict(abs_start_time_deviation=0, pair_flip_count=0,
                                   machine_change_count=0, common_operation_count=0)
                    with patch.object(gate, "compute_dynamic_stability_counts", return_value=metrics), \
                            patch.object(gate, "compute_release_stability_cost", return_value=0):
                        def replan(*args, **kwargs):
                            env.orch.get_total_tardiness_estimate = lambda _: 10.0
                            return dict(released_job_ids=[], operations_count=1)

                        with patch.object(gate, "release_with_lower_method", side_effect=replan):
                            _, first, terminated = env._execute_mixed_event(action)
                            self.assertFalse(terminated)
                            self.assertEqual(env.events_done, 1)
                            self.assertEqual(first["reward_td_penalty"], expected)
                            if action == 1:
                                self.assertTrue(env._pending_due_changes[0]["pure_reschedule"])
                            else:
                                env._pending_arrival = True
                                env._pending_due_changes = []
                                _, second, _ = env._execute_mixed_event(1)
                                self.assertEqual(second["reward_td_penalty"], 20.0)


class DueDateStateMemoryTests(unittest.TestCase):
    def setUp(self):
        self.a = self.job(1, 65, 20, 30)
        self.b = self.job(2, 100, 25, 15)
        self.orch = SimpleNamespace(
            buffer=[self.b], _last_jobs_snapshot=[self.a],
            _last_full_rows=[
                dict(job=1, op=0, start=5.0, end=35.0),
                dict(job=1, op=1, start=40.0, end=85.0),
            ],
            machine_free_time=np.array([65.0, 120.0]),
        )
        self.memory = DueDateStateMemory()

    @staticmethod
    def job(job_id, due, *work):
        return SimpleNamespace(
            job_id=job_id, meta=dict(due_date=due),
            operations=[SimpleNamespace(avg_proc_time=w) for w in work],
        )

    def record(self, job, shift, td_change):
        due = job.meta["due_date"]
        self.memory.record_change(dict(
            applied=True, job_id=job.job_id, new_due=due, old_due=due - shift,
            td_change=td_change,
        ))

    def test_buffer_uses_live_tail_and_signed_change(self):
        self.record(self.a, -20, 20)
        self.record(self.b, 25, -15)
        self.assertEqual(self.memory.features(self.orch, 40), (20, 1, -5, 2, 40, 25))
        self.assertEqual(self.memory.features(self.orch, 70), (0, 1, -10, 2, 40, 25))

    def test_scheduled_active_operation_is_not_reorderable(self):
        self.record(self.a, -20, 20)
        self.assertEqual(self.memory.features(self.orch, 40), (20, -1, -20, 1, 30, -20))
        self.assertEqual(self.memory.features(self.orch, 41), (0, -1, -20, 0, 0, -20))
        self.assertEqual(self.memory.pending_job_ids(), (1,))

    def test_completion_removes_only_that_job(self):
        self.record(self.a, -20, 20)
        self.record(self.b, 25, -15)
        self.memory.forget_completed(self.orch, 84)
        self.assertEqual(self.memory.features(self.orch, 84)[0], 0)
        self.assertEqual(self.memory.pending_job_ids(), (2, 1))
        self.memory.forget_completed(self.orch, 85)
        self.assertEqual(self.memory.features(self.orch, 85), (0, 1, -25, 2, 40, 25))
        self.assertEqual(self.memory.pending_job_ids(), (2,))

    def test_greedy_clears_only_handled_job_even_if_still_late(self):
        self.record(self.a, -20, 20)
        self.record(self.b, -25, 0)
        self.memory.on_dispatch("greedy_insertion", dict(operations_count=0, released_job_ids=[2]))
        self.assertEqual(self.memory.features(self.orch, 45)[1], 1)
        self.memory.on_dispatch("greedy_insertion", dict(operations_count=1, released_job_ids=[99]))
        self.assertEqual(self.memory.features(self.orch, 45)[1], 1)
        self.orch.buffer.clear()
        self.orch._last_jobs_snapshot.append(self.b)
        self.orch._last_full_rows.extend([
            dict(job=2, op=0, start=39.0, end=70.0), dict(job=2, op=1, start=100.0, end=115.0),
        ])
        self.memory.on_dispatch("greedy_insertion", dict(operations_count=2, released_job_ids=[2]))
        self.assertEqual(self.memory.features(self.orch, 39), (20, 0, 0, 0, 0, 0))
        self.assertEqual(self.memory.pending_job_ids(), (1,))
        self.memory.on_dispatch("greedy_insertion", dict(operations_count=1, repaired_job_ids=[1]))
        self.assertEqual(self.memory.pending_job_ids(), ())
        self.assertEqual(self.b.meta["due_date"], 100)

    def test_ppo_noop_keeps_memory_and_completed_replan_clears_it(self):
        self.record(self.a, -20, 20)
        self.record(self.b, 25, -15)
        self.memory.on_dispatch("ppo_reschedule", dict(operations_count=0))
        self.assertEqual(self.memory.features(self.orch, 40)[0], 20)
        self.memory.on_dispatch("ppo_reschedule", dict(operations_count=2))
        self.assertEqual(self.memory.features(self.orch, 45), (0, 0, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
