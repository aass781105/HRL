from types import SimpleNamespace
import unittest

import numpy as np

from scripts import run_state44_handoff as handoff
from model.hl_gate_state import calculate_hl_gate_state, get_hl_is_last_step_index, get_hl_manual_state_dim
from audit_state44_greedy_recovery import candidates_for_trace, decision_for, material_reduction


def event(index, **changes):
    return dict({"Event": str(index), "Action": "HOLD", "WIP_Greedy_TD_Delta": "",
                 "Terminal": "False", "PPO_Allowed": "True", "Greedy_Allowed": "False",
                 "Actor_Decision": "True", "Due_Event_IDs": "", "Releases": "0"}, **changes)


class GreedyRecoveryTests(unittest.TestCase):
    def test_a_single_verified_three_percent_miss_is_sufficient(self):
        self.assertTrue(material_reduction(1000.0, 970.0))
        self.assertFalse(material_reduction(1000.0, 970.01))
        row = dict(Scenario="baseline", Material_Missed_PPO=True, Material_Unnecessary_PPO=False)
        self.assertEqual(decision_for([row], ["unrelated replay failure"])[0], "state45")
        row["Material_Missed_PPO"] = False
        self.assertEqual(decision_for([row], [])[0], "review")

    def test_no_misses_clear_when_coverage_is_adequate_but_errors_block(self):
        rows = [dict(Scenario=scenario, Material_Missed_PPO=False, Material_Unnecessary_PPO=False)
                for scenario in handoff.SCENARIOS]
        self.assertEqual(decision_for(rows, [])[0], "clear")
        self.assertEqual(decision_for(rows, ["replay diverged"])[0], "review")
        rows[0]["Material_Unnecessary_PPO"] = True
        self.assertEqual(decision_for(rows, [])[0], "review")

    def test_first_available_ppo_opportunity_and_isolating_later_due_change(self):
        trace = [event(1, Action="Greedy", WIP_Greedy_TD_Delta="102", Releases="1"),
                 event(2, PPO_Allowed="False"), event(3),
                 event(4, Action="Greedy", WIP_Greedy_TD_Delta="400", Releases="1"),
                 event(5, Due_Event_IDs="10"), event(6)]
        count, candidates = candidates_for_trace("urgent", 1, trace)
        self.assertEqual(count, 2)
        self.assertEqual([(p.greedy_event, p.target_event) for p in candidates], [(1, 3)])


class State45Tests(unittest.TestCase):
    def test_gap_uses_untransformed_wip_td_and_preserves_all_prior_features(self):
        config = SimpleNamespace(hl_use_due_date_memory_state=True, hl_use_due_date_greedy_candidate_state=True,
                                 hl_use_wip_optimistic_negative_slack_state=True, hl_use_wip_td_gap_state=False)
        common = dict(buffer_size=0, machine_free_time=np.array([0.0]), t_now=0.0, n_machines=1,
                      obs_buffer_cap=1, time_scale=100.0, weighted_idle=0.0, unweighted_idle=0.0,
                      is_last_step=True, due_date_memory_state=(0,) * 6,
                      due_date_greedy_candidate_state=(0,) * 3,
                      wip_optimistic_negative_slack_sum=100.0,
                      wip_job_stats=dict(wip_job_planned_td=1000.0, wip_total_remaining_work=1.0))
        original = calculate_hl_gate_state(**common)
        self.assertEqual(original.shape, (get_hl_manual_state_dim(config),))
        config.hl_use_wip_td_gap_state = True
        upgraded = calculate_hl_gate_state(**common, include_wip_td_gap=True)
        self.assertEqual(get_hl_manual_state_dim(config), 45)
        self.assertEqual(upgraded.shape, (45,))
        self.assertEqual(upgraded[15], 9.0)
        self.assertEqual(upgraded[get_hl_is_last_step_index(config)], 1.0)
        np.testing.assert_array_equal(np.delete(upgraded, 15), original)
