import numpy as np
import numpy.ma as ma
import copy
import sys
import time
from dataclasses import dataclass
import torch
from params import configs


def _sync_cuda_for_profile():
    if torch.cuda.is_available() and bool(getattr(configs, "profile_cuda_sync", True)):
        torch.cuda.synchronize()

@dataclass
class EnvState:
    """
        state definition
    """
    fea_j_tensor: torch.Tensor = None
    op_mask_tensor: torch.Tensor = None
    fea_m_tensor: torch.Tensor = None
    mch_mask_tensor: torch.Tensor = None
    dynamic_pair_mask_tensor: torch.Tensor = None
    comp_idx_tensor: torch.Tensor = None
    candidate_tensor: torch.Tensor = None
    fea_pairs_tensor: torch.Tensor = None
    fea_glo_tensor: torch.Tensor = None # [NEW]

    device = torch.device(configs.device)
    initialized: bool = False

    def _init_buffers(self, sz_b, N, M, J, op_fea_dim, mch_fea_dim, pair_fea_dim):
        dev = self.device
        self.fea_j_tensor = torch.zeros((sz_b, N, op_fea_dim), device=dev)
        self.op_mask_tensor = torch.zeros((sz_b, N, 3), device=dev)
        self.fea_m_tensor = torch.zeros((sz_b, M, mch_fea_dim), device=dev)
        self.mch_mask_tensor = torch.zeros((sz_b, M, M), device=dev)
        self.dynamic_pair_mask_tensor = torch.zeros((sz_b, J, M), device=dev, dtype=torch.bool)
        self.comp_idx_tensor = torch.zeros((sz_b, M, M, J), device=dev)
        self.candidate_tensor = torch.zeros((sz_b, J), device=dev, dtype=torch.long)
        self.fea_pairs_tensor = torch.zeros((sz_b, J, M, pair_fea_dim), device=dev)
        self.fea_glo_tensor = torch.zeros((sz_b, 64), device=dev)
        self.initialized = True

    def update(self, fea_j, op_mask, fea_m, mch_mask, dynamic_pair_mask,
               comp_idx, candidate, fea_pairs, fea_glo=None, mode="train"):
        if not self.initialized:
            sz_b, N, op_fea_dim = fea_j.shape
            M = fea_m.shape[1]
            mch_fea_dim = fea_m.shape[2]
            J = candidate.shape[1]
            pair_fea_dim = fea_pairs.shape[3]
            self._init_buffers(sz_b, N, M, J, op_fea_dim, mch_fea_dim, pair_fea_dim)

        self.fea_j_tensor.copy_(torch.from_numpy(fea_j))
        self.fea_m_tensor.copy_(torch.from_numpy(fea_m))
        self.candidate_tensor.copy_(torch.from_numpy(candidate))
        self.dynamic_pair_mask_tensor.copy_(torch.from_numpy(dynamic_pair_mask).bool())
        self.fea_pairs_tensor.copy_(torch.from_numpy(fea_pairs))
        if mode != "infer":
            self.op_mask_tensor.copy_(torch.from_numpy(op_mask.astype(float)))
            self.mch_mask_tensor.copy_(torch.from_numpy(mch_mask.astype(float)))
            self.comp_idx_tensor.copy_(torch.from_numpy(comp_idx.astype(float)))
        if fea_glo is not None: self.fea_glo_tensor.copy_(torch.from_numpy(fea_glo))

    def print_shape(self):
        print(self.fea_j_tensor.shape)
        print(self.op_mask_tensor.shape)
        print(self.candidate_tensor.shape)
        print(self.fea_m_tensor.shape)
        print(self.mch_mask_tensor.shape)
        print(self.comp_idx_tensor.shape)
        print(self.dynamic_pair_mask_tensor.shape)
        print(self.fea_pairs_tensor.shape)


class LLFJSPEnv:
    """
        A batch of FJSP environments that may have various number of operations per instance.
        Padding is applied up to max_number_of_ops within the batch, and dummy nodes are masked out.
    """

    def __init__(self, n_j, n_m, stability_enabled=None):
        self.number_of_jobs = n_j
        self.number_of_machines = n_m
        self.old_state = EnvState()

        if stability_enabled is None:
            stability_enabled = getattr(configs, "ll_stability_enable", False)
        self.stability_enabled = bool(stability_enabled)

        # Stability metadata is exposed at pair level, not as extra operation
        # features. This keeps the operation encoder input identical to legacy.
        self.op_fea_dim = 20
        self.mch_fea_dim = 9
        self.pair_fea_dim = 13 if self.stability_enabled else 8

        self.stability_ref_mask = None
        self.stability_is_new_job = None
        self.stability_old_machine = None
        self.stability_old_rank = None
        self.stability_old_rank_norm = None

    def _scale_true_time(self, x):
        return np.asarray(x, dtype=np.float64) / max(float(self.pt_scale), 1e-6)

    def _signed_log1p_scaled(self, x):
        scaled = self._scale_true_time(x)
        return np.sign(scaled) * np.log1p(np.abs(scaled))

    def _log1p_scaled(self, x):
        scaled = self._scale_true_time(np.maximum(x, 0.0))
        return np.log1p(scaled)

    @staticmethod
    def _find_earliest_gap(intervals, earliest_start, duration):
        """Return the earliest start >= earliest_start that fits duration in sorted busy intervals."""
        t = float(earliest_start)
        dur = max(float(duration), 0.0)
        for s, e in sorted(intervals, key=lambda x: (float(x[0]), float(x[1]))):
            s = float(s)
            e = float(e)
            if e <= t + 1e-12:
                continue
            if t + dur <= s + 1e-12:
                return t
            if t < e:
                t = e
        return t

    @staticmethod
    def _insert_interval(intervals, start, end):
        intervals.append((float(start), float(end)))
        intervals.sort(key=lambda x: (float(x[0]), float(x[1])))

    def _init_machine_calendars(self):
        self.machine_calendars = [
            [[] for _ in range(self.number_of_machines)]
            for _ in range(self.number_of_envs)
        ]
        self.true_machine_calendars = [
            [[] for _ in range(self.number_of_machines)]
            for _ in range(self.number_of_envs)
        ]

    def set_fixed_machine_intervals(self, true_intervals_by_env_machine, base_time=None):
        """
        Install fixed machine busy intervals for gap insertion.
        true_intervals_by_env_machine: [env][machine] -> [(start_abs, end_abs), ...]
        """
        self._init_machine_calendars()
        if base_time is None:
            base_arr = self.true_mch_free_time - self.mch_free_time * max(float(self.pt_scale), 1e-6)
            base_time = np.median(base_arr, axis=1)
        base_time = np.asarray(base_time, dtype=np.float64)
        if base_time.ndim == 0:
            base_time = np.full(self.number_of_envs, float(base_time))

        for e in range(min(self.number_of_envs, len(true_intervals_by_env_machine))):
            for m in range(min(self.number_of_machines, len(true_intervals_by_env_machine[e]))):
                for s_abs, e_abs in true_intervals_by_env_machine[e][m]:
                    s_abs = float(s_abs)
                    e_abs = float(e_abs)
                    if e_abs <= s_abs:
                        continue
                    self.true_machine_calendars[e][m].append((s_abs, e_abs))
                    self.machine_calendars[e][m].append((
                        (s_abs - float(base_time[e])) / max(float(self.pt_scale), 1e-6),
                        (e_abs - float(base_time[e])) / max(float(self.pt_scale), 1e-6),
                    ))
                self.true_machine_calendars[e][m].sort(key=lambda x: (x[0], x[1]))
                self.machine_calendars[e][m].sort(key=lambda x: (x[0], x[1]))

    def _compute_pair_free_time(self, env_indices=None, true_time=False):
        if env_indices is None:
            env_indices = range(self.number_of_envs)
        env_indices = list(env_indices)
        if true_time:
            candidate_free = self.true_candidate_free_time
            release_time = self.true_release_time
            candidate_pt = self.true_op_pt[self.env_job_idx, self.candidate]
            calendars = self.true_machine_calendars
            fallback_mch_free = self.true_mch_free_time
        else:
            candidate_free = self.candidate_free_time
            release_time = self.release_time
            candidate_pt = self.candidate_pt
            calendars = self.machine_calendars
            fallback_mch_free = self.mch_free_time

        if not self.enable_gap_insertion:
            # Vectorized implementation bypassing all nested loops
            candidate_free_sub = candidate_free[env_indices, :]
            release_time_sub = release_time[env_indices, :]
            earliest = np.maximum(candidate_free_sub, release_time_sub)
            
            earliest_expanded = earliest[:, :, np.newaxis]
            fallback_mch_free_sub = fallback_mch_free[env_indices, :]
            fallback_mch_free_expanded = fallback_mch_free_sub[:, np.newaxis, :]
            
            val = np.maximum(earliest_expanded, fallback_mch_free_expanded)
            mask_sub = self.candidate_process_relation[env_indices, :, :]
            out = np.where(mask_sub, 0.0, val)
            return out
        else:
            # Fallback to standard nested loops for gap insertion
            out = np.zeros((len(env_indices), self.number_of_jobs, self.number_of_machines), dtype=np.float64)
            for local_e, e in enumerate(env_indices):
                for j in range(self.number_of_jobs):
                    earliest = max(float(candidate_free[e, j]), float(release_time[e, j]))
                    for m in range(self.number_of_machines):
                        if self.candidate_process_relation[e, j, m]:
                            out[local_e, j, m] = 0.0
                            continue
                        out[local_e, j, m] = self._find_earliest_gap(
                            calendars[e][m],
                            earliest,
                            float(candidate_pt[e, j, m]),
                        )
            return out

    def _estimate_op_completion_mean(self, env_idx, job_idx, op_idx, true_time=True):
        """Paper-style estimated completion time: mean over feasible machines."""
        if true_time:
            candidate_free = self.true_candidate_free_time
            release_time = self.true_release_time
            op_pt = self.true_op_pt
            calendars = self.true_machine_calendars
            fallback_mch_free = self.true_mch_free_time
        else:
            candidate_free = self.candidate_free_time
            release_time = self.release_time
            op_pt = self.op_pt
            calendars = self.machine_calendars
            fallback_mch_free = self.mch_free_time

        e = int(env_idx)
        j = int(job_idx)
        op = int(op_idx)
        earliest = max(float(candidate_free[e, j]), float(release_time[e, j]))
        completion_times = []
        for m in range(self.number_of_machines):
            if self.reverse_process_relation[e, op, m]:
                continue
            duration = float(op_pt[e, op, m])
            if self.enable_gap_insertion:
                st = self._find_earliest_gap(calendars[e][m], earliest, duration)
            else:
                st = max(earliest, float(fallback_mch_free[e, m]))
            completion_times.append(st + duration)
        if not completion_times:
            return earliest
        return float(np.mean(completion_times))

    def _estimate_chosen_job_tardiness(self, env_indices, job_indices):
        """
        Estimate selected-job tardiness using Algorithm 1/2 style logic.
        Returns max(0, accuracy_rate * (C_est - due)) in absolute time units.
        """
        out = np.zeros(len(env_indices), dtype=np.float64)
        for local_idx, env_idx in enumerate(env_indices):
            e = int(env_idx)
            j = int(job_indices[local_idx])
            due = float(self.true_due_date[e, j])
            if self.mask[e, j]:
                est_lateness = float(self.true_candidate_free_time[e, j]) - due
                out[local_idx] = max(0.0, est_lateness)
                continue

            op = int(self.candidate[e, j])
            first_op = int(self.job_first_op_id[e, j])
            last_op = int(self.job_last_op_id[e, j])
            total_work = max(float(self.true_job_total_work[e, j]), 1e-6)
            prefix_work = float(np.sum(self.true_op_mean_pt[e, first_op:op + 1]))
            accuracy_rate = min(max(prefix_work / total_work, 0.0), 1.0)
            c_est = self._estimate_op_completion_mean(e, j, op, true_time=True)
            est_lateness = accuracy_rate * (c_est - due)
            out[local_idx] = max(0.0, est_lateness)
        return out

    def _machine_reference_at_times(self, times, env_indices=None):
        if env_indices is None:
            env_indices = range(self.number_of_envs)
        env_indices = list(env_indices)
        refs = np.zeros((len(env_indices), self.number_of_machines), dtype=np.float64)
        for local_e, e in enumerate(env_indices):
            t = float(times[local_e])
            for m in range(self.number_of_machines):
                if not self.enable_gap_insertion:
                    refs[local_e, m] = float(self.mch_free_time[e, m])
                    continue
                ref = 0.0
                for s, end in sorted(self.machine_calendars[e][m], key=lambda x: (x[0], x[1])):
                    s = float(s)
                    end = float(end)
                    if s <= t < end:
                        ref = end
                        break
                    if end <= t:
                        ref = max(ref, end)
                    if s > t:
                        break
                refs[local_e, m] = ref
        return refs

    def _initialize_stability_reference(self, references=None):
        """Install immutable old-schedule metadata for the current static batch."""
        shape = (self.number_of_envs, self.max_number_of_ops)
        self.stability_ref_mask = np.zeros(shape, dtype=bool)
        self.stability_is_new_job = np.ones(shape, dtype=np.float32)
        self.stability_old_machine = np.full(shape, -1, dtype=np.int32)
        self.stability_old_rank = np.full(shape, -1, dtype=np.int32)
        self.stability_old_rank_norm = np.zeros(shape, dtype=np.float32)

        if not self.stability_enabled or references is None:
            return

        for env_idx, reference in enumerate(references[:self.number_of_envs]):
            if not reference:
                continue

            def copy_op_array(name, target, default=None):
                values = reference.get(name, default)
                if values is None:
                    return
                values = np.asarray(values)
                length = min(values.size, self.max_number_of_ops)
                target[env_idx, :length] = values.reshape(-1)[:length]

            copy_op_array("ref_mask", self.stability_ref_mask, np.zeros(self.max_number_of_ops, dtype=bool))
            copy_op_array("is_new_job_op", self.stability_is_new_job, np.ones(self.max_number_of_ops, dtype=np.float32))
            copy_op_array("old_machine", self.stability_old_machine, np.full(self.max_number_of_ops, -1, dtype=np.int32))
            copy_op_array("old_rank", self.stability_old_rank, np.full(self.max_number_of_ops, -1, dtype=np.int32))
            copy_op_array("old_rank_norm", self.stability_old_rank_norm, np.zeros(self.max_number_of_ops, dtype=np.float32))

            # Allow callers to provide a job-level new-job flag instead of an
            # operation-level array.
            if "is_new_job_op" not in reference and "is_new_job" in reference:
                job_flags = np.asarray(reference["is_new_job"]).reshape(-1)
                for job_idx in range(min(self.number_of_jobs, job_flags.size)):
                    start = int(self.job_first_op_id[env_idx, job_idx])
                    end = int(self.job_last_op_id[env_idx, job_idx]) + 1
                    self.stability_is_new_job[env_idx, start:end] = float(job_flags[job_idx])

    def _stability_pair_features(self):
        """Return confirmed candidate-level stability features.

        Pair columns are: new-job flag, machine-change flag, old-rank
        position, log1p append inversion count, and log1p potential future
        flips from unscheduled earlier reference operations.
        """
        shape = (self.number_of_envs, self.number_of_jobs, self.number_of_machines)
        if not self.stability_enabled:
            return np.zeros(shape + (5,), dtype=np.float32)

        # ``candidate`` already stores the global operation ID per job.
        candidate_ops = self.candidate
        ref = self.stability_ref_mask[self.env_job_idx, candidate_ops]
        old_machine = self.stability_old_machine[self.env_job_idx, candidate_ops]
        old_rank_norm = self.stability_old_rank_norm[self.env_job_idx, candidate_ops]

        machine_ids = np.arange(self.number_of_machines, dtype=np.int32)[None, None, :]
        same_old_machine = ref[:, :, None] & (old_machine[:, :, None] == machine_ids)
        machine_change = ref[:, :, None] & (old_machine[:, :, None] != machine_ids)
        pair_old_rank_norm = np.where(same_old_machine, old_rank_norm[:, :, None], 0.0)

        append_inversion_count = np.zeros(shape, dtype=np.float32)
        unscheduled_earlier_old_ops = np.zeros(shape, dtype=np.float32)
        for env_idx in range(self.number_of_envs):
            for job_idx in range(self.number_of_jobs):
                op_id = int(candidate_ops[env_idx, job_idx])
                if op_id < 0 or op_id >= self.max_number_of_ops:
                    continue
                if not self.stability_ref_mask[env_idx, op_id]:
                    continue
                old_mch = int(self.stability_old_machine[env_idx, op_id])
                old_rank = int(self.stability_old_rank[env_idx, op_id])
                if old_mch < 0 or old_rank < 0 or old_mch >= self.number_of_machines:
                    continue

                # Count earlier reference operations that are still
                # unscheduled. If this candidate remains on its old machine,
                # those operations may later be appended after it and create
                # potential future flips. A machine change gets zero here.
                earlier_count = np.count_nonzero(
                    self.stability_ref_mask[env_idx]
                    & (self.stability_old_machine[env_idx] == old_mch)
                    & (self.stability_old_rank[env_idx] >= 0)
                    & (self.stability_old_rank[env_idx] < old_rank)
                    & (self.op_scheduled_flag[env_idx] == 0)
                )
                unscheduled_earlier_old_ops[env_idx, job_idx, old_mch] = float(earlier_count)

                queue_len = int(self.mch_queue_len[env_idx, old_mch])
                queued_ops = self.mch_queue[env_idx, old_mch, :queue_len]
                count = 0
                for queued_op in queued_ops:
                    queued_op = int(queued_op)
                    if queued_op < 0 or queued_op >= self.max_number_of_ops:
                        continue
                    if not self.stability_ref_mask[env_idx, queued_op]:
                        continue
                    if int(self.stability_old_machine[env_idx, queued_op]) != old_mch:
                        continue
                    if int(self.stability_old_rank[env_idx, queued_op]) > old_rank:
                        count += 1
                append_inversion_count[env_idx, job_idx, old_mch] = float(count)

        is_new_job_pair = np.broadcast_to(
            self.stability_is_new_job[self.env_job_idx, candidate_ops][..., None],
            shape,
        )
        return np.stack((is_new_job_pair.astype(np.float32),
                         machine_change.astype(np.float32),
                         pair_old_rank_norm.astype(np.float32),
                         np.log1p(append_inversion_count),
                         np.log1p(unscheduled_earlier_old_ops)), axis=-1)

    def _stability_step_increments(self, env_indices, chosen_job, chosen_op, chosen_mch):
        """Count only violations newly finalized by the current append action."""
        flip_increment = np.zeros(self.number_of_envs, dtype=np.float64)
        machine_change_increment = np.zeros(self.number_of_envs, dtype=np.float64)
        if not self.stability_enabled:
            return flip_increment, machine_change_increment

        for local_idx, env_idx in enumerate(env_indices):
            e = int(env_idx)
            j = int(chosen_job[local_idx])
            op_id = int(chosen_op[local_idx])
            machine_id = int(chosen_mch[local_idx])
            if not self.stability_ref_mask[e, op_id]:
                continue

            old_machine = int(self.stability_old_machine[e, op_id])
            old_rank = int(self.stability_old_rank[e, op_id])
            if old_machine < 0 or old_rank < 0:
                continue
            if old_machine != machine_id:
                machine_change_increment[e] = 1.0
                # Machine changes are excluded from pair-flip counting.
                continue

            queue_len = int(self.mch_queue_len[e, machine_id])
            queued_ops = self.mch_queue[e, machine_id, :queue_len]
            for queued_op in queued_ops:
                queued_op = int(queued_op)
                if queued_op < 0 or queued_op >= self.max_number_of_ops:
                    continue
                if not self.stability_ref_mask[e, queued_op]:
                    continue
                if int(self.stability_old_machine[e, queued_op]) != machine_id:
                    continue
                queued_rank = int(self.stability_old_rank[e, queued_op])
                if queued_rank > old_rank:
                    flip_increment[e] += 1.0

        return flip_increment, machine_change_increment

    # -------------------- static properties & init --------------------

    def set_static_properties(self):
        """
            define static properties that depend on number_of_envs / max_number_of_ops
        """
        self.multi_env_mch_diag = np.tile(np.expand_dims(np.eye(self.number_of_machines, dtype=bool), axis=0),
                                          (self.number_of_envs, 1, 1))

        self.env_idxs = np.arange(self.number_of_envs)
        self.env_job_idx = self.env_idxs.repeat(self.number_of_jobs).reshape(self.number_of_envs, self.number_of_jobs)

        # [E, N]
        self.mask_dummy_node = np.full(shape=[self.number_of_envs, self.max_number_of_ops],
                                       fill_value=False, dtype=bool)

        cols = np.arange(self.max_number_of_ops)
        self.mask_dummy_node[cols >= self.env_number_of_ops[:, None]] = True

        a = self.mask_dummy_node[:, :, np.newaxis]
        self.dummy_mask_fea_j = np.tile(a, (1, 1, self.op_fea_dim))

        self.flag_exist_dummy_node = ~(self.env_number_of_ops == self.max_number_of_ops).all()

    def _expand_job_values_to_ops(self, job_values, dummy_value=0.0):
        """Expand one value per job into the per-operation layout of each env."""
        values = np.asarray(job_values)
        if values.shape != (self.number_of_envs, self.number_of_jobs):
            raise ValueError(
                "job_values must have shape "
                f"({self.number_of_envs}, {self.number_of_jobs}), got {values.shape}."
            )
        expanded = np.take_along_axis(values, self.op_job_idx, axis=1).copy()
        expanded[self.mask_dummy_node] = dummy_value
        return expanded

    def _install_initial_time_conditions(
        self,
        initial_true_mch_free_time_list=None,
        initial_true_candidate_free_time_list=None,
        time_origin_list=None,
    ):
        """Install absolute timing and its local normalized representation."""
        if time_origin_list is None:
            origins = np.zeros(self.number_of_envs, dtype=np.float64)
        else:
            origins = np.asarray(time_origin_list, dtype=np.float64)
            if origins.ndim == 0:
                origins = np.full(self.number_of_envs, float(origins), dtype=np.float64)
            if origins.shape != (self.number_of_envs,):
                raise ValueError(
                    "time_origin_list must contain one value per environment; "
                    f"got shape {origins.shape}."
                )

        def as_matrix(values, width, name):
            if values is None:
                return None
            array = np.asarray(values, dtype=np.float64)
            if array.ndim == 1:
                array = array[np.newaxis, :]
            expected = (self.number_of_envs, width)
            if array.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {array.shape}.")
            return array

        true_mch = as_matrix(
            initial_true_mch_free_time_list,
            self.number_of_machines,
            "initial_true_mch_free_time_list",
        )
        true_candidate = as_matrix(
            initial_true_candidate_free_time_list,
            self.number_of_jobs,
            "initial_true_candidate_free_time_list",
        )
        scale = max(float(self.pt_scale), 1e-8)

        if true_mch is not None:
            self.true_mch_free_time[:, :] = true_mch
            self.mch_free_time[:, :] = np.maximum(true_mch - origins[:, np.newaxis], 0.0) / scale
        if true_candidate is not None:
            self.true_candidate_free_time[:, :] = true_candidate
            self.candidate_free_time[:, :] = np.maximum(true_candidate - origins[:, np.newaxis], 0.0) / scale

    def _initialize_op_ct_lower_bound(self):
        """Build a condition-aware per-job lower bound for the initial state."""
        self.op_ct_lb = np.zeros(
            (self.number_of_envs, self.max_number_of_ops), dtype=np.float64
        )
        for env_idx in range(self.number_of_envs):
            for job_idx in range(self.number_of_jobs):
                previous_completion = max(
                    float(self.candidate_free_time[env_idx, job_idx]),
                    float(self.release_time[env_idx, job_idx]),
                )
                first_op = int(self.job_first_op_id[env_idx, job_idx])
                last_op = int(self.job_last_op_id[env_idx, job_idx])
                for op_idx in range(first_op, last_op + 1):
                    feasible = self.process_relation[env_idx, op_idx]
                    if not np.any(feasible):
                        raise RuntimeError(
                            "Initial lower bound found an operation without a feasible machine: "
                            f"env={env_idx}, job={job_idx}, op={op_idx}."
                        )
                    completion = np.maximum(
                        previous_completion,
                        self.mch_free_time[env_idx, feasible],
                    ) + self.unmasked_op_pt[env_idx, op_idx, feasible]
                    previous_completion = float(np.min(completion))
                    self.op_ct_lb[env_idx, op_idx] = previous_completion

        self.op_ct_lb[self.mask_dummy_node] = 0.0

    def set_initial_data(self, job_length_list, op_pt_list, due_date_list=None, normalize_due_date=True,
                         true_due_date_list=None, tightness=None, release_time_list=None,
                         stability_reference=None, initial_true_mch_free_time_list=None,
                         initial_true_candidate_free_time_list=None, time_origin_list=None):
        """
        Args:
            job_length_list: List[np.ndarray]
            op_pt_list:      List[np.ndarray]
            due_date_list:   Absolute due dates. Active PPO callers should pass raw values.
            normalize_due_date: If True, due_date_list is normalized internally for state features.
            true_due_date_list: Absolute due dates used for Tardiness/Reward calculation.
            tightness:       Optional array/list of tightness factors (k) for reward normalization.
            release_time_list: Optional list of release times for each job (for dynamic scenarios).
            stability_reference: Optional per-environment old-schedule metadata for fine-tuning.
            initial_true_mch_free_time_list: Absolute initial machine-free times [E, M].
            initial_true_candidate_free_time_list: Absolute initial job-ready times [E, J].
            time_origin_list: Absolute local-time origin used to normalize initial times.
        """
        self.number_of_envs = len(job_length_list)
        self.enable_gap_insertion = bool(getattr(configs, "enable_gap_insertion", False))
        self.job_length = np.array(job_length_list)
        self.number_of_machines = op_pt_list[0].shape[1]
        self.number_of_jobs = job_length_list[0].shape[0]

        # Handle Due Date for Features
        if due_date_list is None:
            self.due_date = np.zeros((self.number_of_envs, self.number_of_jobs))
        else:
            self.due_date = np.array(due_date_list)
            
        # [ADDED] Store tightness for reward calculation
        if tightness is not None:
            self.tightness = np.array(tightness)
        else:
            self.tightness = None

        # Handle True Due Date for Rewards (Absolute time)
        if true_due_date_list is None:
            # Fallback for static training
            self.true_due_date = np.array(due_date_list) if due_date_list is not None else np.zeros((self.number_of_envs, self.number_of_jobs))
        else:
            self.true_due_date = np.array(true_due_date_list)
        
        # [FIX] Ensure true_due_date is 2D [E, J]
        if self.true_due_date.ndim == 1:
            self.true_due_date = self.true_due_date[np.newaxis, :]
        elif self.true_due_date.ndim == 0:
            self.true_due_date = self.true_due_date.reshape(1, 1)

        # various ops across envs
        self.env_number_of_ops = np.array([op_pt_list[k].shape[0] for k in range(self.number_of_envs)])
        self.max_number_of_ops = np.max(self.env_number_of_ops)

        self.set_static_properties()

        # virtual job length: pad dummy nodes on the last job
        self.virtual_job_length = np.copy(self.job_length)
        self.virtual_job_length[:, -1] += self.max_number_of_ops - self.env_number_of_ops
        self.op_job_idx = np.asarray([
            np.repeat(np.arange(self.number_of_jobs), self.virtual_job_length[env_idx])
            for env_idx in range(self.number_of_envs)
        ], dtype=np.int64)

        # [E, N, M] : pad to max_number_of_ops
        self.op_pt = np.array([np.pad(op_pt_list[k],
                                      ((0, self.max_number_of_ops - self.env_number_of_ops[k]), (0, 0)),
                                      'constant', constant_values=0)
                               for k in range(self.number_of_envs)]).astype(np.float64)

        self.true_op_pt = np.copy(self.op_pt)
        self.op_assigned_mch = np.zeros((self.number_of_envs, self.max_number_of_ops), dtype=np.int32)
        
        # Calculate scale for normalization
        # [UNIFIED SCALE] Use theoretical mean_pt for time-based features (Due Date, Release Time)
        # to ensure consistency with the High-level Agent.
        self.pt_scale = (float(configs.low) + float(configs.high)) / 2.0
        
        # Keep every absolute time quantity in the same normalized system.
        # Incompatible and padded entries remain zero; feasible PT values use
        # the fixed generator-wide reference scale instead of batch min-max.
        self.op_pt = self.true_op_pt / max(float(self.pt_scale), 1e-8)

        # Apply internal normalization to feature due_date using unified pt_scale
        if due_date_list is not None and normalize_due_date:
            self.due_date = self.due_date / self.pt_scale
            
        # [NEW] Handle Release Times (Dynamic Support)
        if release_time_list is None:
            self.release_time = np.zeros((self.number_of_envs, self.number_of_jobs))
            self.true_release_time = np.zeros((self.number_of_envs, self.number_of_jobs))
        else:
            self.true_release_time = np.array(release_time_list)
            # Normalize release time using the unified pt_scale
            self.release_time = self.true_release_time / self.pt_scale
        
        # Ensure release_time is 2D
        if self.true_release_time.ndim == 1:
            self.true_release_time = self.true_release_time[np.newaxis, :]
            self.release_time = self.release_time[np.newaxis, :]

        self.process_relation = (self.op_pt != 0)              # True where feasible
        self.reverse_process_relation = ~self.process_relation  # True where infeasible (or dummy)

        self.compatible_op = np.sum(self.process_relation, 2)  # [E, N]
        self.compatible_mch = np.sum(self.process_relation, 1) # [E, M]

        self.unmasked_op_pt = np.copy(self.op_pt)

        # [ADDED] Calculate mean operation processing time for reward normalization
        # Consider only non-dummy and feasible operations
        valid_pts = self.true_op_pt[self.process_relation]
        self.mean_op_pt = np.mean(valid_pts) if valid_pts.size > 0 else 1.0

        head_op_id = np.zeros((self.number_of_envs, 1))
        self.job_first_op_id = np.concatenate([head_op_id, np.cumsum(self.job_length, axis=1)[:, :-1]], axis=1).astype(int)
        self.job_last_op_id = self.job_first_op_id + self.job_length - 1
        self.job_last_op_id[:, -1] = self.env_number_of_ops - 1

        self.initial_vars()
        self._install_initial_time_conditions(
            initial_true_mch_free_time_list=initial_true_mch_free_time_list,
            initial_true_candidate_free_time_list=initial_true_candidate_free_time_list,
            time_origin_list=time_origin_list,
        )
        self._initialize_stability_reference(stability_reference)
        self.init_op_mask()

        self.op_pt = ma.array(self.op_pt, mask=self.reverse_process_relation)
        self.op_mean_pt = np.mean(self.op_pt, axis=2).data

        self.op_min_pt = np.min(self.op_pt, axis=-1).data
        self.op_max_pt = np.max(self.op_pt, axis=-1).data
        self.pt_span = self.op_max_pt - self.op_min_pt

        self.mch_min_pt = np.max(self.op_pt, axis=1).data    # keep your original line (even if name suggests "min")
        self.mch_max_pt = np.max(self.op_pt, axis=1)

        self._initialize_op_ct_lower_bound()

        self.op_match_job_left_op_nums = self._expand_job_values_to_ops(
            self.job_length,
            dummy_value=0,
        )
        
        # [ADDED] Calculate true (absolute) mean processing time per operation
        # true_op_pt has 0 for incompatible, compatible_op counts valid machines
        self.true_op_mean_pt = np.sum(self.true_op_pt, axis=2) / (self.compatible_op + 1e-8)
        
        self.job_remain_work = []
        self.true_job_remain_work = [] # [ADDED]
        for k in range(self.number_of_envs):
            # Normal (normalized) remain work for features
            self.job_remain_work.append(
                [np.sum(self.op_mean_pt[k][self.job_first_op_id[k][i]:self.job_last_op_id[k][i] + 1])
                 for i in range(self.number_of_jobs)])
            # True (absolute) remain work for rewards
            self.true_job_remain_work.append(
                [np.sum(self.true_op_mean_pt[k][self.job_first_op_id[k][i]:self.job_last_op_id[k][i] + 1])
                 for i in range(self.number_of_jobs)])

        # Fixed per-job total workload (absolute scale) for reward normalization.
        # Keep this constant across steps, unlike remaining-work tensors.
        self.true_job_total_work = np.array(self.true_job_remain_work, dtype=np.float64)

        self.op_match_job_remain_work = self._expand_job_values_to_ops(
            np.asarray(self.job_remain_work, dtype=np.float64),
        )
        # [ADDED] Map true job remain work to operation dimension
        self.true_op_match_job_remain_work = self._expand_job_values_to_ops(
            np.asarray(self.true_job_remain_work, dtype=np.float64),
        )

        self.construct_op_features()

        # shape reward
        self.init_quality = np.max(self.op_ct_lb, axis=1)

        self.max_endTime = self.init_quality
        # old
        self.mch_available_op_nums = np.copy(self.compatible_mch)
        self.mch_current_available_op_nums = np.copy(self.compatible_mch)
        self.candidate_pt = np.array([self.unmasked_op_pt[k][self.candidate[k]] for k in range(self.number_of_envs)])

        if (self.candidate_pt == 0).all(axis=(1, 2)).any():
            bad_idx = np.where((self.candidate_pt == 0).all(axis=(1, 2)))[0][:8].tolist()
            raise RuntimeError(
                "set_initial_data produced all-zero candidate_pt rows: "
                f"env_idx={bad_idx}, "
                f"candidate={self.candidate[bad_idx].tolist()}, "
                f"job_length={self.job_length[bad_idx].tolist()}, "
                f"head_op_pt_nonzero={[int(np.count_nonzero(self.unmasked_op_pt[i][self.candidate[i]])) for i in bad_idx]}"
            )

        self.dynamic_pair_mask = (self.candidate_pt == 0)
        self.candidate_process_relation = np.copy(self.dynamic_pair_mask)
        self.mch_current_available_jc_nums = np.sum(~self.candidate_process_relation, axis=1)

        self.mch_mean_pt = np.mean(self.op_pt, axis=1).filled(0)
        # construct Compete Tensor : [E, M, M, J]
        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)
        # construct mch graph adjacency matrix : [E, M, M]
        self.init_mch_mask()
        self.construct_mch_features()

        self.construct_pair_features()

        # Update state instance
        self.old_state.update(self.fea_j, self.op_mask,
                              self.fea_m, self.mch_mask,
                              self.dynamic_pair_mask, self.comp_idx, self.candidate,
                              self.fea_pairs)

        # old record
        self.old_op_mask = np.copy(self.op_mask)
        self.old_mch_mask = np.copy(self.mch_mask)
        self.old_op_ct_lb = np.copy(self.op_ct_lb)
        self.old_mch_free_time = np.copy(self.mch_free_time)
        self.old_true_mch_free_time = np.copy(self.true_mch_free_time)
        self.old_candidate_free_time = np.copy(self.candidate_free_time)
        self.old_true_candidate_free_time = np.copy(self.true_candidate_free_time)
        self.old_op_match_job_left_op_nums = np.copy(self.op_match_job_left_op_nums)
        self.old_op_match_job_remain_work = np.copy(self.op_match_job_remain_work)
        self.old_init_quality = np.copy(self.init_quality)
        self.old_candidate_pt = np.copy(self.candidate_pt)
        self.old_candidate_process_relation = np.copy(self.candidate_process_relation)
        self.old_mch_current_available_op_nums = np.copy(self.mch_current_available_op_nums)
        self.old_mch_current_available_jc_nums = np.copy(self.mch_current_available_jc_nums)
        self.old_due_date = np.copy(self.due_date)
        self.old_true_due_date = np.copy(self.true_due_date)
        self.old_accumulated_tardiness = np.copy(self.accumulated_tardiness)
        self.old_chosen_neg_slack_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)
        self.old_chosen_partial_tardiness_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)
        self.old_chosen_est_tardiness_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)
        self.old_machine_calendars = [[list(self.machine_calendars[e][m]) for m in range(self.number_of_machines)] for e in range(self.number_of_envs)]
        self.old_true_machine_calendars = [[list(self.true_machine_calendars[e][m]) for m in range(self.number_of_machines)] for e in range(self.number_of_envs)]

        # state: Avoid deepcopy of CUDA tensors
        self.state = EnvState()
        self.state.update(self.fea_j, self.op_mask,
                          self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          self.fea_pairs)
        state_mask_cpu = self.state.dynamic_pair_mask_tensor.detach().cpu().numpy()
        if not np.array_equal(state_mask_cpu, self.dynamic_pair_mask):
            raise RuntimeError(
                "set_initial_data mismatch between dynamic_pair_mask and state tensor: "
                f"env_mask_sum={np.sum(self.dynamic_pair_mask, axis=(1, 2))[:8].tolist()}, "
                f"state_mask_sum={np.sum(state_mask_cpu, axis=(1, 2))[:8].tolist()}"
            )
        return self.state

    def reset(self):
        self.initial_vars()
        self.op_mask = np.copy(self.old_op_mask)
        self.mch_mask = np.copy(self.old_mch_mask)
        self.op_ct_lb = np.copy(self.old_op_ct_lb)
        self.mch_free_time = np.copy(self.old_mch_free_time)
        self.true_mch_free_time = np.copy(self.old_true_mch_free_time)
        self.candidate_free_time = np.copy(self.old_candidate_free_time)
        self.true_candidate_free_time = np.copy(self.old_true_candidate_free_time)
        self.op_match_job_left_op_nums = np.copy(self.old_op_match_job_left_op_nums)
        self.op_match_job_remain_work = np.copy(self.old_op_match_job_remain_work)
        self.init_quality = np.copy(self.old_init_quality)
        self.max_endTime = self.init_quality
        self.candidate_pt = np.copy(self.old_candidate_pt)
        self.candidate_process_relation = np.copy(self.old_candidate_process_relation)
        self.mch_current_available_op_nums = np.copy(self.old_mch_current_available_op_nums)
        self.mch_current_available_jc_nums = np.copy(self.old_mch_current_available_jc_nums)
        self.due_date = np.copy(self.old_due_date)
        self.true_due_date = np.copy(self.old_true_due_date)
        self.accumulated_tardiness = np.copy(self.old_accumulated_tardiness)
        self.chosen_neg_slack_baseline = np.copy(self.old_chosen_neg_slack_baseline)
        self.chosen_partial_tardiness_baseline = np.copy(self.old_chosen_partial_tardiness_baseline)
        self.chosen_est_tardiness_baseline = np.copy(self.old_chosen_est_tardiness_baseline)
        self.machine_calendars = [[list(self.old_machine_calendars[e][m]) for m in range(self.number_of_machines)] for e in range(self.number_of_envs)]
        self.true_machine_calendars = [[list(self.old_true_machine_calendars[e][m]) for m in range(self.number_of_machines)] for e in range(self.number_of_envs)]

        # Rebuild all derived scheduling state from the restored base arrays.
        self.dynamic_pair_mask = np.copy(self.candidate_process_relation)
        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)
        self.construct_op_features()
        self.construct_mch_features()
        self.construct_pair_features()
        
        # state: Avoid deepcopy of CUDA tensors
        self.state = EnvState()
        self.state.update(self.fea_j, self.op_mask,
                          self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          self.fea_pairs)
        state_mask_cpu = self.state.dynamic_pair_mask_tensor.detach().cpu().numpy()
        if not np.array_equal(state_mask_cpu, self.dynamic_pair_mask):
            raise RuntimeError(
                "reset mismatch between dynamic_pair_mask and state tensor: "
                f"env_mask_sum={np.sum(self.dynamic_pair_mask, axis=(1, 2))[:8].tolist()}, "
                f"state_mask_sum={np.sum(state_mask_cpu, axis=(1, 2))[:8].tolist()}"
            )
        return self.state

    def initial_vars(self):
        self.step_count = 0
        self.done_flag = np.full(shape=(self.number_of_envs,), fill_value=0, dtype=bool)
        self.current_makespan = np.full(self.number_of_envs, float("-inf"))
        self.accumulated_tardiness = np.zeros(self.number_of_envs)
        self.chosen_neg_slack_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)
        self.chosen_partial_tardiness_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)
        self.chosen_est_tardiness_baseline = np.zeros((self.number_of_envs, self.number_of_jobs), dtype=np.float64)

        self.mch_queue = np.full(shape=[self.number_of_envs, self.number_of_machines,
                                        self.max_number_of_ops + 1], fill_value=-99, dtype=int)
        self.mch_queue_len = np.zeros((self.number_of_envs, self.number_of_machines), dtype=int)
        self.mch_queue_last_op_id = np.zeros((self.number_of_envs, self.number_of_machines), dtype=int)
        self.op_ct = np.zeros((self.number_of_envs, self.max_number_of_ops))

        self.mch_free_time = np.zeros((self.number_of_envs, self.number_of_machines))
        self.mch_remain_work = np.zeros((self.number_of_envs, self.number_of_machines))

        self.mch_waiting_time = np.zeros((self.number_of_envs, self.number_of_machines))
        self.mch_working_flag = np.zeros((self.number_of_envs, self.number_of_machines))

        self.next_schedule_time = np.zeros(self.number_of_envs)
        self.candidate_free_time = np.zeros((self.number_of_envs, self.number_of_jobs))

        self.true_op_ct = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.true_candidate_free_time = np.zeros((self.number_of_envs, self.number_of_jobs))
        self.true_mch_free_time = np.zeros((self.number_of_envs, self.number_of_machines))
        self._init_machine_calendars()

        self.candidate = np.copy(self.job_first_op_id)

        self.unscheduled_op_nums = np.copy(self.env_number_of_ops)
        self.mask = np.full(shape=(self.number_of_envs, self.number_of_jobs), fill_value=0, dtype=bool)

        self.op_scheduled_flag = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.op_waiting_time = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.op_remain_work = np.zeros((self.number_of_envs, self.max_number_of_ops))

        self.op_available_mch_nums = np.copy(self.compatible_op) / self.number_of_machines
        self.pair_free_time = np.zeros((self.number_of_envs, self.number_of_jobs, self.number_of_machines))
        self.remain_process_relation = np.copy(self.process_relation)

        self.delete_mask_fea_j = np.full(shape=(self.number_of_envs, self.max_number_of_ops, self.op_fea_dim),
                                         fill_value=0, dtype=bool)

    # -------------------- step / done --------------------

    def step(self, actions):
        # [FIX] Ensure input actions are 1D array to prevent broadcasting issues
        actions = np.array(actions).flatten()

        self.incomplete_env_idx = np.where(self.done_flag == 0)[0]
        self.number_of_incomplete_envs = int(self.number_of_envs - np.sum(self.done_flag))

        # [FIX] Filter actions to only include those for incomplete environments
        # Check if actions include all environments or just incomplete ones
        if actions.size == self.number_of_envs:
            actions = actions[self.incomplete_env_idx]

        chosen_job = actions // self.number_of_machines
        chosen_mch = actions % self.number_of_machines
        
        # [FIX] Correctly index candidate using incomplete_env_idx for row and chosen_job for column
        chosen_op = self.candidate[self.incomplete_env_idx, chosen_job]

        # Count only stability violations finalized by this append action.
        stability_flip_increment, stability_machine_change_increment = self._stability_step_increments(
            self.incomplete_env_idx, chosen_job, chosen_op, chosen_mch
        )

        # (Snapshots before state transition removed as other TD modes are cleaned up)

        if (self.reverse_process_relation[self.incomplete_env_idx, chosen_op, chosen_mch]).any():
            print(f'FJSP_Env Error: Op {chosen_op} cannot be processed by Mch {chosen_mch}')
            sys.exit()

        self.step_count += 1

        # update candidate
        candidate_add_flag = (chosen_op != self.job_last_op_id[self.incomplete_env_idx, chosen_job])
        self.candidate[self.incomplete_env_idx, chosen_job] += candidate_add_flag
        self.mask[self.incomplete_env_idx, chosen_job] = (1 - candidate_add_flag)

        self.mch_queue[self.incomplete_env_idx, chosen_mch, self.mch_queue_len[self.incomplete_env_idx, chosen_mch]] = chosen_op
        self.mch_queue_len[self.incomplete_env_idx, chosen_mch] += 1

        # [E] (normalized time)
        if not self.enable_gap_insertion:
            earliest = np.maximum(
                self.candidate_free_time[self.incomplete_env_idx, chosen_job],
                self.release_time[self.incomplete_env_idx, chosen_job]
            )
            chosen_op_st = np.maximum(earliest, self.mch_free_time[self.incomplete_env_idx, chosen_mch])
        else:
            chosen_op_st = np.zeros(self.number_of_incomplete_envs, dtype=np.float64)
            for local_idx, env_idx in enumerate(self.incomplete_env_idx):
                j = int(chosen_job[local_idx])
                m = int(chosen_mch[local_idx])
                earliest = max(
                    float(self.candidate_free_time[env_idx, j]),
                    float(self.release_time[env_idx, j]),
                )
                chosen_op_st[local_idx] = self._find_earliest_gap(
                    self.machine_calendars[env_idx][m],
                    earliest,
                    float(self.op_pt[env_idx, chosen_op[local_idx], m]),
                )

        self.op_ct[self.incomplete_env_idx, chosen_op] = chosen_op_st + self.op_pt[
            self.incomplete_env_idx, chosen_op, chosen_mch]
        self.candidate_free_time[self.incomplete_env_idx, chosen_job] = self.op_ct[self.incomplete_env_idx, chosen_op]
        self.mch_free_time[self.incomplete_env_idx, chosen_mch] = np.maximum(
            self.mch_free_time[self.incomplete_env_idx, chosen_mch],
            self.op_ct[self.incomplete_env_idx, chosen_op],
        )
        for local_idx, env_idx in enumerate(self.incomplete_env_idx):
            self._insert_interval(
                self.machine_calendars[int(env_idx)][int(chosen_mch[local_idx])],
                chosen_op_st[local_idx],
                self.op_ct[int(env_idx), int(chosen_op[local_idx])],
            )

        # absolute time counterparts
        if not self.enable_gap_insertion:
            earliest_true = np.maximum(
                self.true_candidate_free_time[self.incomplete_env_idx, chosen_job],
                self.true_release_time[self.incomplete_env_idx, chosen_job]
            )
            true_chosen_op_st = np.maximum(earliest_true, self.true_mch_free_time[self.incomplete_env_idx, chosen_mch])
        else:
            true_chosen_op_st = np.zeros(self.number_of_incomplete_envs, dtype=np.float64)
            for local_idx, env_idx in enumerate(self.incomplete_env_idx):
                j = int(chosen_job[local_idx])
                m = int(chosen_mch[local_idx])
                earliest = max(
                    float(self.true_candidate_free_time[env_idx, j]),
                    float(self.true_release_time[env_idx, j]),
                )
                true_chosen_op_st[local_idx] = self._find_earliest_gap(
                    self.true_machine_calendars[env_idx][m],
                    earliest,
                    float(self.true_op_pt[env_idx, chosen_op[local_idx], m]),
                )
        self.true_op_ct[self.incomplete_env_idx, chosen_op] = true_chosen_op_st + self.true_op_pt[
            self.incomplete_env_idx, chosen_op, chosen_mch]
        self.true_candidate_free_time[self.incomplete_env_idx, chosen_job] = self.true_op_ct[
            self.incomplete_env_idx, chosen_op]
        self.true_mch_free_time[self.incomplete_env_idx, chosen_mch] = np.maximum(
            self.true_mch_free_time[self.incomplete_env_idx, chosen_mch],
            self.true_op_ct[self.incomplete_env_idx, chosen_op],
        )
        for local_idx, env_idx in enumerate(self.incomplete_env_idx):
            self._insert_interval(
                self.true_machine_calendars[int(env_idx)][int(chosen_mch[local_idx])],
                true_chosen_op_st[local_idx],
                self.true_op_ct[int(env_idx), int(chosen_op[local_idx])],
            )

        self.current_makespan[self.incomplete_env_idx] = np.maximum(self.current_makespan[self.incomplete_env_idx],
                                                                    self.true_op_ct[self.incomplete_env_idx, chosen_op])

        safe_next_op = np.where(candidate_add_flag, chosen_op + 1, 0)
        self.candidate_pt[self.incomplete_env_idx, chosen_job] = np.where(
            candidate_add_flag[:, np.newaxis],
            self.unmasked_op_pt[self.incomplete_env_idx, safe_next_op],
            self.candidate_pt[self.incomplete_env_idx, chosen_job]
        )
        self.candidate_process_relation[self.incomplete_env_idx, chosen_job] = np.where(
            candidate_add_flag[:, np.newaxis],
            self.reverse_process_relation[self.incomplete_env_idx, safe_next_op],
            True
        )

        self.pair_free_time = self._compute_pair_free_time()

        pair_free_time = self.pair_free_time[self.incomplete_env_idx]
        schedule_matrix = ma.array(pair_free_time, mask=self.candidate_process_relation[self.incomplete_env_idx])

        self.next_schedule_time[self.incomplete_env_idx] = np.min(
            schedule_matrix.reshape(self.number_of_incomplete_envs, -1), axis=1).data

        self.remain_process_relation[self.incomplete_env_idx, chosen_op] = 0
        self.op_scheduled_flag[self.incomplete_env_idx, chosen_op] = 1

        self.deleted_op_nodes = np.logical_and((self.op_ct <= self.next_schedule_time[:, np.newaxis]),
                                               self.op_scheduled_flag)

        self.delete_mask_fea_j = np.tile(self.deleted_op_nodes[:, :, np.newaxis], (1, 1, self.op_fea_dim))

        self.update_op_mask()

        self.mch_queue_last_op_id[self.incomplete_env_idx, chosen_mch] = chosen_op
        self.op_assigned_mch[self.incomplete_env_idx, chosen_op] = chosen_mch
        self.unscheduled_op_nums[self.incomplete_env_idx] -= 1

        diff = self.op_ct[self.incomplete_env_idx, chosen_op] - self.op_ct_lb[self.incomplete_env_idx, chosen_op]
        op_job_idx = self.op_job_idx[self.incomplete_env_idx]
        target_job_mask = (
            (op_job_idx == chosen_job[:, np.newaxis])
            & (~self.mask_dummy_node[self.incomplete_env_idx])
        )
        
        self.op_match_job_left_op_nums[self.incomplete_env_idx] -= target_job_mask
        self.op_match_job_remain_work[self.incomplete_env_idx] -= target_job_mask * self.op_mean_pt[self.incomplete_env_idx, chosen_op][:, np.newaxis]
        self.true_op_match_job_remain_work[self.incomplete_env_idx] -= target_job_mask * self.true_op_mean_pt[self.incomplete_env_idx, chosen_op][:, np.newaxis]
        
        op_idx = np.arange(self.max_number_of_ops)[np.newaxis, :]
        lb_mask = target_job_mask & (op_idx >= chosen_op[:, np.newaxis])
        self.op_ct_lb[self.incomplete_env_idx] += lb_mask * diff[:, np.newaxis]

        self.op_waiting_time = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.op_waiting_time[self.env_job_idx, self.candidate] = \
            (1 - self.mask) * np.maximum(np.expand_dims(self.next_schedule_time, axis=1)
                                         - self.candidate_free_time, 0) + self.mask * self.op_waiting_time[
                self.env_job_idx, self.candidate]

        self.op_remain_work = np.maximum(self.op_ct - np.expand_dims(self.next_schedule_time, axis=1), 0)

        self.dynamic_pair_mask = np.copy(self.candidate_process_relation)

        self.unavailable_pairs = pair_free_time > self.next_schedule_time[self.incomplete_env_idx][:, np.newaxis, np.newaxis]
        self.dynamic_pair_mask[self.incomplete_env_idx] = np.logical_or(self.dynamic_pair_mask[self.incomplete_env_idx],
                                                                        self.unavailable_pairs)

        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)

        self.update_mch_mask()

        self.mch_current_available_jc_nums = np.sum(~self.dynamic_pair_mask, axis=1)
        self.mch_current_available_op_nums[self.incomplete_env_idx] -= self.process_relation[
            self.incomplete_env_idx, chosen_op]

        mch_ref_time = self._machine_reference_at_times(
            self.next_schedule_time[self.incomplete_env_idx],
            env_indices=self.incomplete_env_idx,
        )
        mch_free_duration = np.expand_dims(self.next_schedule_time[self.incomplete_env_idx], axis=1) - mch_ref_time
        mch_free_flag = mch_free_duration < 0
        self.mch_working_flag[self.incomplete_env_idx] = mch_free_flag + 0
        self.mch_waiting_time[self.incomplete_env_idx] = (1 - mch_free_flag) * mch_free_duration

        # --- Hyper-Granular Timing (Start) ---
        import time
        t_prep_st = time.perf_counter()
        
        # [Prep] Re-sync or local vars if any...
        t_prep = time.perf_counter() - t_prep_st
        
        # [F_Op]
        tf0 = time.perf_counter(); self.construct_op_features(); t_f_op = time.perf_counter() - tf0
        
        # [F_Mch]
        tf1 = time.perf_counter(); self.construct_mch_features(); t_f_mch = time.perf_counter() - tf1
        
        # [F_Pr]
        tf2 = time.perf_counter(); fea_pairs = self.construct_pair_features(); t_f_pair = time.perf_counter() - tf2

        # [Upd] GPU Buffer Update
        _sync_cuda_for_profile()
        tu0 = time.perf_counter()
        self.state.update(self.fea_j, self.op_mask, self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          fea_pairs=fea_pairs, mode="infer")
        _sync_cuda_for_profile()
        t_state_upd = time.perf_counter() - tu0
        # --- Hyper-Granular Timing (End) ---

        reward_mk = self.max_endTime - np.max(self.op_ct_lb, axis=1)
        self.max_endTime = np.max(self.op_ct_lb, axis=1)
        
        # [FIX] Define relevant variables for tardiness calculation
        relevant_due_dates = self.true_due_date[self.incomplete_env_idx, chosen_job]
        relevant_completion_times = self.true_op_ct[self.incomplete_env_idx, chosen_op]
        is_last_op = (chosen_op == self.job_last_op_id[self.incomplete_env_idx, chosen_job])
        
        # 2. Penalty for tardiness (negative is bad)
        # [REVERTED] Sparse Reward Logic
        # Calculate tardiness only at the completion of the job.
        
        # Calculate tardiness for the chosen operation (for incomplete envs only)
        # relevant_completion_times and relevant_due_dates are absolute times
        tardiness_local = np.maximum(0, relevant_completion_times - relevant_due_dates)

        # Only apply if it is the last operation of the job
        tardiness_local = tardiness_local * is_last_op

        # Expand to full-env shape for stable reward arithmetic
        tardiness = np.zeros(self.number_of_envs, dtype=np.float64)
        tardiness[self.incomplete_env_idx] = tardiness_local

        # Update accumulated total tardiness
        self.accumulated_tardiness[self.incomplete_env_idx] += tardiness_local

        td_mode = str(getattr(configs, "ll_td_mode", "mean_pt")).strip().lower()
        if td_mode == "chosen_est_tardiness_delta":
            prev_est_tardiness = self.chosen_est_tardiness_baseline[self.incomplete_env_idx, chosen_job]
            current_est_tardiness = self._estimate_chosen_job_tardiness(self.incomplete_env_idx, chosen_job)
            est_tardiness_increase = np.maximum(0.0, current_est_tardiness - prev_est_tardiness)
            self.chosen_est_tardiness_baseline[self.incomplete_env_idx, chosen_job] = np.maximum(
                prev_est_tardiness,
                current_est_tardiness,
            )
            base_scale = max(float(self.mean_op_pt), 1e-6)
            reward_td_local = -(est_tardiness_increase / base_scale)
        else:
            # Default: TD / mean_pt
            base_scale = max(float(self.mean_op_pt), 1e-6)
            reward_td_local = -(tardiness_local / base_scale)

        # Linear scalings (build local then expand to full-env shape)
        reward_td = np.zeros(self.number_of_envs, dtype=np.float64)
        reward_td[self.incomplete_env_idx] = reward_td_local

        od_coef = float(getattr(configs, "ll_overdue_progress_coef", 0.0))
        reward_od = np.zeros(self.number_of_envs, dtype=np.float64)
        if od_coef != 0.0:
            base_scale = max(float(self.mean_op_pt), 1e-6)
            overdue_weight = np.log1p(np.maximum(0.0, -relevant_due_dates) / base_scale)
            od_ct_power = max(
                float(getattr(configs, "ll_overdue_ct_power", 1.25)),
                1e-6,
            )
            completion_time_scaled = np.maximum(0.0, relevant_completion_times) / base_scale
            reward_od_local = -(
                overdue_weight
                * np.power(completion_time_scaled, od_ct_power)
                * is_last_op
            )
            reward_od[self.incomplete_env_idx] = reward_od_local

        wait_od_coef = float(getattr(configs, "ll_ready_overdue_wait_coef", 0.0))
        reward_wait_od = np.zeros(self.number_of_envs, dtype=np.float64)
        if wait_od_coef != 0.0:
            threshold = max(0.0, float(getattr(configs, "ll_ready_overdue_wait_threshold", 0.0)))
            base_scale = max(float(self.mean_op_pt), 1e-6)
            active_due = self.true_due_date[self.incomplete_env_idx]
            current_time = self.true_candidate_free_time[self.incomplete_env_idx, chosen_job]
            ready_mask = (
                (~self.mask[self.incomplete_env_idx])
                & (self.true_candidate_free_time[self.incomplete_env_idx] <= current_time[:, np.newaxis] + 1e-9)
            )
            ready_overdue_weight = np.log1p(np.maximum(0.0, -active_due) / base_scale)
            ready_overdue_weight = np.where(ready_mask, ready_overdue_weight, 0.0)
            max_ready_overdue = np.max(ready_overdue_weight, axis=1)
            chosen_overdue = ready_overdue_weight[np.arange(len(chosen_job)), chosen_job]
            wait_penalty = np.maximum(0.0, max_ready_overdue - chosen_overdue)
            wait_penalty = np.where(max_ready_overdue >= threshold, wait_penalty, 0.0)
            reward_wait_od[self.incomplete_env_idx] = -wait_penalty
        
        # Final low-level reward composition with independent MK/TD coefficients.
        mk_coef = float(getattr(configs, "ll_mk_coef", 1.0))
        td_coef = float(getattr(configs, "ll_td_coef", 1.0))
        reward_mk_weighted = mk_coef * reward_mk
        reward_td_weighted = td_coef * reward_td
        reward_od_weighted = od_coef * reward_od
        reward_wait_od_weighted = wait_od_coef * reward_wait_od
        stability_raw = -(
            float(getattr(configs, "ll_stability_flip_coef", 1.0)) * stability_flip_increment
            + float(getattr(configs, "ll_stability_machine_change_coef", 3.0))
            * stability_machine_change_increment
        ) if self.stability_enabled else np.zeros(self.number_of_envs, dtype=np.float64)
        reward_divisor = max(float(getattr(configs, "ll_reward_divisor", 10.0)), 1e-8)
        reward = (reward_mk_weighted + reward_td_weighted + reward_od_weighted
                  + reward_wait_od_weighted + stability_raw) / reward_divisor
        reward_mk_step = reward_mk_weighted / reward_divisor
        reward_td_step = reward_td_weighted / reward_divisor
        reward_od_step = reward_od_weighted / reward_divisor
        reward_wait_od_step = reward_wait_od_weighted / reward_divisor
        reward_stability_step = stability_raw / reward_divisor

        # self.state.update (...) already called above in timing block
        self.done_flag = self.done()

        # --- Collect scheduling details for info dictionary (assuming env_idx = 0 for evaluation) ---
        env_idx = 0 # For single-instance evaluation
        
        job_id_in_batch = int(chosen_job[env_idx]) # This is the index in the current batch of jobs
        op_global_id = int(chosen_op[env_idx]) # The global op indexsss

        # Calculate op_id_in_job from op_global_id and job_first_op_id
        # self.job_first_op_id has shape (E, N_jobs_in_batch).
        # It's op_global_id - self.job_first_op_id[env_idx, job_id_in_batch]
        op_id_in_job = int(op_global_id - self.job_first_op_id[env_idx, job_id_in_batch])
        
        scheduled_op_details = {
            "job_id": job_id_in_batch, # In static env, this is usually the actual job ID
            "op_id_in_job": op_id_in_job,
            "op_global_id": op_global_id,
            "machine_id": int(chosen_mch[env_idx]),
            "start_time": float(true_chosen_op_st[env_idx]),
            "end_time": float(self.true_op_ct[env_idx, chosen_op[env_idx]]),
            "proc_time": float(self.true_op_pt[env_idx, chosen_op[env_idx], chosen_mch[env_idx]])
        }
        scheduled_op_details_all = [None] * self.number_of_envs
        if self.number_of_envs == 1:
            for local_idx, env_id in enumerate(self.incomplete_env_idx):
                job_id = int(chosen_job[local_idx])
                op_id = int(chosen_op[local_idx])
                mch_id = int(chosen_mch[local_idx])
                scheduled_op_details_all[int(env_id)] = {
                    "job_id": job_id,
                    "op_id_in_job": int(op_id - self.job_first_op_id[env_id, job_id]),
                    "op_global_id": op_id,
                    "machine_id": mch_id,
                    "start_time": float(true_chosen_op_st[local_idx]),
                    "end_time": float(self.true_op_ct[env_id, op_id]),
                    "proc_time": float(self.true_op_pt[env_id, op_id, mch_id])
                }
        
        info = {
            "scheduled_op_details": scheduled_op_details,
            "scheduled_op_details_all": scheduled_op_details_all,
            "reward_mk": reward_mk_weighted / np.sqrt(self.number_of_jobs), # Weighted + scaled
            "reward_td": reward_td_weighted / np.sqrt(self.number_of_jobs), # Weighted + scaled
            "reward_mk_step": reward_mk_step,
            "reward_td_step": reward_td_step,
            "reward_od_step": reward_od_step,
            "reward_wait_od_step": reward_wait_od_step,
            "reward_stability_step": reward_stability_step,
            "raw_stability_penalty": stability_raw,
            "stability_flip_increment": stability_flip_increment,
            "stability_machine_change_increment": stability_machine_change_increment,
            # [ADDED] Raw values for debugging
            "raw_mk_gain": float(reward_mk[env_idx]), 
            "raw_local_tardiness": float(tardiness[env_idx]),
            "raw_accumulated_tardiness": float(self.accumulated_tardiness[env_idx]),
            "current_makespan": float(self.current_makespan[env_idx]),
            
            # [TIMING] Pass back to Gate Agent
            "t_prep": t_prep,
            "t_f_op": t_f_op,
            "t_f_mch": t_f_mch,
            "t_f_pair": t_f_pair,
            "t_state_upd": t_state_upd
        }
        # --- End collect scheduling details ---

        return self.state, np.array(reward), self.done_flag, info

    def done(self):
        return self.step_count >= self.env_number_of_ops

    # -------------------- feature builders --------------------

    def construct_op_features(self):
        # Calculate Due Date related features
        # Expand job-level values with each environment's own OP-to-job mapping.
        op_due_date = self._expand_job_values_to_ops(self.due_date)
        
        # Current time reference: using next_schedule_time (earliest next event)
        # [E, 1] -> [E, N]
        current_time = self.next_schedule_time[:, np.newaxis]
        
        # Normalized values (due_date is normalized by adapter, current_time is normalized by adapter)
        feat_rem_time = (op_due_date - current_time) 
        
        feat_slack = (feat_rem_time - self.op_match_job_remain_work)
        
        feat_cr = feat_rem_time / (self.op_match_job_remain_work + 1e-5)
        # Log CR to handle range
        feat_cr_log = np.sign(feat_cr) * np.log1p(np.abs(feat_cr))
        
        # [NEW] Binary flag for tardiness
        feat_is_tardy = (feat_rem_time < 0).astype(float)

        job_current_tardiness = np.maximum(0.0, self.true_candidate_free_time - self.true_due_date)
        feat_job_current_tardiness = self._expand_job_values_to_ops(
            self._log1p_scaled(job_current_tardiness),
        )

        current_job_remain_work = self.op_match_job_remain_work[self.env_job_idx, self.candidate]
        job_slack = (self.due_date - self.next_schedule_time[:, np.newaxis]) - current_job_remain_work
        
        # Vectorized slack rank computation
        active_count = np.sum(~self.mask, axis=1)
        denom = np.maximum(active_count - 1, 1)[:, np.newaxis]
        slack_masked = np.where(self.mask, np.inf, job_slack)
        ranks = np.argsort(np.argsort(slack_masked, axis=1), axis=1).astype(np.float32)
        job_slack_rank = np.where(self.mask, 1.0, ranks / denom)
        
        feat_slack_rank = self._expand_job_values_to_ops(job_slack_rank)

        min_job_slack = np.min(np.where(self.mask, np.inf, job_slack), axis=1)
        min_job_slack = np.where(np.isfinite(min_job_slack), min_job_slack, 0.0)
        job_slack_gap_to_min = np.maximum(0.0, job_slack - min_job_slack[:, np.newaxis])
        feat_slack_gap_to_min = self._expand_job_values_to_ops(
            np.log1p(job_slack_gap_to_min),
        )

        op_flex_counts = self.compatible_op.astype(np.float32)
        remaining_flex_min = np.ones((self.number_of_envs, self.number_of_jobs), dtype=np.float32)
        remaining_flex_mean = np.ones((self.number_of_envs, self.number_of_jobs), dtype=np.float32)
        
        op_flex = op_flex_counts / max(float(self.number_of_machines), 1.0)
        op_indices = np.arange(self.max_number_of_ops)
        for env_idx in range(self.number_of_envs):
            op_job_idx = self.op_job_idx[env_idx]
            current_candidate = self.candidate[env_idx, op_job_idx]
            current_last_op = self.job_last_op_id[env_idx, op_job_idx]
            current_mask = self.mask[env_idx, op_job_idx]
            valid_remaining = (
                (op_indices >= current_candidate + 1)
                & (op_indices <= current_last_op)
                & (~current_mask)
                & (~self.mask_dummy_node[env_idx])
            )
            indices = self.job_first_op_id[env_idx].astype(np.int32)
            flex_for_min = np.where(valid_remaining, op_flex[env_idx], 1.0)
            remaining_flex_min[env_idx] = np.minimum.reduceat(flex_for_min, indices)
            flex_for_sum = np.where(valid_remaining, op_flex[env_idx], 0.0)
            sum_by_job = np.add.reduceat(flex_for_sum, indices)
            count_by_job = np.add.reduceat(valid_remaining.astype(np.int32), indices)
            remaining_flex_mean[env_idx] = np.where(
                count_by_job > 0,
                sum_by_job / np.maximum(count_by_job, 1),
                1.0,
            )
            
        feat_remaining_flex_min = self._expand_job_values_to_ops(remaining_flex_min)
        feat_remaining_flex_mean = self._expand_job_values_to_ops(remaining_flex_mean)
        overdue_weight = np.log1p(np.maximum(0.0, -self.due_date))
        feat_overdue_weight = self._expand_job_values_to_ops(overdue_weight)

        op_feature_list = [self.op_scheduled_flag,
                               self.op_ct_lb,
                               self.op_min_pt,
                               self.pt_span,
                               self.op_mean_pt,
                               self.op_waiting_time,
                               self.op_remain_work,
                               self.op_match_job_left_op_nums,
                               self.op_match_job_remain_work,
                               self.op_available_mch_nums,
                               feat_rem_time,
                               feat_slack,
                               feat_cr_log,
                               feat_is_tardy,
                               feat_job_current_tardiness,
                               feat_slack_rank,
                               feat_slack_gap_to_min,
                               feat_remaining_flex_min,
                               feat_remaining_flex_mean,
                               feat_overdue_weight]
        self.fea_j = np.stack(op_feature_list, axis=2).astype(np.float32, copy=False)

        # [NEW] Store RAW features before normalization for debugging
        self.raw_fea_j = np.copy(self.fea_j)

        if self.flag_exist_dummy_node:
            mask_all = np.logical_or(self.dummy_mask_fea_j, self.delete_mask_fea_j)
        else:
            mask_all = self.delete_mask_fea_j

        self.norm_operation_features(mask=mask_all)

    def norm_operation_features(self, mask):
        self.fea_j[mask] = 0
        num_delete_nodes = np.count_nonzero(mask[:, :, 0], axis=1)
        num_delete_nodes = num_delete_nodes[:, np.newaxis]
        num_left_nodes = np.maximum(self.max_number_of_ops - num_delete_nodes, 1e-8)

        # [UPDATED] Feature Groups for Special Scaling
        # Keep signed due-date signals out of z-score so their sign still means
        # early/late instead of just above/below the current batch average.
        fea_f0 = self.fea_j[:, :, 0:1]
        fea_f1_f6 = self.fea_j[:, :, 1:7]
        fea_f7 = self.fea_j[:, :, 7:8] / self.number_of_machines
        fea_f8_f9 = self.fea_j[:, :, 8:10]
        fea_due_signed = np.sign(self.fea_j[:, :, 10:12]) * np.log1p(np.abs(self.fea_j[:, :, 10:12]))
        fea_raw_end = self.fea_j[:, :, 12:]

        # Z-Score Group: 1-6, 8-9 (Total 8 dims)
        z_raw = np.concatenate((fea_f1_f6, fea_f8_f9), axis=2)
        z_mean = np.sum(z_raw, axis=1) / num_left_nodes
        
        # Masked Std
        z_mask = np.concatenate((mask[:, :, 1:7], mask[:, :, 8:10]), axis=2)
        temp = np.where(z_mask, z_mean[:, np.newaxis, :], z_raw)
        z_var = np.var(temp, axis=1)
        z_std = np.sqrt(z_var * self.max_number_of_ops / num_left_nodes)
        
        z_norm = (temp - z_mean[:, np.newaxis, :]) / (z_std[:, np.newaxis, :] + 1e-8)
        
        # Re-assemble in correct order: 0 | 1-6 | 7 | 8-9 | 10-11 | raw tail.
        self.fea_j = np.concatenate((
            fea_f0, 
            z_norm[:, :, 0:6], 
            fea_f7, 
            z_norm[:, :, 6:8],
            fea_due_signed,
            fea_raw_end
        ), axis=2).astype(np.float32, copy=False)

    def construct_mch_features(self):
        # [NEW] Option B: Global Pressure via Machine Features
        # Calculate Global Stats first
        raw_slacks = self.raw_fea_j[:, :, 11]
        deleted_op_nodes = getattr(self, "deleted_op_nodes", np.zeros_like(self.mask_dummy_node, dtype=bool))
        mask_unscheduled = (
            (self.op_scheduled_flag == 0)
            & (~self.mask_dummy_node)
            & (~deleted_op_nodes.astype(bool))
        )

        valid_counts = np.sum(mask_unscheduled, axis=1).astype(np.float32)
        safe_counts = np.maximum(valid_counts, 1.0)
        masked_slacks = raw_slacks * mask_unscheduled
        slack_mean = np.sum(masked_slacks, axis=1) / safe_counts
        centered = np.where(mask_unscheduled, raw_slacks - slack_mean[:, np.newaxis], 0.0)
        slack_std = np.sqrt(np.sum(centered * centered, axis=1) / safe_counts)
        slack_mean = np.where(valid_counts > 0, slack_mean, 0.0)
        slack_std = np.where(valid_counts > 0, slack_std, 0.0)

        avg_slacks = np.sign(slack_mean) * np.log1p(np.abs(slack_mean))
        std_slacks = np.log1p(slack_std)
        
        # Congestion
        rem_ops_count = np.sum(mask_unscheduled, axis=1)
        congestion = np.log1p(rem_ops_count / self.number_of_machines)
        
        # Broadcast global signals to all machines [E, M]
        g0 = np.broadcast_to(avg_slacks[:, np.newaxis], (self.number_of_envs, self.number_of_machines))
        g1 = np.broadcast_to(std_slacks[:, np.newaxis], (self.number_of_envs, self.number_of_machines))
        g2 = np.broadcast_to(congestion[:, np.newaxis], (self.number_of_envs, self.number_of_machines))

        # [NEW] Calculate Machine Tardiness Pressure (Local context)
        cand_rem_time = (self.due_date - self.next_schedule_time[:, np.newaxis])
        cand_slack = cand_rem_time - self.op_match_job_remain_work[self.env_job_idx, self.candidate]
        is_tardy_cand = (cand_slack < 0).astype(float)
        valid_mask = ~self.dynamic_pair_mask
        tardy_counts = np.sum(is_tardy_cand[:, :, np.newaxis] * valid_mask, axis=1)
        total_counts = np.sum(valid_mask, axis=1)
        mch_tardiness_pressure = tardy_counts / (total_counts + 1e-8)

        # Assemble fea_m [E, M, 9]
        # Dim 0-5: Traditional Mch Stats
        # Dim 6-8: Global Compressed Pressure (PROTECTED FROM NORM)
        self.fea_m = np.stack((self.mch_current_available_jc_nums,
                               self.mch_current_available_op_nums,
                               self.mch_min_pt,
                               self.mch_mean_pt,
                               self.mch_waiting_time,
                               mch_tardiness_pressure, # Moved local pressure to dim 5
                               g0, g1, g2), axis=2).astype(np.float32, copy=False)

        self.norm_machine_features()

    def norm_machine_features(self):
        self.fea_m[self.delete_mask_fea_m] = 0
        num_delete_mchs = np.count_nonzero(self.delete_mask_fea_m[:, :, 0], axis=1)
        num_delete_mchs = num_delete_mchs[:, np.newaxis]
        num_left_mchs = np.maximum(self.number_of_machines - num_delete_mchs, 1e-8)

        # [UPDATED] Protect tardiness ratio and global signals from Z-Score.
        fea_to_norm = self.fea_m[:, :, 0:5]
        fea_keep_raw = self.fea_m[:, :, 5:9]

        mean_fea_m = np.sum(fea_to_norm, axis=1) / num_left_mchs
        temp = np.where(self.delete_mask_fea_m[:, :, 0:5], mean_fea_m[:, np.newaxis, :], fea_to_norm)
        
        var_fea_m = np.var(temp, axis=1)
        std_fea_m = np.sqrt(var_fea_m * self.number_of_machines / num_left_mchs)

        fea_normalized = ((temp - mean_fea_m[:, np.newaxis, :]) / (std_fea_m[:, np.newaxis, :] + 1e-8))
        
        # Concatenate back: [Normed(0-4), Raw(5-8)]
        self.fea_m = np.concatenate((fea_normalized, fea_keep_raw), axis=2).astype(np.float32, copy=False)

    def construct_pair_features(self):
        remain_op_pt = ma.array(self.op_pt, mask=~self.remain_process_relation)

        chosen_op_max_pt = np.expand_dims(self.op_max_pt[self.env_job_idx, self.candidate], axis=-1)

        max_remain_op_pt = np.max(np.max(remain_op_pt, axis=1, keepdims=True), axis=2, keepdims=True).filled(0 + 1e-8)
        mch_max_remain_op_pt = np.max(remain_op_pt, axis=1, keepdims=True).filled(0 + 1e-8)

        pair_max_pt = np.max(np.max(self.candidate_pt, axis=1, keepdims=True),
                             axis=2, keepdims=True) + 1e-8

        mch_max_candidate_pt = np.max(self.candidate_pt, axis=1, keepdims=True) + 1e-8

        chosen_job_remain_work = np.expand_dims(self.op_match_job_remain_work[self.env_job_idx, self.candidate],
                                                axis=-1) + 1e-8

        true_candidate_pt = self.true_op_pt[self.env_job_idx, self.candidate]
        true_pair_free_time = self._compute_pair_free_time(true_time=True)
        true_due_date = self.true_due_date[:, :, np.newaxis]
        pair_est_lateness = np.maximum(0.0, true_pair_free_time + true_candidate_pt - true_due_date)

        pair_feature_list = [self.candidate_pt,
                             self.candidate_pt / chosen_op_max_pt,
                             self.candidate_pt / mch_max_candidate_pt,
                             self.candidate_pt / max_remain_op_pt,
                             self.candidate_pt / mch_max_remain_op_pt,
                             self.candidate_pt / pair_max_pt,
                             self.candidate_pt / chosen_job_remain_work,
                             self._log1p_scaled(pair_est_lateness)]
        if self.stability_enabled:
            pair_feature_list.append(self._stability_pair_features())

        self.fea_pairs = np.concatenate(
            [item if item.ndim == 4 else item[..., np.newaxis] for item in pair_feature_list],
            axis=-1,
        ).astype(np.float32, copy=False)
        return self.fea_pairs

    # -------------------- masks / logic --------------------

    def update_mch_mask(self):
        self.mch_mask = self.logic_operator(self.remain_process_relation).sum(axis=-1).astype(bool)
        self.delete_mask_fea_m = np.tile(~(np.sum(self.mch_mask, keepdims=True, axis=-1).astype(bool)),
                                         (1, 1, self.mch_fea_dim))
        self.mch_mask[self.multi_env_mch_diag] = 1

    def init_mch_mask(self):
        self.mch_mask = self.logic_operator(self.remain_process_relation).sum(axis=-1).astype(bool)
        self.delete_mask_fea_m = np.tile(~(np.sum(self.mch_mask, keepdims=True, axis=-1).astype(bool)),
                                         (1, 1, self.mch_fea_dim))
        self.mch_mask[self.multi_env_mch_diag] = 1

    def init_op_mask(self):
        self.op_mask = np.full(shape=(self.number_of_envs, self.max_number_of_ops, 3),
                               fill_value=0, dtype=np.float32)
        self.op_mask[self.env_job_idx, self.job_first_op_id, 0] = 1
        self.op_mask[self.env_job_idx, self.job_last_op_id, 2] = 1

    def update_op_mask(self):
        object_mask = np.zeros_like(self.op_mask)
        object_mask[:, :, 2] = self.deleted_op_nodes
        object_mask[:, 1:, 0] = self.deleted_op_nodes[:, :-1]
        self.op_mask = np.logical_or(object_mask, self.op_mask).astype(np.float32)

    def logic_operator(self, x, flagT=True):
        if flagT:
            x = x.transpose(0, 2, 1)
        d1 = np.expand_dims(x, 2)
        d2 = np.expand_dims(x, 1)
        return np.logical_and(d1, d2).astype(np.float32)

    # -------------------- NEW: time override recompute & state rebuild --------------------

    def _recompute_after_time_override(self):
        """
        [FIXED]
        當你覆寫 candidate_free_time / mch_free_time（以及 true_*）之後，
        需要把所有依賴它們的派生量（next_schedule_time、動態遮罩、特徵等）重算一次。
        本函式【嚴格】使用「正規化」時間系統，以匹配 step() 和 construct_mch_features() 的邏輯。
        """
        # ----- next_schedule_time 依據 pair_free_time（正規化）重新計算 -----
        self.pair_free_time = self._compute_pair_free_time()  # [E,J,M]

        schedule_matrix = ma.array(self.pair_free_time, mask=self.candidate_process_relation)
        self.next_schedule_time = np.min(
            schedule_matrix.reshape(self.number_of_envs, -1), axis=1
        ).data  # [E] 這是「正規化的」next_schedule_time

        # ----- 重新計算等待/剩餘等（與 step() 對齊，但不做狀態轉移）-----
        # op 等待時間（正規化）
        self.op_waiting_time = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.op_waiting_time[self.env_job_idx, self.candidate] = \
            (1 - self.mask) * np.maximum(
                np.expand_dims(self.next_schedule_time, axis=1) - self.candidate_free_time, 0
            ) + self.mask * self.op_waiting_time[self.env_job_idx, self.candidate]

        # op 剩餘工作量（正規化）
        self.op_remain_work = np.maximum(self.op_ct - np.expand_dims(self.next_schedule_time, axis=1), 0)

        # 動態 pair 遮罩
        self.dynamic_pair_mask = np.copy(self.candidate_process_relation)
        self.unavailable_pairs = self.pair_free_time > self.next_schedule_time[:, np.newaxis, np.newaxis]
        self.dynamic_pair_mask = np.logical_or(self.dynamic_pair_mask, self.unavailable_pairs)

        # 競爭關係張量與機器遮罩
        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)
        self.update_mch_mask()

        # 機器端可選 job-機器 組數
        self.mch_current_available_jc_nums = np.sum(~self.dynamic_pair_mask, axis=1)  # [E,M]

        # 機器端等待/加工中/剩餘（正規化）
        mch_ref_time = self._machine_reference_at_times(self.next_schedule_time)
        mch_free_duration = np.expand_dims(self.next_schedule_time, axis=1) - mch_ref_time  # [E,M]
        mch_free_flag = mch_free_duration < 0
        self.mch_working_flag = mch_free_flag + 0
        self.mch_waiting_time = (1 - mch_free_flag) * mch_free_duration
        self.mch_remain_work = np.maximum(-mch_free_duration, 0)

        # 重新組裝特徵（內部會進行正規化）
        self.construct_op_features()
        self.construct_mch_features()
        self.construct_pair_features()

    def rebuild_state_from_current(self):
        """
        用於重排：當 orchestrator 覆寫了 ready/machine 可用時間後，呼叫本函式以：
          1) 重算 next_schedule_time / 動態遮罩 / 各種特徵（均為正規化系統）
          2) 以 *目前 env 的內容* 打包出全新的 state（張量）
        回傳：EnvState（欄位與 set_initial_data() 回傳一致）
        """
        self._recompute_after_time_override()

        # 以目前 env 內容更新 self.state（張量）
        self.state.update(self.fea_j, self.op_mask,
                          self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          self.fea_pairs, mode="infer")
        return self.state


