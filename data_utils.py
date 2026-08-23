import numpy as np
import re
from params import configs
import random
import time
import os
import sys

from common_utils import strToSuffix


# ===== new: SD2_instance_generator_resched_ctx.py =====
import numpy as np



# [CHANGED] 支援注入 rng，移除對全域 np.random 的依賴
def sample_job_lengths_with_mixture(n_j, rng, full_length=5):
    """
    Sample per-job operation counts using:
    - 0.5 probability: op count = full_length
    - 0.5 probability: uniform from {1, ..., full_length - 1}
    """
    n_j = int(n_j)
    full_length = int(full_length)
    if full_length <= 1:
        return np.full(shape=(n_j,), fill_value=max(1, full_length), dtype=int)

    choose_full = rng.random(n_j) < 0.5
    sampled_short = rng.integers(1, full_length, size=n_j)
    return np.where(choose_full, full_length, sampled_short).astype(int)


def SD2_instance_generator(config, seed=None, rng=None, mode='uniform'):
    """
    :param config: 超參數
    :param seed:   整數種子碼（可選）
    :param rng:    numpy.random.Generator 物件（可選）。未提供則根據 seed 建立。
    :param mode:   生成模式 'uniform' (預設) 或 'realistic' (仿 vdata)
    :return:
        job_length : 每個 job 的工序數 (shape [J])
        op_pt      : 處理時間矩陣 (shape [N, M])；不相容機台為 0
        op_per_mch : 各工序可用機台數的平均值
    """
    import sys
    import numpy as np

    # [MODIFIED] 優先使用傳入的 rng 物件，否則根據 seed 建立
    if rng is None:
        rng = np.random.default_rng(seed)

    n_j = int(config.n_j)
    n_m = int(config.n_m)
    op_per_job = (n_m if getattr(config, "op_per_job", 0) == 0 else int(config.op_per_job))

    low  = int(config.low)
    high = int(config.high)
    enable_op_mixture = bool(getattr(config, "enable_op_mixture", True))
    if int(op_per_job) == 5 and enable_op_mixture:
        job_length = sample_job_lengths_with_mixture(n_j=n_j, rng=rng, full_length=5)
    else:
        job_length = np.full(shape=(n_j,), fill_value=op_per_job, dtype=int)
    n_op = int(np.sum(job_length))
    
    if mode == 'realistic':
        # --- Realistic Generation (Mimic vdata) ---
        # 1. Flexibility Distribution (Mixed: Dedicated, Partial, Flexible)
        # Dedicated (1 mch): 20%, Partial (2~M/2): 50%, Flexible (M/2~M): 30%
        op_use_mch = np.zeros(n_op, dtype=int)
        
        for i in range(n_op):
            r = rng.random()
            if r < 0.2: # Dedicated (Tight Bottleneck)
                op_use_mch[i] = 1
            elif r < 0.7: # Partial (Standard)
                upper = max(2, int(n_m / 2))
                if upper < 2: upper = 2 
                op_use_mch[i] = rng.integers(2, upper + 1) if n_m >= 2 else 1
            else: # Flexible (Easy)
                lower = int(n_m / 2)
                if lower < 1: lower = 1
                op_use_mch[i] = rng.integers(lower, n_m + 1)

        # 2. Processing Time Distribution (Two-Stage: Op-Base -> Machine-Specific)
        # Using ONLY config.low and config.high for bounds
        base_pt = rng.uniform(low, high, size=n_op)
        
        # Initialize PT matrix
        op_pt = np.zeros((n_op, n_m), dtype=int)
        
        for i in range(n_op):
            compat_mchs = rng.choice(np.arange(n_m), size=op_use_mch[i], replace=False)
            
            # Sigma = 10% ~ 20% of base_pt
            sigma = base_pt[i] * rng.uniform(0.1, 0.2)
            
            for m_idx in compat_mchs:
                raw_pt = rng.normal(base_pt[i], sigma)
                # Clip value within [low, high]
                final_pt = int(max(low, min(high, round(raw_pt))))
                op_pt[i, m_idx] = final_pt

        op_per_mch = float(np.mean(op_use_mch))
        return job_length, op_pt, op_per_mch

    else:
        # --- Original Uniform Generation ---
        data_suffix = getattr(config, "data_suffix", "mix")

        # 相容機台數範圍
        op_per_mch_min = 1
        if data_suffix == "nf":
            op_per_mch_max = 1
        elif data_suffix == "mix":
            op_per_mch_max = n_m
        else:
            op_per_mch_min = int(config.op_per_mch_min)
            op_per_mch_max = int(config.op_per_mch_max)

        if op_per_mch_min < 1 or op_per_mch_max > n_m:
            print(f'Error from Instance Generation: [{op_per_mch_min},{op_per_mch_max}] with num_mch: {n_m}')
            sys.exit(1)

        # [CHANGED] 用 rng.integers（上界不含，所以 +1）
        op_use_mch = rng.integers(low=op_per_mch_min, high=op_per_mch_max + 1, size=n_op)

        op_per_mch = float(np.mean(op_use_mch))

        # [CHANGED] 用 rng.integers 產生處理時間（high+1 使其含上界）
        op_pt = rng.integers(low=low, high=high + 1, size=(n_op, n_m))

        # 將不相容機台設為 0
        for row in range(op_pt.shape[0]):
            mch_num = int(op_use_mch[row])
            if mch_num < n_m:
                inf_pos = rng.choice(np.arange(0, n_m), n_m - mch_num, replace=False)
                op_pt[row][inf_pos] = 0

        return job_length, op_pt, op_per_mch


def matrix_to_text(job_length, op_pt, op_per_mch):
    """
        Convert matrix form of the data into test form
    :param job_length: the number of operations in each job (shape [J])
    :param op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
    :param op_per_mch: the average number of compatible machines of each operation
    :return: the standard text form of the instance
    """
    n_j = job_length.shape[0]
    n_op, n_m = op_pt.shape
    text = [f'{n_j}\t{n_m}\t{op_per_mch}']

    op_idx = 0
    for j in range(n_j):
        line = f'{job_length[j]}'
        for _ in range(job_length[j]):
            use_mch = np.where(op_pt[op_idx] != 0)[0]
            line = line + ' ' + str(use_mch.shape[0])
            for k in use_mch:
                line = line + ' ' + str(k + 1) + ' ' + str(op_pt[op_idx][k])
            op_idx += 1

        text.append(line)

    return text


def text_to_matrix(text):
    """
            Convert text form of the data into matrix form
    :param text: the standard text form of the instance
    :return:  the matrix form of the instance
            job_length: the number of operations in each job (shape [J])
            op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
    """
    n_j = int(re.findall(r'\d+\.?\d*', text[0])[0])
    n_m = int(re.findall(r'\d+\.?\d*', text[0])[1])

    job_length = np.zeros(n_j, dtype='int32')
    op_pt = []

    for i in range(n_j):
        content = np.array([int(s) for s in re.findall(r'\d+\.?\d*', text[i + 1])])
        job_length[i] = content[0]

        idx = 1
        for j in range(content[0]):
            op_pt_row = np.zeros(n_m, dtype='int32')
            mch_num = content[idx]
            next_idx = idx + 2 * mch_num + 1
            for k in range(mch_num):
                mch_idx = content[idx + 2 * k + 1]
                pt = content[idx + 2 * k + 2]
                op_pt_row[mch_idx - 1] = pt

            idx = next_idx
            op_pt.append(op_pt_row)

    op_pt = np.array(op_pt)

    return job_length, op_pt


def generate_due_dates(
    job_length,
    op_pt,
    tightness=1.2,
    due_date_mode='k',
    seed=None,
    noise_level=0.0,
    rng=None,
    return_info=False,
    due_config=None,
    allow_overdue_injection=True,
):
    """
    Simplified Due Date Generation.
    """
    n_j = job_length.shape[0]
    n_m = op_pt.shape[1]
    
    if rng is not None:
        pass # Use provided rng
    elif seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random
    
    # Calculate total work per job
    job_work = np.zeros(n_j)
    op_idx = 0
    for j in range(n_j):
        for _ in range(job_length[j]):
            pt_row = op_pt[op_idx]
            compat_pt = pt_row[pt_row > 0]
            if len(compat_pt) > 0:
                job_work[j] += np.mean(compat_pt)
            op_idx += 1

    def maybe_inject_range3_overdue(due_dates, due_range):
        from params import configs
        cfg = due_config if due_config is not None else configs
        if not allow_overdue_injection:
            return due_dates
        prob = float(getattr(cfg, "ll_range3_overdue_prob", 0.0))
        if prob <= 0.0 or n_j <= 0:
            return due_dates
        draw = float(rng.random()) if hasattr(rng, "random") else float(rng.rand())
        if draw >= prob:
            return due_dates
        due_dates = np.asarray(due_dates, dtype=float).copy()
        factor_low = float(getattr(cfg, "ll_range3_overdue_factor_low", -1.5))
        factor_high = float(getattr(cfg, "ll_range3_overdue_factor_high", -0.7))
        lo = float(min(factor_low, factor_high))
        hi = float(max(factor_low, factor_high))
        frac_low = float(getattr(cfg, "ll_range3_overdue_job_frac_low", 0.01))
        frac_high = float(getattr(cfg, "ll_range3_overdue_job_frac_high", 0.20))
        frac_lo = max(0.0, min(frac_low, frac_high))
        frac_hi = max(frac_lo, max(frac_low, frac_high))
        frac = float(rng.uniform(frac_lo, frac_hi)) if frac_hi > frac_lo else frac_hi
        jobs_per_instance = int(np.ceil(float(n_j) * frac))
        jobs_per_instance = max(1, min(int(jobs_per_instance), int(n_j)))
        if hasattr(rng, "choice"):
            job_ids = rng.choice(np.arange(n_j), size=jobs_per_instance, replace=False)
        else:
            job_ids = np.random.choice(np.arange(n_j), size=jobs_per_instance, replace=False)
        for jid in job_ids:
            factor = float(rng.uniform(lo, hi))
            due_dates[int(jid)] = factor * float(due_range)
        return due_dates

    if due_date_mode == 'range':
        # Custom range mode: Uniform(-a, a), a = due_range_scale * n_j * mean_pt.
        from params import configs
        cfg = due_config if due_config is not None else configs
        mean_pt = (float(cfg.low) + float(cfg.high)) / 2.0
        due_range = float(getattr(cfg, "ll_due_range_scale", 0.7)) * n_j * mean_pt
        return rng.uniform(-due_range, due_range, size=n_j)

    if due_date_mode == 'range3':
        # One instance is either:
        # loose=[0.3a,U*a], mixed=[0.1a,U*a], tight=[-0.1a,U*a],
        # where U is ll_due_range_upper_factor and
        # a = due_range_scale * n_j * mean_pt.
        from params import configs
        cfg = due_config if due_config is not None else configs
        mean_pt = (float(cfg.low) + float(cfg.high)) / 2.0
        due_range = float(getattr(cfg, "ll_due_range_scale", 0.7)) * n_j * mean_pt
        upper_factor = float(getattr(cfg, "ll_due_range_upper_factor", 1.2))
        loose_low = float(getattr(cfg, "ll_due_range_loose_low_factor", 0.3))
        mixed_low = float(getattr(cfg, "ll_due_range_mixed_low_factor", 0.1))
        tight_low = float(getattr(cfg, "ll_due_range_tight_low_factor", -0.1))
        ranges = ((tight_low * due_range, upper_factor * due_range),
                  (mixed_low * due_range, upper_factor * due_range),
                  (loose_low * due_range, upper_factor * due_range))
        idx = int(rng.integers(0, len(ranges))) if hasattr(rng, "integers") else int(rng.randint(0, len(ranges)))
        low, high = ranges[idx]
        due_dates = rng.uniform(low, high, size=n_j)
        return maybe_inject_range3_overdue(due_dates, due_range)

    if due_date_mode in ('range3_loose', 'range3_mixed', 'range3_tight'):
        from params import configs
        cfg = due_config if due_config is not None else configs
        mean_pt = (float(cfg.low) + float(cfg.high)) / 2.0
        due_range = float(getattr(cfg, "ll_due_range_scale", 0.7)) * n_j * mean_pt
        upper_factor = float(getattr(cfg, "ll_due_range_upper_factor", 1.2))
        loose_low = float(getattr(cfg, "ll_due_range_loose_low_factor", 0.3))
        mixed_low = float(getattr(cfg, "ll_due_range_mixed_low_factor", 0.1))
        tight_low = float(getattr(cfg, "ll_due_range_tight_low_factor", -0.1))
        ranges = {
            'range3_loose': (loose_low * due_range, upper_factor * due_range),
            'range3_mixed': (mixed_low * due_range, upper_factor * due_range),
            'range3_tight': (tight_low * due_range, upper_factor * due_range),
        }
        low, high = ranges[due_date_mode]
        due_dates = rng.uniform(low, high, size=n_j)
        return maybe_inject_range3_overdue(due_dates, due_range)

    if due_date_mode == 'normal_only':
        from params import configs
        cfg = due_config if due_config is not None else configs
        k_normal_low = float(getattr(cfg, "hl_due_date_k_normal_low", 4.0))
        k_normal_high = float(getattr(cfg, "hl_due_date_k_normal_high", 7.0))
        k_factors = rng.uniform(k_normal_low, k_normal_high, size=n_j)
        return job_work * k_factors

    if due_date_mode == 'mix_urgent_normal':
        from params import configs
        cfg = due_config if due_config is not None else configs
        urgent_prob = float(getattr(cfg, "hl_due_date_urgent_prob", 0.3))
        k_urgent_low = float(getattr(cfg, "hl_due_date_k_urgent_low", 1.5))
        k_urgent_high = float(getattr(cfg, "hl_due_date_k_urgent_high", 2.5))
        k_normal_low = float(getattr(cfg, "hl_due_date_k_normal_low", 4.0))
        k_normal_high = float(getattr(cfg, "hl_due_date_k_normal_high", 7.0))
        
        is_urgent = rng.uniform(0.0, 1.0, size=n_j) < urgent_prob
        k_urgent = rng.uniform(k_urgent_low, k_urgent_high, size=n_j)
        k_normal = rng.uniform(k_normal_low, k_normal_high, size=n_j)
        k_factors = np.where(is_urgent, k_urgent, k_normal)
        due_dates = job_work * k_factors
        if return_info:
            return due_dates, {
                "is_urgent": np.asarray(is_urgent, dtype=bool),
                "due_date_k": np.asarray(k_factors, dtype=float),
                "job_work": np.asarray(job_work, dtype=float),
            }
        return due_dates

    # Default 'k' Mode (Individual) with constant tightness.
    k_factors = np.full(n_j, tightness)
    due_dates = job_work * k_factors
    if return_info:
        return due_dates, {
            "is_urgent": np.zeros(n_j, dtype=bool),
            "due_date_k": np.asarray(k_factors, dtype=float),
            "job_work": np.asarray(job_work, dtype=float),
        }
    return due_dates


def load_data_from_files(directory):
    """
        load all files within the specified directory
    :param directory: the directory of files
    :return: a list of data (matrix form) in the directory
    """
    if not os.path.exists(directory):
        return [], []

    dataset_job_length = []
    dataset_op_pt = []
    for root, dirs, files in os.walk(directory):
        # sort files by index
        files.sort(key=lambda s: int(re.findall("\d+", s)[0]))
        files.sort(key=lambda s: int(re.findall("\d+", s)[-1]))
        for f in files:
            # print(f)
            g = open(os.path.join(root, f), 'r').readlines()
            job_length, op_pt = text_to_matrix(g)
            dataset_job_length.append(job_length)
            dataset_op_pt.append(op_pt)
    return dataset_job_length, dataset_op_pt


def pack_data_from_config(data_source, test_data):
    """
        load multiple data (specified by the variable 'test_data')
        of the specified data source.
    :param data_source: the source of data (SD1/SD2/BenchData)
    :param test_data: the list of data's name
    :return: a list of data (matrix form) and its name
    """
    data_list = []
    for data_name in test_data:
        data_path = f'./data/{data_source}/{data_name}'
        data_list.append((load_data_from_files(data_path), data_name))
    return data_list


def generate_data_to_files(seed, directory, config):
    """
        Generate data and save it to the specified directory
    :param seed: seed for data generation
    :param directory: the directory for saving files
    :param config: other parameters related to data generation
    """
    n_j = config.n_j
    n_m = config.n_m
    source = config.data_source
    batch_size = config.data_size
    data_suffix = config.data_suffix

    suffix = strToSuffix(data_suffix)
    low = config.low
    high = config.high

    filename = '{}x{}{}'.format(n_j, n_m, suffix)
    np.random.seed(seed)
    random.seed(seed)

    print("-" * 25 + "Data Setting" + "-" * 25)
    print(f"seed : {seed}")
    print(f"data size : {batch_size}")
    print(f"data source: {source}")
    print(f"filename : {filename}")
    print(f"processing time : [{low},{high}]")
    print(f"mode : {data_suffix}")
    print("-" * 50)

    path = directory + filename

    if (not os.path.exists(path)) or config.cover_data_flag:
        if not os.path.exists(path):
            os.makedirs(path)

        for idx in range(batch_size):
            if source == 'SD2':
                job_length, op_pt, op_per_mch = SD2_instance_generator(config=config)

                lines_doc = matrix_to_text(job_length, op_pt, op_per_mch)

                doc = open(
                    path + '/' + filename + '_{}.fjs'.format(str.zfill(str(idx + 1), 3)),
                    'w')
                for i in range(len(lines_doc)):
                    print(lines_doc[i], file=doc)
                doc.close()
    else:
        print("the data already exists...")


class CaseGenerator:
    """

        the generator of SD1 data (imported from "songwenas12/fjsp-drl"),
        used for generating training instances

        Remark: the validation and testing intances of SD1 data are
        imported from "songwenas12/fjsp-drl"
    """

    def __init__(self, job_init, num_mas, opes_per_job_min, opes_per_job_max, nums_ope=None, path='./  ',
                 flag_same_opes=True, flag_doc=False):
        # n_i
        self.str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
        if nums_ope is None:
            nums_ope = []
        self.flag_doc = flag_doc  # Whether save the instance to a file
        self.flag_same_opes = flag_same_opes
        self.nums_ope = nums_ope
        self.path = path  # Instance save path (relative path)
        self.job_init = job_init
        self.num_mas = num_mas

        self.mas_per_ope_min = 1  # The minimum number of machines that can process an operation
        self.mas_per_ope_max = num_mas

        self.opes_per_job_min = opes_per_job_min  # The minimum number of operations for a job
        self.opes_per_job_max = opes_per_job_max

        self.proctime_per_ope_min = 1  # Minimum average processing time
        self.proctime_per_ope_max = 20

        self.proctime_dev = 0.2

    def get_case(self, idx=0):
        """
        Generate FJSP instance
        :param idx: The instance number
        """
        self.num_jobs = self.job_init
        if not self.flag_same_opes:
            self.nums_ope = [random.randint(self.opes_per_job_min, self.opes_per_job_max) for _ in range(self.num_jobs)]
        self.num_opes = sum(self.nums_ope)
        self.nums_option = [random.randint(self.mas_per_ope_min, self.mas_per_ope_max) for _ in range(self.num_opes)]
        self.num_options = sum(self.nums_option)

        self.ope_ma = []
        for val in self.nums_option:
            self.ope_ma = self.ope_ma + sorted(random.sample(range(1, self.num_mas + 1), val))
        self.proc_time = []

        self.proc_times_mean = [random.randint(self.proctime_per_ope_min, self.proctime_per_ope_max) for _ in
                                range(self.num_opes)]
        for i in range(len(self.nums_option)):
            low_bound = max(self.proctime_per_ope_min, round(self.proc_times_mean[i] * (1 - self.proctime_dev)))
            high_bound = min(self.proctime_per_ope_max, round(self.proc_times_mean[i] * (1 + self.proctime_dev)))
            proc_time_ope = [random.randint(low_bound, high_bound) for _ in range(self.nums_option[i])]
            self.proc_time = self.proc_time + proc_time_ope

        self.num_ope_biass = [sum(self.nums_ope[0:i]) for i in range(self.num_jobs)]
        self.num_ma_biass = [sum(self.nums_option[0:i]) for i in range(self.num_opes)]
        line0 = '{0}\t{1}\t{2}\n'.format(self.num_jobs, self.num_mas, self.num_options / self.num_opes)
        lines_doc = []
        lines_doc.append('{0}\t{1}\t{2}'.format(self.num_jobs, self.num_mas, self.num_options / self.num_opes))
        for i in range(self.num_jobs):
            flag = 0
            flag_time = 0
            flag_new_ope = 1
            idx_ope = -1
            idx_ma = 0
            line = []
            option_max = sum(self.nums_option[self.num_ope_biass[i]:(self.num_ope_biass[i] + self.nums_ope[i])])
            idx_option = 0
            while True:
                if flag == 0:
                    line.append(self.nums_ope[i])
                    flag += 1
                elif flag == flag_new_ope:
                    idx_ope += 1
                    idx_ma = 0
                    flag_new_ope += self.nums_option[self.num_ope_biass[i] + idx_ope] * 2 + 1
                    line.append(self.nums_option[self.num_ope_biass[i] + idx_ope])
                    flag += 1
                elif flag_time == 0:
                    line.append(self.ope_ma[self.num_ma_biass[self.num_ope_biass[i] + idx_ope] + idx_ma])
                    flag += 1
                    flag_time = 1
                else:
                    line.append(self.proc_time[self.num_ma_biass[self.num_ope_biass[i] + idx_ope] + idx_ma])
                    flag += 1
                    flag_time = 0
                    idx_option += 1
                    idx_ma += 1
                if idx_option == option_max:
                    str_line = " ".join([str(val) for val in line])
                    lines_doc.append(str_line)
                    break
        job_length, op_pt = text_to_matrix(lines_doc)
        if self.flag_doc:
            if not os.path.exists(self.path):
                os.makedirs(self.path)
            # doc = open(
            #     self.path + '/' + '{0}x{1}_{2}.fjs'.format(self.num_jobs, self.num_mas, str.zfill(str(idx + 1), 3)),
            #     'w')
            doc = open(self.path + f'/{self.str_time}.txt', 'a')
            # doc = open(self.path + f'/ours.txt', 'a')
            for i in range(len(lines_doc)):
                print(lines_doc[i], file=doc)
            doc.close()

        return job_length, op_pt, self.num_options / self.num_opes


def main():
    if configs.data_type == 'test':
        generate_data_to_files(configs.seed_datagen,
                                   f'./data/{configs.data_source}/',
                               configs)
    elif configs.data_type == 'vali':
        # generate validation instances
        generate_data_to_files(configs.seed_train_vali_datagen,
                                   f'./data/data_train_vali/{configs.data_source}/',
                               configs)
    else:
        print(f'Error from Instance Generation: incorrect data type {configs.data_type}')
        sys.exit()


if __name__ == '__main__':
    main()
    print("success!")
