# Lower-Level PPO Test Runbook

本文件固定舊 PPO 與新低層 PPO 的測試流程。之後執行測試前，先檢查既有 CSV；只有缺少的模型、scenario 或 seed 才補跑。

## Models

- Old reference PPO: `trained_weights\lower_level\ll_u1030_esttd_odprog_ptscale.pth`
- Current mk3 PPO: `trained_weights\lower_level\ll_fresh100_nostab_mk3_20_30.pth`
- Old dynamic reference table: `test_results\lower_level\lower_ppo_dynamic_comparison.csv`

## Static Test

入口固定使用 `evaluate_range_due_test_batch.py`。

```text
python evaluate_range_due_test_batch.py --config yaml_config\train_ll_fresh100_nostab_mk3_20_30.yml
python evaluate_range_due_test_batch.py --config yaml跑不同種子碼\train_ll_u1030_esttd_odprog_ptscale.yml
```

測試資料固定使用 `instances\or_instances_uniform_test_30_50_due_scaled`，包含：

- `30x5`, `40x5`, `50x5`
- `loose`, `mixed`, `tight`
- 共 9 組 scale/due cases

每個 instance 的 sample 次數由 YAML 的 `eval_runs_per_instance` 控制；沒有設定時目前預設為 10。比較時兩個模型必須使用相同 instance root、sample 次數與 evaluation seed。

## Dynamic Test

入口固定使用 `hrl_main.py`，基準 YAML 使用：

`yaml跑不同種子碼\eval_baseline_seed1_greedy_cadence1_1run.yml`

每次執行以命令列覆寫低層模型與動態條件：

```text
python hrl_main.py --config yaml跑不同種子碼\eval_baseline_seed1_greedy_cadence1_1run.yml --ll_ppo_model_path MODEL --hl_gate_policy cadence --hl_gate_cadence 1 --hl_gate_decision_interval 2 --event_seed SEED --hl_env_scenario SCENARIO --ll_eval_action_selection greedy --main_sample_runs 1 --eval_runs_per_instance 1 --disable_main_baseline true --plot_run_name RUN_NAME
```

固定比較條件：

- gate policy: `cadence`
- gate cadence: `1`
- high-level decision interval: `2`
- low-level action selection: `greedy`
- sample runs: `1`
- scenarios: `urgent`, `burst_cluster`
- seeds: `1`, `2`, `3`

`baseline_cadence` 不是 `params.py` 的命令列參數；本測試停用 main baseline，因此不要嘗試用它覆寫 gate cadence。真正控制本測試 gate 的參數是 `hl_gate_policy` 與 `hl_gate_cadence`。

## Existing Data Check

執行前先檢查：

1. dynamic comparison CSV 是否已有該模型與 case。
2. 該 case 的 log 是否包含 `Run 01/1 env_seed=... | MK=... | TD=...` final summary。
3. static summary CSV 是否已有該模型的九組 scale/due 結果。
4. reference old PPO 若已存在於 `lower_ppo_dynamic_comparison.csv`，直接沿用，不重跑。

本次測試的既有 reference 已包含 `urgent-seed1~3` 與 `burst_cluster-seed1~3`。本次 mk3 動態原始 log 位於：

`test_results\lower_level\mk3_vs_old_dynamic_20260824_232618`

本次 static summary 位於：

- Old PPO: `test_results\lower_level\range_due_test_ll_u1030_esttd_odprog_ptscale_sample10_20260824_232234\232234_summary_by_scale.csv`
- mk3: `test_results\lower_level\range_due_test_ll_fresh100_nostab_mk3_20_30_sample10_20260824_232104\232104_summary_by_scale.csv`

本次已產生的比較檔：

- `test_results\lower_level\lower_ppo_dynamic_comparison_old_mk3.csv`
- `test_results\lower_level\lower_ppo_dynamic_comparison_old_mk3_details.csv`
- `test_results\lower_level\lower_ppo_static_comparison_old_mk3.csv`

本次動態批次中，舊 PPO 沿用既有 `lower_ppo_dynamic_comparison.csv`，沒有重跑；只有 mk3 缺少的六個 scenario/seed run 被執行。

## Comparison CSV

使用 `analysis\compare_lower_ppo_old_mk3.py` 產生：

- `lower_ppo_dynamic_comparison_old_mk3.csv`: MK / TD compact table
- `lower_ppo_dynamic_comparison_old_mk3_details.csv`: dynamic MK/TD、release、flip、MChg
- `lower_ppo_static_comparison_old_mk3.csv`: 9 組 static MK / TD

範例：

```text
python analysis\compare_lower_ppo_old_mk3.py --old-dynamic test_results\lower_level\lower_ppo_dynamic_comparison.csv --dynamic-root test_results\lower_level\mk3_vs_old_dynamic_20260824_232618 --old-static test_results\lower_level\range_due_test_ll_u1030_esttd_odprog_ptscale_sample10_20260824_232234\232234_summary_by_scale.csv --mk3-static test_results\lower_level\range_due_test_ll_fresh100_nostab_mk3_20_30_sample10_20260824_232104\232104_summary_by_scale.csv --output-dir test_results\lower_level
```

只有在 reference 或新模型資料缺少時才重新執行測試；不要因為要比較新模型而重跑已存在且條件相同的舊 PPO。
