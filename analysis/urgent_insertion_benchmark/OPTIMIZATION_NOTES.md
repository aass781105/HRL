# 固定 Backbone 插單方法備忘

## 共同條件

- 這是獨立的急單插入 benchmark，不是 `hrl_main.py` 的動態事件環境。
- 由 reference PPO 建立共同的舊排程 Backbone。
- 舊工序的 machine assignment 與 machine queue 相對順序固定；已開始工序鎖定，future 舊工序只能延後。
- 新工序可插入 future queue 的合法位置，目標為 `0.5 * MK + 0.5 * TD`。
- 目前正式保留的方法只包含下列四個；歷史實驗方法不再由程式提供。

## 正式方法

| 方法 | 定位 | 主要作法 |
|---|---|---|
| `inc_all` | 即時性優先 | 使用增量 evaluator，在所有合法位置逐步插入新工序。 |
| `inc_dual_local` | 品質與時間平衡 | 比較有／無 lookahead 的增量搜尋，再對新工序做 restricted local relocation。 |
| `greedy_insertion` | 品質優先 | 使用預設、反向與固定 seed 洗牌的工單順序，再做 restricted local relocation。 |
| `frontier2` | Beam Search | 跨工單保留 width=2 的 frontier，避免只保留單一路徑。 |

所有方法都透過完整 evaluator 做最終驗證，並保證不改動舊工序的 machine assignment、相對順序與鎖定前綴。

## 共用模組

- `optimize_insertion.py`：完整 evaluator 的加速版本與四方法的 benchmark 入口。
- `incremental_evaluation.py`：新工序單調延遲傳播的增量 evaluator。
- `insertion_search_variants.py`：四個正式方法的 dispatch 與 local/frontier 搜尋。
- `run_urgent_insertion_benchmark.py`：統一產生案例、執行四個插入方法與兩個 PPO 對照、輸出 CSV 與甘特圖。
- `test_optimization.py`：evaluator、cycle、locked operation、backbone 與增量結果測試。

## 測試與輸出

預設 benchmark 使用 50 個初始工單、新工單數 5/10/15/20，且每個 case 固定抽樣 `alpha ~ Uniform(0.5, 1.0)` 與 `K ~ Uniform(7, 10)`。新工單 due date 為 `t_cut + alpha * (initial_MK - t_cut) + K * total_work`；目前 `t_cut=0`。歷史 urgent/normal 模式可用 `--due-mode legacy_k --random-cases` 重現。正式結果輸出至 `analysis_results/`，歷史結果不會被重新標記或覆蓋。

執行四個方法：

```powershell
"C:\Users\123\anaconda3\envs\newest_environment\python.exe" analysis\urgent_insertion_benchmark\optimize_insertion.py --methods inc_all inc_dual_local greedy_insertion frontier2
```
