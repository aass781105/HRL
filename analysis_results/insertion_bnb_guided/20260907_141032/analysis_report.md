# 一小時 Branch-and-Bound 與插單演算法副本改善

## 執行條件

- 案例：seed 3，初始 50 jobs，新增 5 jobs，Normal。
- k = 2.8545909273354217，t_cut = 264.571195。
- 初始排程由 referencePPO.pth 產生；初始 MK = 1564，舊工單 TD = 182.550256。
- 目標固定為 0.5 MK + 0.5 total TD。
- 固定舊工序機台與相對順序，保留已開始工序；舊 future OP 不能早於原開始時間，只能維持或延後。
- 比較範圍是同一組生成資料、同一個初始排程；沒有拿不同案例的數據混合比較。

## 結果

| 方法 | MK | 舊工單 TD | 新工單 TD | 總 TD | 求解秒數 |
|---|---:|---:|---:|---:|---:|
| 原 inc_multistart_local | 1803 | 1634.39 | 366.81 | 2001.20 | 1.858 |
| Branch-and-Bound，一小時 | 1793 | 1624.67 | 335.81 | 1960.47 | 3601.948 |
| 副本：單工序搬移改查所有位置 | 1803 | 1634.39 | 366.81 | 2001.20 | 2.925 |
| 副本：所有位置 + suffix Beam-3 + 再搬移 | 1788 | 1530.67 | 264.16 | 1794.83 | 5.628 |

所有上述插單解的舊 Flip、舊 MChg 都為 0，已透過機台與 queue 不變量核對。

B&B 搜尋本身為 3600.060 秒，另需 1.888 秒建立初始 incumbent。表格包含這個 incumbent 時間，不含資料生成與繪图。啟發式表格是 B&B 結束後重新測得的時間。

完整精度比較位於同資料夾的 target_with_bnb.csv。

## B&B 找到了什麼

共檢查 2,739,426 個候選分支、拜訪 59,384 個節點，以下界剪枝 1,989,448 次。約第 708.6 秒找到唯一一次 incumbent 改善，此後至一小時上限沒有更好的完整解。

總 TD 比原方法少 40.724852（約 2.04%），MK 少 10；目標值由 1902.099594 降至 1876.737168。

這是一個找到較好可行解但尚未完成窮舉的結果，optimality_proven = false。不能將 1960.47 當作最佳插入 TD，也不能認為一小時沒有繼續改善就代表無改善空間。

下列 job ID、OP index 與 machine ID 均沿用 CSV 的零起算編號。

| 工單 | 原完成時間 | B&B 完成時間 | TD 改善（正為變好） |
|---|---:|---:|---:|
| 新 job 54 | 1196 | 1132 | +64 |
| 新 job 52 | 847 | 868 | -21 |
| 新 job 53 | 1243 | 1255 | -12 |
| 舊 job 49 | 1079 | 1091 | -12 |
| 舊 job 41 | 1731 | 1721 | +10 |
| 舊 job 42 | 1680 | 1670 | +10 |

新工單總 TD 淨減 31，舊工單總 TD 淨減 9.724852。不是每張單都改善，而是整體取捨較好。

B&B 同時改動多個新工序的機台與位置。例如新 job 54 的 OP 2 由 machine 2 移至 machine 1，最後 OP 4 由 machine 0 移至 machine 3；其他新單也調整位置，才能形成完整較佳排程。逐 OP 記錄在 B&B 輸出資料夾的 new_operation_comparison.csv，逐 job 記錄在 job_comparison.csv。

## 為什麼原方法會卡住

原版先以數種插單順序建立解，接著做兩輪單一新工序 relocation；每次 relocation 使用約 12 個位置的 shortlist（另保留機台多樣性），且只接受立刻改善完整目標值的移動。

本次做了可對照的測試：將 relocation 改為檢查所有合法位置，依然完全不改善。這表示在這個 incumbent 上，單一工序搬移的可改善方向已經耗盡，不能只歸咎於 shortlist 漏掉好位置。

因此副本擴大的是「一起變動哪些工序」：把同一新 job 的最後兩個、最後三個，或整張新 job 的工序移除，以 Beam-3 保留多種部分插入方案，再以完整結果判斷接受與否。聯合調整後，另外做一輪單工序 relocation，利用新產生的改善空間。

這不是直接把 B&B 解硬塞進演算法；副本没有讀取 B&B 的機台指派、特定 job ID 或最佳排程。B&B 的結果只提供了目前解仍可改善的證據。

## 副本改善的具體來源

在目標案例中，單工序全位置搜尋仍為 Obj 1902.099594。聯合重建後接受了：

1. 新 job 52 後兩個工序重建，Obj 降至 1895.278278。
2. 新 job 50 後兩個工序重建，Obj 降至 1890.540287。
3. 新 job 51 整張重建，Obj 降至 1890.040287。
4. 再做 relocation，包含 job 54 的最後工序與 job 53 的 OP 3，最終 Obj 降至 1791.415852。

新 job 54 的最後工序原為 machine 0、1158～1196，改為 machine 3、1060～1110。加工時間從 38 增至 50，但開始時間提早 98，使完工仍提早 86，TD 也少 86。新 job 52 完工由 847 提早至 782，TD 由 23.64 降至 0。

舊 job 13、29、32 各提早完成 22，job 41、42 各提早 15。這些「提早」是相對於原插單結果，並未讓舊工序早於原始 backbone 開始時間。亦有少數變差，例如舊 job 49 與新 job 53 的 TD 各增加 7。

總計舊 TD 減少 103.724852、新 TD 減少 102.642631；總 TD 減少約 206.37（10.31%），MK 減少 15，目標值改善約 5.82%。

## 其他案例驗證

使用 seed 1、2、4、5（不包含目標 seed 3），各插入 1、3、5 jobs，分 Normal 與 Urgent，共 24 題。

| 方法 | 平均 MK | 平均 TD | 平均秒數 | 目標值改善／持平／變差 |
|---|---:|---:|---:|---|
| 原版 | 1705.38 | 920.68 | 0.720 | 基準 |
| 全位置 relocation | 1704.58 | 911.28 | 1.391 | 6／18／0 |
| 全位置 + suffix Beam-3 | 1697.88 | 889.14 | 2.555 | 13／11／0 |

完整副本平均 TD 減少約 3.43%，平均耗時約為原版 3.55 倍。目標值不變差是因為保留原解，只有完整目標更好的候選才會被接受；這不等於所有案例的 TD 單項都必然下降。

分插入數與 Due 的結果另存 grouped_summary.csv，逐實例結果在 comparison.csv。交叉測試當時 B&B 仍在執行，時間可能受併行負載影響；上方目標案例的時間已在 B&B 結束後重測。此為小規模驗證，尚不能推論所有環境都會有同等改善。

## 檔案與使用方式

- 原版：analysis/urgent_insertion_benchmark/insertion_search_variants.py，完全未更動。
- 改進副本：analysis/urgent_insertion_benchmark/insertion_search_variants_bnb_guided.py。
- 入口：solve_improved(initial, seed, extra_seconds=10.0, joint=True)，回傳 (solution, trace)。solution 為 (state, evaluation)。
- extra_seconds 是完成原版求解後的額外改善時間預算；joint=False 可單測所有位置 relocation。
- 目標案例測試：python analysis/urgent_insertion_benchmark/test_bnb_guided.py --target-only。
- 24 題測試：python analysis/urgent_insertion_benchmark/test_bnb_guided.py --seeds 1 2 4 5 --new-jobs 1 3 5。
- 一小時 B&B：python analysis/urgent_insertion_benchmark/branch_and_bound_insertion.py --time-limit 3600。
- B&B 結果：analysis_results/urgent_insertion_branch_and_bound/20260907_115833/。
- 24 題結果：analysis_results/insertion_bnb_guided/20260907_111444/。
- 目標案例獨立重測：analysis_results/insertion_bnb_guided/20260907_141032/。

## 驗證紀錄

- 5 個小型案例以完整窮舉對照 B&B，最佳值一致，並核對每個部分解的下界未高估。
- B&B 最終 CSV 還原後，逐 OP 開始與結束時間、最終 TD 與完整 evaluator 一致。
- 所有副本結果核對完整 OP 覆蓋、舊機台不變、舊相對順序不變及 full evaluator 一致。
- 新增程式通過 Python 語法檢查；git diff --check 通過。
- 原版檔案 SHA256 執行前後一致：2887f04ea59eaebb963c5d33b8c09e514770ca7722267da2511de9cd40ad1fb2。

目前建議把此副本視為額外花數秒換品質的候選，保留原版作為較快的選項。尚未替換正式方法，也未自動 commit。
