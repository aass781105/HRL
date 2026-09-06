# 上層插單／重排動作設計討論

## 1. 目前已確認的狀態

- 穩定性 PPO 暫時不納入目前的動態實驗與上層訓練。
- 下層先使用目前非穩定性版本的 reference PPO；穩定性 state、flip reward、machine-change reward 都不列入本階段結論。
- `hrl_main.py` 目前的上層 gate action 是二元動作：
  - `HOLD`：不釋放、不重排，環境繼續推進。
  - `RELEASE`：釋放 buffer，觸發一次完整的下層重排。
- 目前尚未有獨立的 `INSERT` action，也尚未有真正只排新工單的插單下層。

本文件只記錄設計方向與待確認事項，不代表程式已完成修改。

## 2. 提議的三種上層動作

將目前二元 gate 擴充為三元 gate：

```text
HOLD       = 暫不處理目前 buffer
INSERT     = 保留既有未來排程，只將待處理的新工單插入可行位置
RESCHEDULE = 將可重排的舊工單與新工單交給下層 PPO，重新建立子問題排程
```

這裡的 `INSERT` 不是把一筆工單加入資料結構就結束，而是必須產生一個可執行的完整排程結果。至少要滿足：

- 已完成工序不可被修改。
- 目前正在加工的工序與其機台占用區間不可被修改。
- 舊工單未來已排定的工序在 `INSERT` 下保持不變。
- 新工單的工序要滿足前後工序 precedence。
- 同一機台的工序不可重疊。
- 若插入的是機台空檔，必須明確計算空檔的起訖與可容納時間。

`RESCHEDULE` 才允許重新選擇舊工單未來工序的機台與順序。這是兩種動作最重要的語意差異。

## 3. 這個方向是否合理

方向合理，而且比讓上層只有 `HOLD/RELEASE` 更接近實際生產決策：

- 新工單少量到達、現有排程仍健康時，`INSERT` 可避免不必要的全局重排。
- 新工單造成瓶頸、沒有可用空檔或現有排程已失去可行性時，`RESCHEDULE` 才有必要。
- `HOLD` 保留延後處理的選項，避免每次 arrival 都強制產生排程變更。
- 上層學到的是「要不要干預，以及採取哪一種干預」，而不是只能學習是否完整重排。

但新增 action 不會自動帶來改善。若 `INSERT` 的可行性、失敗處理或下層排程器沒有先定義清楚，上層可能只是學到一個不穩定的 fallback 規則。

## 4. 與目前下層 PPO 的相容性

目前下層排程流程主要是對 operation-machine pair 逐步選擇，且現行設計偏向 append-only；這不等於可以直接把新工單插入既有 machine queue 的中間空檔。

因此有兩種不同實作方向：

### 4.1 專用插單排程器，建議先做

先使用一個明確的 insertion heuristic：

1. 固定舊工單的 future schedule。
2. 掃描新工單每個 operation 可用機台的空檔。
3. 依 precedence 與 machine availability 找最早可行位置。
4. 若多個位置可行，使用固定規則選擇，例如最早完成時間或最小增加 tardiness。
5. 輸出完整排程與插單失敗原因。

這個方法的優點是能先驗證「插單這個動作本身是否有價值」，不會同時混入另一個 PPO 尚未收斂的因素。

### 4.2 專用插單 PPO

若 heuristic 已證明插單有價值，再建立獨立的 `insertPPO`。它的動作空間與完整重排 PPO 不必相同，因為：

- `RESCHEDULE` 可改動舊工單 future operation。
- `INSERT` 只決定新工單 operation 的機台與位置。
- 兩者看到的合法 candidate 集合、machine calendar 與 action mask 不同。

不建議一開始直接讓同一個 lower PPO 同時負責兩種語意，否則難以判斷退化來自 action mode、state mask 還是 PPO 訓練本身。

## 5. 插單的時間與排程定義

每次上層決策時，應先固定同一個動態快照：

```text
current_time
machine calendar
running operations
old future schedule
currently buffered jobs
new arrival batch
```

`INSERT` 的第一版建議採以下規則：

- 舊工單已排定的 future operation 不移動。
- 目前 buffer 中所有尚未處理的新工單一起嘗試插入，而不是只處理最後一批 arrival。
- 新工單在每台可用機台的 future calendar 中尋找可行空檔。
- 找不到完整可行插入位置時，回傳 `INSERT_FAIL`，不可靜默改成 `RESCHEDULE`。
- `INSERT_FAIL` 的後續行為另行定義，可以是保持 buffer 等待，也可以讓上層在下一個決策點選 `RESCHEDULE`。

「失敗後自動重排」雖然能增加系統完成率，但會讓 `INSERT` 實際執行成 `RESCHEDULE`，造成 action label 與實際行為不一致；第一版不建議靜默 fallback。

## 6. 上層需要的資訊

目前上層已經有 buffer、WIP、slack、machine load 等摘要，但要區分 `INSERT` 與 `RESCHEDULE`，至少要能觀察插單是否可行。建議先加入或確認下列摘要：

- `insertable_job_count`：目前至少有一個完整可行插入方案的 buffer job 數。
- `insertable_op_count`：可被插入的 operation 數量。
- `available_insert_gap`：目前可用於插單的總空檔容量，或經過固定尺度化的容量摘要。
- `insert_failure_count`：最近一次或目前快照中無法插入的工單數。
- `buffer_work` 與 `wip_work`：判斷插入負荷與現有在製負荷。

若暫時不增加 state，也必須在環境內使用 action mask 禁止明知不可行的 `INSERT`。否則 PPO 會把不可行 action 的低 reward 誤解成一般策略效果。

這些是插單可行性資訊，不是穩定性 PPO state；本階段不需要重新啟用 stability state。

## 7. Reward 與比較方式

目前先不加入穩定性 reward。第一版應維持相同的 MK/TD 目標，並分開記錄：

- `HOLD`、`INSERT`、`RESCHEDULE` 的執行次數。
- `INSERT` 成功與失敗次數。
- 每次動作後的 MK、TD 與最終 MK、TD。
- buffer 累積量與等待時間。
- `INSERT` 導致的新增 tardiness，以及 `RESCHEDULE` 導致的全局 TD 變化。
- 下層求解時間與動作總耗時。

比較時必須對三種 action 使用相同 arrival stream、相同 seed、相同初始狀態與相同下層 reference PPO。否則上層動作差異會與環境隨機性混在一起。

特別注意：`INSERT` 與 `RESCHEDULE` 改變的工單集合和可動範圍不同，不能只用 release 次數直接判定哪個 action 好。至少要同時看最終 MK/TD、buffer 是否持續累積，以及插單失敗率。

## 8. Baseline 對齊問題

目前 cadence baseline 的語意是按固定決策頻率觸發 release。加入 `INSERT` 後，baseline 必須明確定義，否則 PPO 與 baseline 不在同一個 action space：

- `cadence-reschedule`：固定頻率只執行 `RESCHEDULE`，其餘 `HOLD`。
- `cadence-insert`：固定頻率只執行 `INSERT`，其餘 `HOLD`。
- `hybrid baseline`：依固定條件在 `INSERT` 與 `RESCHEDULE` 間選擇。

第一階段建議先保留現有 cadence-reschedule 作為 reference，再額外建立一個固定規則的 insertion baseline。不要把原本的 cadence1/5 直接改名成包含插單的 baseline。

## 9. 建議的驗證順序

1. 不訓練上層，先在相同動態快照上測試 insertion heuristic 是否能產生可行排程。
2. 比較 `INSERT`、`RESCHEDULE`、`HOLD` 在相同 seed 與 arrival stream 下的局部與最終 MK/TD。
3. 統計每個 scenario 的插單成功率、失敗率、可用空檔與 buffer 累積。
4. 確認 insertion 失敗時的明確行為，再決定是否需要 action mask。
5. 若 heuristic 有穩定收益，再訓練專用 insertPPO；完整重排仍使用非穩定性 reference PPO。
6. 最後才把上層 action space 擴充為三元動作並重新訓練上層 PPO。

## 10. 目前不確定、暫不實作的事項

- **新增插單下層的演算法方法**：需要決定新增下層要使用 deterministic insertion heuristic、獨立的 insertPPO，或其他演算法（例如 Jaya、GA、SA、OR-Tools 等）。這也包含是否沿用目前 reference PPO 的網路與訓練流程，或建立完全獨立的模型與 action space。
- **一次 `INSERT` 的處理範圍**：需要決定每次插單是否一次處理 buffer 內全部工單，或只處理本次 arrival batch；若不處理全部 buffer，還需要決定每次插入幾筆，以及候選工單的選擇規則，例如依 slack、due date、是否 overdue、剩餘工作量或 arrival 順序選擇。
- `INSERT` 是只能放入既有 machine queue 的空檔，還是允許在 queue 尾端 append。
- 插單失敗後是保持 buffer、強制 `RESCHEDULE`，還是延到下一個決策點。
- 上層是否新增插單可行性 state，或先只使用 action mask。
- 新的 cadence baseline 是否需要同時提供 insert-only 與 reschedule-only 版本。
- `INSERT` 是否允許改動尚未開始但已存在的舊工單 operation；第一版建議不允許。

在以上事項定義前，不應直接修改上層 action space 或開始混合訓練，否則即使結果改善，也無法確認改善來自插單策略本身還是 fallback／資料流程差異。
