# 動態 FJSP 多下層 HRL 研究架構

## 1. 研究目標

本研究處理動態 Flexible Job Shop Scheduling Problem（動態 FJSP）。工單會在生產過程中持續到達，上層代理人根據目前工廠狀態，決定是否處理 Buffer 中的新工單，以及要使用哪一種下層排程策略。

核心目標不是每次新工單到達都重新安排全部工單，而是讓上層 HRL 學習：

- 何時暫緩處理新工單。
- 何時需要完整重排。
- 何時只需保留既有排程並接續安排。
- 何時應使用穩定的急單插入策略。

```text
Dynamic FJSP
    |
    v
Arrival stream -> Buffer / WIP / Machine calendar / Due dates
    |
    v
High-Level PPO Gate
    |
    +-- HOLD
    +-- FULL_RESCHEDULE ------> Lower-level PPO
    +-- CONTINUE_SCHEDULE ----> Fixed-backbone lower-level scheduler
    +-- URGENT_INSERT --------> greedy_insertion
    |
    v
Global timeline update
    |
    v
MK / TD / buffer status / stability metrics
    |
    +--------------------------> High-level reward and next decision
```

## 2. 動態環境

每個 episode 由初始工單與動態到達工單組成。環境在 arrival event 推進時間，將新工單放入 Buffer；上層代理人在指定 decision event 觀察狀態並做決策。

動態環境主要包含：

- 初始工單與初始排程。
- 動態工單 arrival stream。
- Buffer 中尚未處理的工單。
- 已開始加工的 operation。
- 尚未開始的舊工單 future schedule。
- 每台機器的可用時間與 machine calendar。
- 工單 due date、slack、剩餘工作量與 WIP 狀態。
- 不同動態情境，例如一般到達、急單到達與 burst/cluster 到達。

每次上層決策應使用同一個動態快照：

```text
current_time
machine calendar
running operations
old future schedule
currently buffered jobs
new arrival batch
```

## 3. 上層 PPO Gate

### 3.1 觀察狀態

上層不直接決定單一 operation 的 machine 或順序，而是觀察全域摘要，例如：

- Buffer size 與 Buffer 中工單數量。
- Buffer 的負 slack 比例、最小/平均 slack 與 slack 分散程度。
- WIP 數量、WIP tardy ratio、WIP slack。
- 各機器剩餘負載、最小負載、負載差異與 idle time。
- Inter-arrival time 與距離上次 release 的步數。
- 目前 release 次數與是否接近 episode 結束。
- 可選的 lower-level encoder buffer embedding。

上層的學習重點是決定「介入時機與介入模式」，不是取代下層排程器。

### 3.2 目標上層 action

研究目標暫定為四種 action：

| Action | 意義 | 是否觸發下層排程 |
|---|---|---:|
| `HOLD` | 暫不處理 Buffer，環境繼續推進 | 否 |
| `FULL_RESCHEDULE` | 將可重排的舊工單與新工單交給下層 PPO | 是 |
| `CONTINUE_SCHEDULE` | 固定舊排程，只讓新工單接續安排 | 是 |
| `URGENT_INSERT` | 固定舊排程，將急單插入既有 machine queue | 是 |

`FULL_RESCHEDULE` 可以重新選擇可重排舊 operation 的 machine assignment 與 machine queue 順序；`CONTINUE_SCHEDULE` 和 `URGENT_INSERT` 則必須限制對舊排程的修改範圍。

## 4. 多下層排程策略

### 4.1 完整重排：Reference Lower-level PPO

這是目前動態環境已使用的主要下層流程。上層觸發 release 後，`GlobalTimelineOrchestrator` 會：

1. 保留已完成或正在加工、不可再修改的 operation。
2. 擷取目前仍可重排的舊工單 operation 與新到達工單。
3. 建立目前 release event 的 lower-level 子問題。
4. 將 machine free time、ready time、due date 與 operation processing time 傳給 `LLFJSPEnv`。
5. 使用 lower-level PPO 逐步選擇 operation-machine pair。
6. 重新建立子問題排程並合併回 global timeline。

此模式追求 MK 與 TD，但可能造成舊工單 future operation 的 machine change、相對順序改變與開始時間移動。

### 4.2 保留舊排程並接續排程

此模式仍可使用 PPO，但排程問題不同於完整重排：

- 已存在的舊 operation 不重新指派 machine。
- 舊 operation 在 machine queue 中的相對順序不改變。
- 已開始的 operation 與其占用區間不可修改。
- 新工單只能放到既有排程允許的後續位置。

這不是完整重排的簡化標籤，而是「固定舊 backbone、只處理新增工作」的另一個 lower-level 子問題。其具體處理範圍與是否逐筆加入，仍需獨立定義。

### 4.3 急單插入：`greedy_insertion`

`greedy_insertion` 是目前選定的正式急單插入方法。它固定舊工單的 machine assignment 與每台 machine queue 中的相對順序，只為新工單尋找合法的 machine 與 queue position。

例如既有 machine queue 為：

```text
A -> B -> C
```

加入新工單 operation `X` 後，可以變成：

```text
A -> X -> B -> C
```

即使 `A` 與 `B` 之間沒有 idle gap，也可以插入 `X`；此時後方尚未開始的舊 operation 可以延後，但不能變成：

```text
B -> A -> X -> C
```

因為這會改變舊 operation 的相對順序。

目前插入流程為：

1. 固定所有舊 operation 的 machine assignment 與 machine queue 順序。
2. 依多個新工單順序建立候選排程。
3. 逐一將新 operation 插入合法 machine 與 queue position。
4. 使用 `0.5 * MK + 0.5 * TD` 評估完整插入解。
5. 只對新 operation 進行受限的局部移動，不移動舊 operation。

因此在穩定性定義下，舊工單應滿足：

```text
flip = 0
machine_change = 0
```

### 4.4 其他方法的定位

Tabu Search、GA 以及其他 insertion variants 目前主要用於離線 benchmark、方法選擇與消融分析，不直接作為正式上層 action。正式急單插入路由先以 `greedy_insertion` 為基準，以避免上層策略與下層演算法同時變動而難以解釋。

## 5. 事件驅動流程

```text
1. 初始化初始工單與 global timeline
2. 產生下一個 arrival event
3. 將到達工單加入 Buffer
4. 上層 PPO 讀取全域狀態
5. 選擇 HOLD 或其中一個 lower-level mode
6. HOLD：不觸發排程，推進到下一個 event
7. 其他 action：建立當前 snapshot 並執行對應下層
8. 更新 machine calendar、WIP、Buffer 與 global timeline
9. 計算 reward 與 KPI
10. 進入下一個 decision event
```

在 episode 結束時，若 Buffer 仍有工單，環境必須執行明確的 final flush，不能只依賴上層最後一次 action。

## 6. Reward 與評估指標

### 6.1 上層 reward

上層 reward 以 MK 與 TD 為主要目標，並可加入：

- Buffer 負 slack 或 overdue penalty。
- `HOLD` 造成的等待與 Buffer 累積成本。
- release/reschedule 頻率造成的穩定性成本。
- terminal final MK 與 TD。
- 與固定 cadence baseline 的 TD gap。

Reward 必須清楚區分「這次 action 產生的局部影響」與 episode 最終結果，避免把不同 action 的 credit 混在一起。

### 6.2 評估指標

所有方法使用相同 seed、arrival stream、初始狀態與 due dates，至少記錄：

- Makespan（MK）。
- Total tardiness（TD）。
- Buffer 累積量與等待時間。
- 各 action 執行次數。
- 插入成功率與失敗率。
- 下層求解時間與總執行時間。
- 舊 operation 開始時間延後量。
- 舊 operation 的 machine change 與 queue flip。
- 舊工單 machine assignment 與相對順序是否維持。

## 7. 訓練與實驗階段

### Stage 1：Lower-level PPO

使用靜態 FJSP 子問題訓練 lower-level PPO，透過 curriculum 調整工單規模、machine flexibility、processing time 與 due-date 分布。

### Stage 2：可選的穩定性微調

以 reference lower-level PPO 為起點，使用 reschedule/fresh samples 進行 stability fine-tuning。此階段可加入 flip 與 machine-change supervision，但不應與一般 reference PPO 的動態結論混為一談。

### Stage 3：動態環境與上層 Gate

固定 lower-level reference policy，在動態 arrival stream 上訓練上層 PPO Gate，學習 HOLD/RELEASE 的決策時機。

### Stage 4：多下層整合

先在相同 dynamic snapshot 上驗證各 lower-level mode 的可行性與 KPI，再將上層 action space 從二元 gate 擴充為多模式 action，最後重新訓練上層 PPO。

## 8. 目前程式狀態

### 已完成或可使用

- 動態 arrival stream、Buffer、WIP 與 global timeline。
- `HLGateEnv` 與上層 PPO gate。
- `HOLD/RELEASE` 二元決策流程。
- `GlobalTimelineOrchestrator` 呼叫單一 lower-level PPO。
- lower-level `LLFJSPEnv` 與 operation-machine pair 排程流程。
- `greedy_insertion` 的固定 backbone 插單 benchmark。
- Tabu、GA 與其他插入方法的離線比較工具。
- MK、TD、runtime、穩定性指標與代表性甘特圖輸出。

### 尚未整合

目前程式的上層 action space 仍是：

```text
HOLD / RELEASE
```

也就是：

- `HLGateEnv.action_space` 仍為 `Discrete(2)`。
- 上層 PPO model 仍以兩個 action logits 為輸出。
- `RELEASE` 目前觸發的是完整 lower-level PPO 重排。
- `CONTINUE_SCHEDULE` 與 `URGENT_INSERT` 尚未接入動態 orchestrator。
- `greedy_insertion` 目前是已完成的分析/benchmark 下層，尚未成為上層可選 action。
- `ll_rollout_k` 是同一個 lower-level PPO 的多次 rollout，不等於多個不同 lower-level policy。

因此目前最準確的描述是：

> 動態 HRL 的完整多下層架構已完成設計與部分下層驗證；目前實際運行的是「上層二元 Gate PPO + 單一下層 Reference PPO」，多下層 action routing 是下一階段整合工作。

## 9. 主要程式對照

- [hl_gate_env.py](hl_gate_env.py)：動態上層環境與目前 `HOLD/RELEASE` action space。
- [hrl_main.py](hrl_main.py)：上層 Gate PPO 的動態事件執行流程。
- [hrl_orchestrator.py](hrl_orchestrator.py)：global timeline、release event 與 lower-level PPO 整合。
- [ll_fjsp_env.py](ll_fjsp_env.py)：lower-level FJSP 排程環境。
- [model/ll_ppo.py](model/ll_ppo.py)：lower-level PPO 與 rollout/update 流程。
- [analysis/urgent_insertion_benchmark/insertion_search_variants.py](analysis/urgent_insertion_benchmark/insertion_search_variants.py)：固定 backbone 插入策略。
- [analysis/high_level_multi_lower_policy_plan.md](analysis/high_level_multi_lower_policy_plan.md)：多下層 action routing 規劃。
- [analysis/high_level_insert_action_discussion.md](analysis/high_level_insert_action_discussion.md)：`INSERT`/`RESCHEDULE` 語意與整合順序。
