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

### 2.1 正式問題定義

令工單集合為 \(J\)，工單 \(j\) 的 operation 序列為
\(O_j=(o_{j,1},...,o_{j,n_j})\)，機台集合為 \(M\)。每個 operation
具有可行機台集合、processing time、ready time 與所屬工單的 due date。
動態工單在 arrival time 進入系統，可能先存在於 Buffer，之後才被納入
global schedule。

在高層決策點 \(t\)，系統狀態可表示為：

```text
S_t = (t, B_t, L_t, F_t, C_t, D_t)
```

其中：

- `B_t`：尚未排入 global schedule 的 Buffer 工單。
- `L_t`：已完成或正在加工、不可再修改的 locked operation。
- `F_t`：已排程但尚未開工、仍可能被重排的 future operation。
- `C_t`：各機台目前排程與可用時間。
- `D_t`：工單 due date、arrival time 與急單屬性。

高層 action 只在 decision event 執行。action 會改變 global schedule，並
使環境推進至下一個 decision event，因此此問題是以 arrival event 為基礎、
以高層 decision event 為決策單位的 event-driven semi-MDP。

### 2.2 Operation 可修改範圍

所有下層方法都必須遵守以下共同邊界：

1. 已完成 operation 不得修改。
2. 正在加工的 operation 及其已占用時間區間不得修改。
3. 尚未開工 operation 是否可修改，由所選下層方法決定。
4. 新到達但尚未排程的 operation 只能透過當次 release 被納入排程。
5. 更新後的排程必須同時滿足 job precedence、machine capacity、ready time
   與 due-date 計算的絕對時間基準。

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

狀態中的 WIP 必須依 operation scope 定義，而不能只依 feature 名稱區分：

- `WIP_Job`：已進入 global schedule，且仍有至少一個尚未開工、可重排
  operation 的工單數量；純 Buffer 工單不計入此項。
- `WIP_OP`：符合上述條件的可重排、尚未開工 operation 數量。
- `Future_Operation_Work`：已排程 future operation 的剩餘 processing work，
  以 operation 為單位計算。
- `WIP_Total_Remaining_Work`：WIP 工單所有尚未完成 work，包含已開始工單的
  後續尚未開工 operation。
- `Buffer Slack`：Buffer 工單的 due date 減去目前時間與剩餘 work。
- `WIP-tail Buffer Slack`：以 WIP 各機台最後完工時間的平均值作為預估開始
  基準，重新計算 Buffer 工單 slack，用來估計若立即加入排程可能產生的延遲。

狀態設計應遵守三個原則：

1. 只使用高層決策當下可觀察的 global snapshot，不使用未來事件資訊。
2. 將 Buffer 壓力、WIP 負載、machine tail、時間壓力與 release history 分開
   表示，避免以單一總量混合不同決策原因。
3. 同時保留能描述「是否需要介入」與「介入後應選哪種下層方法」的訊號。

上層的學習重點是決定「介入時機與介入模式」，不是取代下層排程器。

### 3.2 決策時間與 semi-MDP transition

在 decision event \(t\)，Gate 根據 \(S_t\) 選擇 action \(a_t\)。HOLD
不建立新的 schedule，而是讓 arrival stream 與 machine calendar 繼續推進；
其餘 action 建立同一個 dynamic snapshot，交由對應下層方法產生新排程
\(G_{t+1}=f_{a_t}(S_t)\)。更新後得到下一個決策狀態 \(S_{t+1}\)。

因此不同 action 的 transition duration 可以不同，HOLD 的價值不只在於
立即 reward，也在於延後 release 後所保留的資訊與排程彈性。

### 3.3 目標上層 action

研究方法使用四種 action：

| Action | 意義 | 是否觸發下層排程 |
|---|---|---:|
| `HOLD` | 暫不處理 Buffer，環境繼續推進 | 否 |
| `PPO_RESCHEDULE` | 將可重排的舊工單與新工單交給下層 PPO | 是 |
| `PPO_APPEND` | 固定既有排程骨架，將新工單接續安排 | 是 |
| `GREEDY_INSERTION` | 固定舊排程，將新工單插入既有 machine queue | 是 |

`PPO_RESCHEDULE` 可以重新選擇可重排舊 operation 的 machine assignment 與
machine queue 順序；`PPO_APPEND` 和 `GREEDY_INSERTION` 則限制對舊排程的
修改範圍。

## 4. 多下層排程策略

### 4.1 完整重排：Reference Lower-level PPO

完整重排模式在上層觸發 release 後，應依下列流程建立下層子問題：

1. 保留已完成或正在加工、不可再修改的 operation。
2. 擷取目前仍可重排的舊工單 operation 與新到達工單。
3. 建立目前 release event 的 lower-level 子問題。
4. 將 machine free time、ready time、due date 與 operation processing time 傳給 `LLFJSPEnv`。
5. 使用 lower-level PPO 逐步選擇 operation-machine pair。
6. 重新建立子問題排程並合併回 global timeline。

此模式追求 MK 與 TD，但可能造成舊工單 future operation 的 machine change、相對順序改變與開始時間移動。

### 4.2 `PPO_APPEND`：保留舊排程並接續排程

此模式仍可使用 PPO，但排程問題不同於完整重排：

- 已存在的舊 operation 不重新指派 machine。
- 舊 operation 在 machine queue 中的相對順序不改變。
- 已開始的 operation 與其占用區間不可修改。
- 新工單只能放到既有排程允許的後續位置。

這不是完整重排的簡化標籤，而是「固定舊 backbone、只處理新增工作」的另一個 lower-level 子問題。其具體處理範圍與是否逐筆加入，仍需獨立定義。

### 4.3 急單插入：`greedy_insertion`

`greedy_insertion` 是受限插入方法。它固定舊工單的 machine assignment 與每台 machine queue 中的相對順序，只為選入的新工單尋找合法的 machine 與 queue position。

每次 Greedy 決策先用目前排程的可重排區段計算 tail reference：

```text
tail_reference = now + hl_tail_slack_makespan_ratio
                * max(0, current_plan_makespan - now)
tail_slack(job) = due_date(job) - tail_reference - remaining_work(job)
```

對 buffer 工單，`remaining_work` 使用正值的 `meta.total_proc_time`；未提供時，
退回加總各 operation 的平均加工時間。tail reference 的比例由
`hl_tail_slack_makespan_ratio` 設定，預設為 `0.75`，作用於現在時間之後的可重排區段。

只允許 `tail_slack < 0` 的 buffer 工單進入 Greedy；依 slack 由小到大選取，
每次最多插入 5 筆完整工單。slack 等於 0 或大於 0 的工單留在 buffer，等待後續
決策。此限制由共用 orchestrator 強制，訓練、驗證與動態測試一致，且不能透過
`select_buffer=False` 關閉。episode 結束時剩餘工單由獨立的 safe APP flush 收尾，
不算 Greedy release。

注意：此處選工單使用的 anchor-based tail slack，與 `Buffer_WIP_Tail_*` state
features 的平均機台尾端參考值不同，不可混用。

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

其標準插入流程為：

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

### 4.4 三種下層方法的限制矩陣

| 方法 | 舊 future operation 的 machine assignment | 舊 machine queue 相對順序 | 新 operation 的處理方式 | 主要目標 |
|---|---|---|---|---|
| `PPO_RESCHEDULE` | 可修改 | 可修改 | 與可重排舊 operation 一起重排 | 降低 MK/TD |
| `PPO_APPEND` | 固定 | 固定 | 接續既有 machine tail 或合法後續位置 | 降低排程擾動 |
| `GREEDY_INSERTION` | 固定 | 固定 | 搜尋合法 machine 與 queue position 插入 | 快速處理急單 |

三種方法共享相同的 dynamic snapshot、locked operation 定義與可行性約束，
只有對 future schedule 的修改自由度不同。這使高層 Gate 學習的是「何時
需要較大的排程自由度」，而不是同時學習三個不同的工廠模型。

### 4.5 其他方法的定位

Tabu Search、GA 以及其他 insertion variants 可用於離線 benchmark、方法選擇與消融分析；正式上層 action 應固定對應到明確的 lower-level mode，以避免上層策略與下層演算法同時變動而難以解釋。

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

### 5.1 高層決策演算法

```text
Initialize global timeline G_0 and initial release TD checkpoint D_0

while the event horizon is not reached:
    receive the next arrival batch
    update Buffer and observable machine calendar
    construct state S_t
    sample or select a_t from the Gate policy

    if a_t == HOLD:
        advance the event stream without rebuilding the schedule
        set TD reward for this decision to zero
    else:
        freeze locked operations
        construct the current dynamic snapshot
        call the lower-level method associated with a_t
        validate precedence, machine capacity and ready-time constraints
        merge the returned schedule into the global timeline
        compute the release checkpoint TD D_t
        compute release-level stability cost
        assign reward using D_t and the previous release checkpoint

    update WIP, Buffer, machine calendar and release history
    move to the next decision event

flush all remaining Buffer jobs
compute final MK, TD, stability metrics and OBJ
```

這個流程將「是否介入」與「如何排程」分離：Gate 只負責 action routing，
下層方法負責在其約束集合內產生可行排程。

## 6. Reward 與評估指標

### 6.1 最終評估目標

最終排程以 performance 與 stability 的加權目標評估：

```text
OBJ = 0.5 * MK
    + 0.5 * TD
    + 0.001 * AbsStartTimeDeviation
    + 0.1 * Flip
    + 1.0 * MachineChange
```

其中 MK 與 TD 衡量排程效率，三個 stability term 衡量 release 對既有
future schedule 的擾動。OBJ 是 episode 結束後的評估函數，不必直接等於
每一個高層 transition 的 reward。

### 6.2 上層 reward 分解

高層訓練 reward 定義為：

```text
r_t = r_td,t + r_stab,t + r_buf,t + r_mk,t
```

各項分工如下：

- `r_td`：release checkpoint 的全局 Total TD 變化。
- `r_stab`：本次 release 造成的 schedule stability cost。
- `r_buf`：Buffer 負 slack 與 overdue 壓力。
- `r_mk`：可選的 makespan reward；主要 OBJ 仍在 episode 結束時計算。

reward 必須清楚區分「release checkpoint 的狀態變化」與「release 造成的
局部排程差異」。本方法的 TD reward 使用前者，stability reward 使用後者。

### 6.3 Release-level Total TD reward

每次實際 release 後，計算整張當前 global schedule 的 Total TD：

```text
D_t     = TotalTD(current global schedule after release t)
D_prev  = TotalTD(previous release checkpoint)
DeltaTD = D_t - D_prev
r_td,t  = -lambda_td * DeltaTD / time_scale
```

第一個 release 使用 episode 初始 Total TD 作為 `D_prev`。HOLD 不建立新的
release checkpoint，因此 HOLD 期間不獨立產生 TD reward；下一次 release
會直接與前一次 release checkpoint 比較。

這個設計不是估計「這次 release 前後造成多少 TD 變化」，而是比較兩個
release checkpoint 的全局排程品質。如此可以把較長 HOLD interval 視為同一
段 release interval，並讓 release action 取得完整的全局 TD 狀態資訊。

### 6.4 Release-level stability cost

每次 release 比較 release 前後的共同舊 future operation。只比較：

- release 前後都存在的舊 operation。
- release 時刻之後才開始的 operation。
- 不包含本次新增 operation。
- 不包含已完成或正在加工的 locked operation。

單次 release 的穩定性成本為：

```text
S_t = 0.001 * ASD_t
    + 0.1   * Flip_t
    + 1.0   * MachineChange_t

r_stab,t = -lambda_stab * S_t
```

其中：

- `ASD`：共同舊 operation 的絕對 start-time deviation 總和。
- `Flip`：共同舊 operation 在同一機台上的相對順序反轉數。
- `MachineChange`：共同舊 operation 的 machine assignment 改變數。

各 release 的 stability cost 於 episode 內累加，形成最終 OBJ 的 stability
部分。固定 backbone 的下層方法理論上應使舊 operation 的 Flip 與
MachineChange 維持為零。

### 6.5 Buffer cost 與 reward 對齊

Buffer cost 由尚未排程工單的負 slack 計算：

```text
r_buf,t = -lambda_buf
          * sum(max(0, -slack_j))
          / time_scale
```

Buffer cost 的作用是避免 Gate 只因為沒有立即 stability cost 而長時間 HOLD。
它補足 release-level TD reward 不在 HOLD step 發生的特性。

因此，訓練 reward 是對 OBJ 的可學習分解，而不是 OBJ 的逐步複製：TD
提供排程效率方向，stability 提供重排擾動代價，Buffer cost 提供等待壓力，
最終仍以完整 OBJ 評估整個 episode。

### 6.6 Reward credit 與尺度控制

為了讓不同來源的 reward 可以被同一個 Gate PPO 學習，所有 reward term 應
先明確定義時間單位與累加範圍，再套用固定係數：

1. `TotalTD` 使用 release checkpoint 的全局值，不重複扣除同一個 checkpoint
   的累計量。
2. `ASD`、`Flip` 與 `MachineChange` 使用該次 release 的增量成本，於 episode
   內逐次累加。
3. HOLD 不產生虛構的 schedule stability cost；它只承受 Buffer 等待壓力，
   並把 TD 比較延後到下一次 release。
4. reward 的係數是研究設計的一部分，應在固定 raw-unit 定義下比較，不能在
   不同實驗中任意改變計算範圍後再比較數值。
5. 評估時同時保留 raw KPI、各 reward component 與加權 OBJ，避免只用總
   reward 推論排程品質。

### 6.7 評估指標

方法比較時使用相同 seed、arrival stream、初始狀態與 due dates，至少記錄：

- Makespan（MK）。
- Total tardiness（TD）。
- OBJ 與 performance/stability 分項。
- Buffer 累積量與等待時間。
- 各高層 action 執行次數。
- 插入成功率與失敗率。
- 下層求解時間與總執行時間。
- 舊 operation 的 start-time deviation。
- 舊 operation 的 machine change 與 queue flip。
- 舊工單 machine assignment 與相對順序是否維持。

## 7. 訓練與實驗方法

### 7.1 下層 Reference Policy 預訓練

先以靜態或單一 snapshot 的 FJSP 子問題預訓練下層 PPO，使其學會在
machine flexibility、processing time、job size 與 due-date 分布下產生可行
且具競爭力的排程。訓練資料應涵蓋不同 machine load 與 operation 數量，並
以相同的 precedence、capacity 與 ready-time 規則建立 episode。

下層預訓練的目的，是得到可重複呼叫的排程器，而不是讓高層 Gate 同時探索
單一 operation 的 machine assignment。下層輸出在交給 global timeline 前，
必須經過一致的可行性驗證。

### 7.2 三種下層模式的專門化

三種 lower-level mode 應以其實際修改邊界建立不同的訓練子問題：

- `PPO_RESCHEDULE`：訓練可同時調整 future operation 與新工單的完整重排策略。
- `PPO_APPEND`：以固定舊 backbone 的 mask 或子問題表示法，訓練新增工作
  的接續安排策略。
- `GREEDY_INSERTION`：使用 deterministic candidate search 與固定 tie-break，
  不依賴隨機 policy 更新。

三種方法的輸入 snapshot、可行性檢查與 KPI 計算必須一致；只有 action mask、
可修改 operation 集合與候選產生規則不同。這樣才能將結果差異歸因於
schedule freedom 與策略本身，而不是資料或評估定義不同。

### 7.3 高層 Gate PPO 訓練

固定或凍結下層方法後，在 event-driven dynamic environment 中訓練 Gate PPO。
Gate 的 observation 是第 3.1 節定義的 global summary，action 是 HOLD 與
三種 lower-level mode，reward 則依第 6 節的 release checkpoint 與 stability
規則產生。

高層訓練應採用分層責任：Gate 只學習 release timing 與 mode routing；下層
只負責在被選模式的限制集合內產生排程。若需要更新下層 policy，應使用
固定週期的 alternating training，而不是讓 Gate 每一步面對未記錄的下層
策略變化。

### 7.4 可選的聯合微調

在下層已具備穩定可行性後，才可進行聯合微調：

1. 先凍結 Gate，只微調一個 lower-level mode。
2. 重新固定該 mode，觀察 Gate 的 routing 是否改變。
3. 以小步幅交替更新 Gate 與下層，並保留 reference policy 作為行為基準。
4. 每次更新都重新檢查可行率、OBJ、performance 與 stability 是否同步改善。

聯合微調的目的，是改善 mode 內的排程品質，而不是讓某一個 lower-level
policy 透過非預期的漂移取得高層 action 頻率優勢。

### 7.5 受控比較與消融設計

研究比較應至少包含下列類型：

- `HOLD-only`、固定 release policy 與固定 interval policy。
- 只使用 `PPO_RESCHEDULE`、只使用 `PPO_APPEND`、只使用 `GREEDY_INSERTION`。
- 二元 `HOLD/RELEASE` Gate 與四動作 Gate。
- 不含 stability reward、只含 ASD、加入 Flip/MachineChange 的 reward 消融。
- terminal-only TD、release-checkpoint TD 與不同 checkpoint 定義的比較。
- 移除 WIP、Buffer-tail slack、machine load 或 release-history state 的狀態消融。

所有比較必須固定 arrival stream、初始排程、due-date 生成規則與下層求解
預算；若比較不同 action space，仍應使用相同的 environment horizon 與
evaluation protocol。

### 7.6 泛化與可重現性

資料應依 arrival pattern、工單規模、machine flexibility 與負載程度切分為
training、validation 與 test stream，避免同一 arrival realization 同時出現
在不同集合。每個方法使用多個獨立 seed，並以 paired stream 比較 MK、TD、OBJ
與 stability cost。

報告結果時除平均值外，應提供標準差或信賴區間、可行率、runtime，以及
各 action 的使用比例。對上層 routing 的結論，必須同時檢查 action distribution
與下層實際 KPI，不能只依平均 episode reward 判定方法有效。

## 8. 方法假設與可驗證命題

### 8.1 分層專門化假設

高層 Gate 不需要重新學習 operation-level dispatching；它只需根據 global
state 選擇介入時機與 schedule freedom。若分層有效，四動作 Gate 應能在不
犧牲下層可行率的前提下，降低不必要的 full reschedule。

### 8.2 Action complementarity 假設

三種下層方法不是互相替代，而是對應不同的 modification budget：

- 完整重排提供最大的 performance improvement 空間。
- Append 提供固定 backbone 下的低擾動處理。
- Greedy insertion 提供低計算成本的急單反應。

因此評估重點不是哪一個方法在所有情境都最好，而是 Gate 是否能依狀態
選擇適合的 method。

### 8.3 Performance-stability trade-off 假設

允許修改的範圍越大，理論上越有機會改善 MK/TD，也越可能增加 ASD、Flip
與 MachineChange。OBJ 與 release-level stability reward 用來量化這個
trade-off，而不是把所有方法都要求成同一種排程行為。

### 8.4 Release checkpoint credit 假設

Total TD 是全局排程狀態指標，適合在每次 release checkpoint 取得；HOLD
期間不重複扣除相同累計值。假設相鄰 release checkpoint 的 TD 差異，足以
提供 Gate 判斷上一次 routing 是否改善全局排程品質的學習訊號。

### 8.5 事件驅動與資訊邊界假設

Gate 只能使用當下已到達工單、已知的 machine calendar、WIP 與 Buffer 資訊。
尚未到達的未來工單不得進入 observation 或 reward。HOLD 的作用是延後
release、等待更多已知資訊或避免過早改動 future schedule，而不是偷看未來
arrival stream。

### 8.6 計算資源假設

完整重排、append 與 greedy insertion 的計算成本不同，因此 methodology
必須把 lower-level runtime 與求解預算納入評估。若兩個方法的 KPI 相近，
較低 runtime、較高可行率或較低 schedule disturbance 應成為選擇該方法的
合理依據。

## 9. 研究方法摘要與貢獻

本研究的方法論可濃縮為以下五個部分：

1. 以 arrival-driven、event-driven semi-MDP 表示動態 FJSP，將 Buffer、
   locked operation、future schedule 與 machine calendar 分離建模。
2. 以四動作 PPO Gate 同時學習 HOLD、完整重排、低擾動 append 與急單插入
   的時機與路由。
3. 以三種具有明確 modification boundary 的 lower-level scheduler 產生
   可行排程，將 performance 與 schedule stability 的責任分開。
4. 以 release-level Total TD、release-level stability cost 與 Buffer pressure
   建立可解釋的高層 reward，並以 MK、TD、OBJ 與穩定性分項做 episode-level
   評估。
5. 透過固定 arrival stream、paired seeds、action baseline、reward/state
   ablation 與 runtime reporting，驗證 Gate 的 routing 是否真的利用了
   不同下層方法的互補性。

此架構的核心研究問題是：在動態工單持續到達、既有排程具有不可修改區域、
且 performance 與 stability 存在衝突時，階層式代理人能否學會以適當的
schedule freedom 處理每一次 release。
