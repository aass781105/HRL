# 上層多下層策略選擇規劃

## 目前目標

上層 PPO 不只決定是否重新排程，而是根據當前動態環境，從多個下層處理模式中選擇一個，或選擇 `HOLD`。

目前暫定為四個上層動作：

1. `HOLD`
2. 完整重排
3. 保留舊排程並接續排程
4. 急單插入

急單插入下層的演算法已完成基準測試並選定；但尚未整合至動態環境或上層 action space。

## 下層模式

### 1. 完整重排

維持目前的處理方式：取得目前可重排的問題後，使用現有下層 PPO 重新安排工單的機台與順序。

這個模式允許舊排程的 future operations 被重新安排，因此可能造成：

- 舊 operation 的 machine change
- 舊 operation 的相對順序變動
- 新舊工單共同重新排程

### 2. 保留舊排程並接續排程

使用目前的下層 PPO，但不移動舊排程，讓新工單接續既有排程繼續安排。

此模式的核心限制是：

- 已存在的舊 operation 不重新指派機台
- 已存在的舊 operation 相對順序不改變
- 新工單只能接到既有排程可允許的位置之後

這不是完整重排的簡化版，而是「固定舊排程、只處理新增工作」的不同下層問題。

### 3. 急單插入：`greedy_insertion`

正式採用 `greedy_insertion` 作為急單插入下層。它將急迫或急單工單加入現有排程，但不改變舊排程的機台指派與相對順序。

例如舊排程在某台機器上的相對順序為：

```text
A -> B -> C
```

插入新工單 `X` 後可以變成：

```text
A -> X -> B -> C
```

即使 `A -> B -> C` 之間沒有 idle gap，也允許插入 `X`。此時 `B` 與 `C` 的開始時間可以向後延，但舊 operation 的機台指派與彼此相對順序不能改變。

但不能變成：

```text
B -> A -> X -> C
```

因為 `A` 與 `B` 的舊相對順序已被改變。

## 相同定義

- 「不動舊排程」是指舊 operation 的 machine assignment 與 machine queue 中的相對順序都不能改變。
- 新工單不限制只能放入 idle gap，也可以插入既有 future machine queue 的任意合法位置。
- 插入後，位於插入點後方且尚未開始的舊 operation 可以被延後，但不能改變機台指派或舊 operation 之間的相對順序。
- 已開始執行的舊 operation 不應被插入動作移動，仍需依動態環境的實際可重排限制處理。
- `HOLD` 應維持目前排程，不觸發新的下層排程或插入程序。

## 已定案的急單插入下層

### 正式方法：`greedy_insertion`

`greedy_insertion` 是目前唯一預定提供給上層「急單插入」動作的下層方法。流程如下：

1. 固定全部舊 operation 的 machine assignment 與每台 machine queue 中的相對順序。
2. 針對多個新工單插入順序建立候選排程；每個新 operation 可選擇任一合法 machine 與 future queue 插入位置。
3. 以 `0.5 * MK + 0.5 * TD` 選擇完整插入解。
4. 只對新 operation 執行 restricted local relocation；不移動舊 operation。

因此它結構上保證舊工單 `flip = 0`、`machine change = 0`。舊 operation 可因新單插入而延後，但不會交換彼此順序或更換機台。

### 選定依據

在 `t=0` 插入、初始 50 jobs 使用 `range3_tight` due date、插入 1/3/5 個 urgent 或 normal jobs、共 60 個案例的比較中：

| 方法 | 平均 MK | 平均 TD | 平均時間 (ms) | 舊 Flip / MChg |
|---|---:|---:|---:|---:|
| `greedy_insertion` | 1701.7 | 6097.2 | 1531.0 | 0 / 0 |
| `inc_multistart_order_local` | 1701.0 | 6078.2 | 2418.2 | 0 / 0 |
| `inc_multistart_oldtd_local` | 1700.9 | 6028.9 | 3050.1 | 0 / 0 |
| `inc_multistart_diverse_beam2_local` | 1700.6 | 6101.7 | 3741.7 | 0 / 0 |

`greedy_insertion` 相對於 TD 最低的 `inc_multistart_oldtd_local`，平均 TD 僅高 68.3，但求解時間約為其一半；相對於 Order Local，平均 TD 僅高 19.0，時間約少 37%。因此目前以品質、即時性與實作穩定性的平衡，選擇它作為正式插單下層。

`Reference PPO` 不作為此動作的候選方法，因為它屬於完整重排模式，會改變舊工單的 machine assignment 與順序，與固定 backbone 插入的穩定性定義不同。

### 保留但不作為上層動作的方法

- `inc_all`：快速基準。
- `inc_dual_local`：品質/時間消融基準。
- `inc_multistart_order_local`：插入順序組合消融。
- `inc_multistart_oldtd_local`：舊工單 TD 導向消融。
- `inc_multistart_diverse_beam2_local`：Beam 搜尋消融。
- `frontier2`：早期 Beam Search 基準。

這些方法可以保留作離線比較，但目前不進入上層的可選 action。

比較時應至少記錄：

- 插入後的 MK 與 TD
- 求解時間
- 新工單的插入成功率
- 舊工序 machine assignment 是否維持不變
- 舊工序 machine queue 相對順序是否維持不變
- 舊 future operation 的開始時間延後量

## 尚未定義的問題

以下項目目前尚未定案，暫不實作：

1. 模式 2 的「接續排程」是將所有新工單一次交給下層 PPO，還是逐筆加入。
2. 模式 3 要插入所有 buffer 工單，還是只插入急單或其中一部分工單。
3. 模式 3 的急單排序依據，是 due date、slack、剩餘工作量，還是另一個明確規則。
4. 當插入模式找不到合法位置時，應該回退為 `HOLD`、模式 2，還是完整重排。
5. 三種下層模式是否各自使用獨立 PPO，或模式 2 與模式 1 共用目前 PPO 權重。
6. 上層 PPO 的 reward 是否直接使用各模式執行後的 MK/TD，或需要額外處理不同模式的可比較性。
7. 上層動作選擇後，三種模式是否都在同一個 event、同一個時間範圍內比較。

## 目前不納入的內容

- 不在本階段修改現有下層 PPO。
- 不在本階段新增其他插入演算法；先以 `greedy_insertion` 作為後續整合基準。
- 不在本階段修改上層 action space。
- 不在本階段新增或調整 reward。
- 不在本階段決定各模式的訓練資料與訓練比例。
