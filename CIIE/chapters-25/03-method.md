# 3 研究方法

本章說明本研究的階層式排程架構，由高層決定待排工單的釋放與排程模式，再由對應的下層策略產生排程。為釐清各決策的適用範圍，先界定工單與工序的狀態、可調整邊界及評估指標，再說明事件流程、策略設計與驗證方式。

## 3.1 問題定義、排程邊界與評估指標

本研究考慮一般工單與交期較緊迫的急單隨機到達的動態彈性零工式生產排程問題，並以 d_j 表示工單 j 到達時已知的交期。工單到達後進入緩衝區（Buffer），此時緩衝區內的所有工單均尚未納入排程，構成待排工單集合 B_t。已納入排程的工序則依執行狀態分為兩類：已完成或正在加工的工序構成鎖定集合 L_t，後續排程調整不得變更其加工機台與起訖時間；尚未開始加工、可依所選排程模式調整的工序構成未來工序集合 F_t。釋放 B_t 中的工單時會將其工序納入排程並歸入 F_t。F_t 中的工序開始加工後則轉入 L_t。新納入排程或重新排定的工序，其開工時間不得早於當前時間 t，並須遵守工單內的前置順序與可行機台限制；同一機台上的加工區間不得重疊。

生產績效以最大完工時間與總遲交時間衡量。令 J 為單次模擬中所有工單的集合，C_j 為工單 j 的最終實際完工時間。以模擬起點為時間零點，兩項指標定義為：

$$
C_{\max}=\max_{j\in J}C_j,\qquad \mathrm{TD}=\sum_{j\in J}\max\{0,C_j-d_j\}.
$$

最大完工時間反映全部工單完成所需的時間，總遲交時間則反映工單超過交期的累計程度。兩者均於所有工單完成後計算，包含曾於緩衝區等待的工單，以納入釋放決策對最終績效的影響。

排程穩定性衡量每次排程調整對既有工序的影響。令 q 為將 Buffer 中工單納入排程的決策序號，並以該次調整前 F_t 中工序的原排程為比較基準。ASD_q 為這些工序開始時間變動的絕對值總和，MC_q 為更換加工機台的工序數；Flip_q 為調整前後仍在同一台機台加工、但相對順序反轉的工序配對數。單次穩定性成本（Stability Cost, SC）記為 SC_q，累積成本記為 SC_sum，定義為：

$$
\mathrm{SC}_q=0.001\mathrm{ASD}_q+0.1\mathrm{Flip}_q+\mathrm{MC}_q,\qquad \mathrm{SC}_{\mathrm{sum}}=\sum_q \mathrm{SC}_q.
$$

各次調整的成本逐次累加，形成模擬期間的累積穩定性成本，用以衡量既有工序在開始時間、加工機台與相對順序上的變動。

本研究以最大完工時間、總遲交時間與累積穩定性成本評估生產績效及排程穩定性，並沿用下列加權目標作為整體評估依據：

$$
\mathrm{OBJ}=0.5C_{\max}+0.5\mathrm{TD}+\mathrm{SC}_{\mathrm{sum}}.
$$

## 3.2 整體研究架構與事件流程

每個工單到達事件觸發一次高層決策，且同一事件可包含一筆或多筆新工單。事件觸發時，系統以新工單加入後的 $B_t$、現行排程對應的 $L_t$ 與 $F_t$，以及機台占用情形與交期資訊，形成決策狀態。高層策略以動作遮罩排除不可用的排程模式；例如 Buffer 中沒有符合受限插入條件的工單時，該動作不可選。高層策略選擇暫緩釋放（HOLD）、完整重排（PPO_RESCHEDULE）、尾端追加（PPO_APPEND）或受限插入（GREEDY_INSERTION）。HOLD 使工單留在 Buffer，既有排程持續執行；選擇釋放時，系統依所選模式的固定規則納入 Buffer 工單，未選取者仍留在 Buffer。

釋放時，系統根據當前排程快照，將本次納入的工單與可調整工序轉換為靜態排程子問題，並依所選模式設定既有工序的固定範圍。下層策略求得可行排程後，將結果併回現行排程；環境再依更新後的排程執行，直到下一到達事件重新形成決策狀態。到達期間結束時，若仍有待排工單，則以安全尾端追加將剩餘 Buffer 納入排程，再持續模擬至所有工單完成。

## 3.3 上層策略

上層策略採用近端策略最佳化（PPO）[14]，根據 Buffer 工單的數量與交期壓力、在製工單（WIP）的剩餘工作量與預期遲交情形、機台負載與可用時間，以及近期到達間隔與釋放紀錄，判斷是否釋放工單及選擇排程模式。

沿用第 3.1 節的納入排程序號 $q$，令 $D_q$ 為第 $q$ 次調整後的總遲交量估計：已完成工單使用實際完工時間，已排程但未完工工單使用預測完工時間，仍在 Buffer 的工單暫不計入。以 $D_0$ 表示初始排程的對應值，相鄰檢查點的遲交獎勵為：

$$
r_{\mathrm{td},q}=-\lambda_{\mathrm{td}}(D_q-D_{q-1})/\tau.
$$

其中，$\tau$ 為固定時間尺度，$\lambda_{\mathrm{td}}$ 為遲交獎勵權重。另令 $\mathrm{MK}_q$ 為第 $q$ 次調整後依現行排程估計的最大完工時間，$\mathrm{MK}_0$ 為初始排程的對應值；回合終端使用所有工單的最終實際最大完工時間。其獎勵以相鄰檢查點的變化計算，權重為 $\lambda_{\mathrm{mk}}$：

$$
r_{\mathrm{mk},q}=-\lambda_{\mathrm{mk}}(\mathrm{MK}_q-\mathrm{MK}_{q-1})/\tau.
$$

穩定性獎勵使用第 3.1 節的單次成本 $\mathrm{SC}_q$，其權重為 $\lambda_{\mathrm{stab}}$：

$$
r_{\mathrm{stab},q}=-\lambda_{\mathrm{stab}}\mathrm{SC}_q.
$$

另以 $k$ 編號每次上層決策事件，$t_k$ 為事件時間，$B_k^+$ 為動作後仍在 Buffer 的工單集合。令 $\mathrm{slack}_j(t)$ 表示工單 $j$ 的交期扣除時間 $t$ 與估計剩餘工時後的寬裕時間。Buffer 等待壓力按事件計算，$\lambda_{\mathrm{buf}}$ 為其權重：

$$
r_{\mathrm{buf},k}=-\lambda_{\mathrm{buf}}\sum_{j\in B_k^+}\max\{0,-\mathrm{slack}_j(t_k)\}/\tau.
$$

一般事件中，若納入排程並形成第 $q$ 個檢查點，該事件 $k$ 記入 $r_{\mathrm{td},q}$、$r_{\mathrm{mk},q}$ 與 $r_{\mathrm{stab},q}$；選擇 HOLD 時不建立檢查點，這三項獎勵為零，下次納入排程時再與前一檢查點比較。回合終端若仍有 Buffer，安全尾端追加所形成檢查點的遲交、最大完工時間與穩定性獎勵歸入最後一次上層決策。每次上層決策的總獎勵為 $r_k=r_{\mathrm{td},k}+r_{\mathrm{mk},k}+r_{\mathrm{stab},k}+r_{\mathrm{buf},k}$。此獎勵另含 Buffer 等待壓力，且各項回饋的計算時點與權重不同於第 3.1 節的最終評估目標。兩個學習型下層策略完成預訓練並固定參數後，上層 PPO 的訓練流程如演算法 1 所示。

**Algorithm 1. Upper-Level PPO Training Procedure**

```text
Input: Training scenarios; pretrained, frozen policies for full rescheduling
       and tail appending; rule-based constrained insertion method
Output: Trained upper-level policy πθ
Initialize policy πθ and value network Vφ
for each PPO update do
    Clear the trajectory buffer
    for each training episode do
        Reset the environment and obtain the initial observation
        for each job-arrival event k do
            Obtain observation s_k and valid-action mask m_k
            Sample action a_k from the masked policy πθ
            if a_k is a release action then
                Construct a static scheduling subproblem from the current
                snapshot under the selected mode
                Solve it with the corresponding lower-level method and
                merge the solution into the dynamic schedule
            else
                Keep the current schedule and leave pending jobs in Buffer
            end if
            if the arrival horizon ends and Buffer is nonempty then
                Append the remaining jobs safely to the schedule
            end if
            Compute the TD, MK, stability, and Buffer components of r_k
            Advance the simulation to the next event
            Store the observation, mask, action, log probability, value
            estimate, reward, and terminal flag
        end for
    end for
    Compute advantages and returns using generalized advantage estimation (GAE)
    Update πθ and Vφ over multiple minibatch epochs using the PPO clipped
    objective, value loss, and entropy bonus
end for
```

## 3.4 下層策略

完整重排以 F_t 與本次納入排程的 Buffer 工單為輸入，保留 L_t，重新安排可調整工序的機台與順序。完整重排與尾端追加兩個學習型策略均採用 PPO，主要參考 Wang 等人[22]的狀態、動作與獎勵設計，以工序—機台配對作為動作；為處理交期需求，另加入交期與遲交相關資訊，並以多層感知器（MLP）取代原架構中的圖神經網路。排程建構時透過遮罩排除不可行機台、前置工序尚未排定及策略不允許修改的工序，再依當前時間、前置工序完成時間與機台占用情形安排工序。

尾端追加固定所有舊工序的機台、相對順序與開始時間，新工序只能接在所選機台既有尾端之後。追加過程逐步更新機台尾端及工單前置完成時間，故同一機台的新工作不會越過舊工作。受限插入則固定舊工序的機台與相對順序，允許新工序插入其間，使尚未開始的舊工序延後；解碼以舊開始時間作為下界，避免將舊工序提前。兩者對原排程的承諾程度因而不同。

| 下層策略         | 舊工序機台／順序 | 舊工序開始時間 | 新工序位置         |
| ---------------- | ---------------- | -------------- | ------------------ |
| PPO_RESCHEDULE   | 可更動／可更動   | 不早於當前時間 | 與未來工序共同安排 |
| PPO_APPEND       | 固定／固定       | 固定           | 嚴格接於機台尾端   |
| GREEDY_INSERTION | 固定／固定       | 可延後         | 合法機台佇列位置   |

因此，尾端追加不會改變既有工序的開始時間、機台或相對順序；受限插入可能延後既有工序，但不應造成機台改派或相對順序反轉。這些性質作為下層策略的穩定性檢查條件。

插入策略分別依最早交期與最小寬裕時間排列新工單，同值時依交期及工單編號判定；工單內依工序先後搜尋可行機台及插入位置。候選以工單前置邊與機台順序邊建立有向圖，具有循環或要求移動鎖定工序者直接捨棄，其餘以拓樸順序解碼最早可行開始時間。評分時，尚未插入的新工序先以安全追加補成完整排程，再計算 $0.5C_{\max}+0.5\mathrm{TD}$；每一步保留最低評分位置，平手依機台編號及位置索引決定。兩種工單順序的完整解再以相同準則擇優，穩定性係數不加入此內部評分。此搜尋僅改變新工序位置，故舊工序不換機亦不反轉順序。

完整重排與尾端追加分別以快照子問題預訓練，訓練回合以產出完整可行排程為終點，非終端步的獎勵為零，終端獎勵為 $-(0.5C_{\max}+0.5\mathrm{TD})/\tau$。兩種策略分開訓練，以維持各自動作定義的一致性；受限插入採固定搜尋規則，不參與策略訓練。網路與訓練設定由驗證資料決定，測試期間保持固定。

若下層策略超出共同運算預算、未完成排程或違反可行性限制，則回復至決策前狀態，依交期及工單編號排序 Buffer 工單，逐工序安排至可行機台中最早完成的尾端位置；若候選位置同分，取機台編號較小者。此備援程序在每道工序至少有一台可行機台且加工時間有限時可產生可行排程，並記錄原選策略、實際執行策略與失敗原因。

方法驗證使用相同的初始排程、工單到達序列、交期及配對亂數種子，涵蓋一般、急單與群聚到達情境。比較對象包括固定間隔納入排程、僅於終端納入 Buffer 工單、到達時固定採用單一排程策略，以及固定下層策略搭配二元暫緩／納入決策，藉此檢視釋放時機與排程模式選擇的作用；另透過移除穩定性獎勵、調整遲交獎勵時點及刪減狀態特徵進行消融分析。

訓練、驗證與測試使用不同的到達序列；各方法以多個訓練種子訓練，並共用測試序列。除最大完工時間、總遲交時間、加權目標與穩定性分項外，亦記錄 Buffer 等待、動作比例、可行率、備援率及運算時間。比較採配對差值與信賴區間，並檢查獎勵權重、事件密度與運算預算的敏感度；跨方法計算成本則分列下層預訓練、高層訓練與測試推論時間[16]。若比較需逐實例訓練的方法，該訓練時間亦納入相應實例的運算成本，避免與預訓練後直接推論混為一談[19]。每次排程決策採相同運算上限，並另報整回合累計運算量。
