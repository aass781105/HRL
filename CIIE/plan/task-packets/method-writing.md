# 第三章撰寫與方法檢查

- 僅擁有 chapters/03-method.md 與 plan/review/method-decisions.md，不修改其他檔案。
- 讀 RESEARCH_ARCHITECTURE.md、plan/project-overview.md、plan/outline.md；使用 writing-chapters 之方法從輸入到輸出原則。這是前三章的部分論文，不是完整論文。
- 寫繁體中文 CIIE 研討會第三章「3 研究方法」，約 3000–3800 中文字（不含公式），連貫論述，約8個小節；可一個策略比較表、一個簡潔演算法流程，不要滿篇條列。
- 不需要再次向使用者確認，使用者已提供架構並授權寫完。沒有程式、資料、結果，寫提出的方法；訓練與比較寫規劃，絕不虛構已實作、已測試、改善數值或超參數值。
- 使用引用鍵 [@Schulman2017]（PPO clip 已讀原文 pp3–5），[@Song2022]（工序機台配對與mask概念，原文SecIV 已讀）以及 [@Sutton1999]（理論待讀，可先不引用）；其他內容是本研究設計。
- 必須明確定義無搶占、機台容量、工序先後、到達/釋放時點、completed/running locked；既有future只能從當前時間重排，不能過去開工；due dates全域絕對時間。
- 四動作 HOLD / PPO_RESCHEDULE / PPO_APPEND / GREEDY_INSERTION。release一次處理所有當下Buffer，HOLD讓既有生產繼續。末端final flush固定採安全append且納入TD/穩定性/最後reward，不可略去Buffer拿假低TD。
- 補完原架構未定義處：APPEND採嚴格machine-tail追加，既有機台、相對順序、開始時間均保持；INSERT保持舊機台與相對順序但可向後移動開始時間。新工單在候選策略中按EDD、slack兩種順序；只對新工序搜尋位置；有向工序/機台邊循環候選捨棄、拓樸最早開工解碼、不可把locked往後移動。候選評價0.5MK+0.5TD、不塞進穩定性係數。這些為本文明定的操作化選擇，另記method-decisions。
- r_td只在release checkpoint比較D_q-D_(q-1)，D含完成工單的真實遲交與已排程未完工工單的預測遲交；不包含尚在Buffer工單。跨checkpoint有新增工單，不能把差值說成因果改善。HOLD td=0；buffer負slack在每次事件依原式扣分（承認按事件计价不是时间积分）。S_t與stability cost用不同符號避免衝突。
- ASD、MC在release前未開工共同舊工序集比較；Flip僅同一對工序在前後皆留於相同機台時數相對次序反轉，換機獨立MC计數。各release累加。OBJ = .5MK+.5TD+.001ΣASD+.1ΣFlip+1ΣMC 原係數不改。
- 估算剩餘工時使用可行機台最短時間加總（running僅剩餘時間）；slack與WIP tail基準清楚。高層觀察不包含未來未到達工單資訊；WIP只計已有future的工單。狀態摘要並不保證Markov。
- 事件semi-MDP：Δt是模擬時間，不是solver壁鐘。所有動作可能走同一下次arrival，不能聲稱因動作必然不同duration。採有限episode主規格γ=1保持TD差分望遠鏡性，若γ<1需γ^(Δt/τ)。reward與OBJ不完全一致，不宣稱等價。
- 訓練先下層預訓練、凍結、訓練Gate；完整重排/append不同mask；低層不可行以明確安全append fallback，記錄選擇/實際mode與失敗率。
- 規劃same streams/seeds paired comparisons、固定下層mode、二元Gate、四動作Gate、reward及state消融、多seed、不共享train/test arrival realization、runtime預算相同、係數敏感度；無結果不做有效結論。
- 輸出所有公式用單行 $$ ... $$ LaTex，便於轉OMML。不要先建立Word。
