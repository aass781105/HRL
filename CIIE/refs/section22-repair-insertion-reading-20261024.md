# 2.2 第二、三段：故障修復與新工單插入文獻

日期：2026-10-24。依使用者最新指示，第一段已確認，保留原文；本輪只查找支援第二段「機台故障後以較小範圍調整修復排程」、第三段「新工單到達後以插入減少既有安排變動」的文獻，尚未更動正文或新增正式引用編號。

敘述對象是修復受故障影響的排程，不是以排程演算法維修機台。局部修復、match-up 及插入均須交代實際保留的安排，不能僅因標題含 rescheduling 或 insertion，就推論其只做小幅變動。

## 第二段：機台故障後的局部排程修復

### Qiao 等（2020），新增候選

Qiao, Fei, Ma, Yumin, Zhou, Mengchu, and Wu, Qidi. “A Novel Rescheduling Method for Dynamic Semiconductor Manufacturing Systems.” *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, 50(5), 1679–1689. DOI: [10.1109/TSMC.2017.2782009](https://doi.org/10.1109/TSMC.2017.2782009)。

- 原始來源：[作者所屬大學保存的摘要與書目](https://digitalcommons.njit.edu/fac_pubs/5325/)、[NJIT 研究頁](https://researchwith.njit.edu/en/publications/a-novel-rescheduling-method-for-dynamic-semiconductor-manufacturi/)。本輪讀原始摘要及正式卷期資訊，未取得方法全文。
- 情境：半導體製造中的機台故障、交期變動等事件。
- 特別之處：先辨識 match-up point，將需替換的排程片段限於事件發生與接回點之間；之後接續原有安排，控制擾動傳播。
- 求解：單機導向與機台群組導向的 match-up 重排演算法，重新產生受影響片段。
- 可用於論述：故障後不一定重建全部排程，可只修復一段，再接回原排程。
- 邊界：未核對穩定性公式，不將其直接寫成本文 ASD／Flip／MC；不宣稱僅移動故障機台工序，也不宣稱每次必定很少變動。正式卷期採 2020，不能以 DOI 的 2017 或線上 2018 代替。

### Didden 等（2024），原有 [27]

“Enhancing stability and robustness in online machine shop scheduling: A multi-agent system and negotiation-based approach for handling machine downtime in industry 4.0.” *European Journal of Operational Research*, 316(2), 569–583. DOI: [10.1016/j.ejor.2024.02.006](https://doi.org/10.1016/j.ejor.2024.02.006)。

- [機構原文 PDF](https://pure.tue.nl/ws/portalfiles/portal/324366787/1-s2.0-S0377221724000973-main.pdf)；已讀本地全文 `fulltext/Didden2024.txt` 第 3–5 節，本輪重新核對同工作中心內交換的範圍。
- 特別之處：故障時，透過同一工作中心內機台代理人的協商交換工單；以空間範圍與交換對象限制修復。
- 求解：多代理人協商式局部重排，並以分布估計演算法學習協商效用權重。
- 穩定性：機台改派次數；生產績效為平均加權遲交時間。
- 與 Qiao 的差別：Qiao 以接回時間界定需重排片段；Didden 以工作中心內交換限制調整對象。可共同綜整，無須各寫一大段。
- 邊界：系統仍有新工單到達；故障觸發修復不等於無法處理到達。不能說其保留所有開始時間或所有順序。

### Novas 與 Henning（2010），原有 [40]

“Reactive scheduling framework based on domain knowledge and constraint programming.” *Computers & Chemical Engineering*, 34(12), 2129–2148. DOI: [10.1016/j.compchemeng.2010.07.011](https://doi.org/10.1016/j.compchemeng.2010.07.011)。

- [原文 PDF](https://cepac.cheme.cmu.edu/pasi2011/library/henning/NovasHenningReactiveSchedulingFramework.pdf)；已讀第 5.1.2.3、5.1.3、6、7 節。第 6 節比較設備故障案例，並非只在緒論提到故障。
- 特別之處：區分直接、間接及未受影響工作，允許不同的移動、改派與凍結操作；可凍結未受影響或近期安排。
- 求解：將允許的修復操作轉為限制規劃（CP）限制，分別以最大完工時間或開始時間總偏移求解。
- 穩定性：開始時間絕對偏移、設備指派及開始時間維持比例。
- 邊界：批次製程，不稱為 FJSP；不同限制設定可能准許較大調整，不將整個框架描述成始終只修復受影響工序。

### Akturk 與 Gorgulu（1999），經典補充候選

“Match-up scheduling under a machine breakdown.” *European Journal of Operational Research*, 112(1), 81–97. DOI: [10.1016/S0377-2217(97)00396-2](https://doi.org/10.1016/S0377-2217(97)00396-2)。

- [作者機構原文](https://repository.bilkent.edu.tr/bitstreams/037e0af3-1b51-4ad8-bb06-407d246c1e31/download)。本輪實讀摘要、第 2 節、第 3.1 及 3.2.1 節相關段落。
- 特別之處：選定各機台接回點，利用原排程空檔吸收故障，僅對選定工作與機台集合重排；以回饋程序調整接回點／擴大工作集合。
- 求解：反應式分層排程程序（RHSA）；故障機台子問題使用含支配規則的分枝界限法。
- 邊界：改良型流程式環境（MFS），不是 FJSP；分層程序不是 HRL。若無法接回，可擴大修復範圍，最終仍可能完整重排。尚未核對其全部穩定性量測公式。
- 選用：可作 match-up 的經典來源；若篇幅有限，優先採 Qiao 的直接局部修復與 Didden 的協商，再視 CP 是否增加必要比較決定 [40]。

## 第三段：新工單到達後考量穩定性的插入

### Caldeira 等（2020），新增候選，優先採用

Caldeira, Rylan H., Gnanavelbabu, A., and Vaidyanathan, T. “An effective backtracking search algorithm for multi-objective flexible job shop scheduling considering new job arrivals and energy consumption.” *Computers & Industrial Engineering*, 149, 106863. DOI: [10.1016/j.cie.2020.106863](https://doi.org/10.1016/j.cie.2020.106863)。

- [出版社原始摘要、亮點、緒論及方法概述](https://www.sciencedirect.com/science/article/pii/S0360835220305593)。已核對原始內容，未取得完整 PDF。
- 情境：新工單到達的 FJSP，另含機台開關機與能源考量。
- 特別之處：slack-based insertion rescheduling，以排程鬆弛時間處理新工單插入；不穩定度是正式最佳化目標之一。
- 求解：離散改良回溯搜尋演算法（improved backtracking search algorithm），同時最小化最大完工時間、能源消耗與不穩定度。
- 可用於論述：插入方式與求解目標共同考量既有安排的變動，直接符合本段方向。
- 邊界：原始摘要未展開所有鬆弛時間定義與不穩定度公式；不可把其他文章對其指標的轉述當作已讀原文。暫不主張完全凍結舊工序、只插空檔而不右移，或效果必定優於全面重排。

### Akkan（2015），原有 [33]

“Improving schedule stability in single-machine rescheduling for new operation insertion.” *Computers & Operations Research*, 64, 198–209. DOI: [10.1016/j.cor.2015.05.015](https://doi.org/10.1016/j.cor.2015.05.015)。

- [出版社原始摘要、緒論及解法片段](https://www.sciencedirect.com/science/article/pii/S0305054815001422)。本輪重新核對摘要與單機、規劃階段的定位。
- 特別之處：在新工序插入後，先維持最小最大遲交時間，再改善原工序開始時間的偏移；可比較保留原順序的 SLIDE 與允許重新插入的 REINS。
- 求解：插入啟發式、重新插入局部搜尋，另探討混合分枝界限／局部搜尋。
- 穩定性：新舊開始時間的絕對偏差總和。
- 邊界：單機規劃階段，不是線上 FJSP；不能將全部方法都描述成固定原順序。

### Akram 等（2026），原有 [28]

“A novel multi-objective dynamic flexible job shop scheduling algorithm using reinforced learning based black widow spider algorithm.” *PLOS One*, 21(4), e0347108. DOI: [10.1371/journal.pone.0347108](https://doi.org/10.1371/journal.pone.0347108)。

- [原刊第 3.7.1 節及表 4](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347108)；[本地全文](fulltext/Akram2026.txt)先前已讀，第 2.2 節式 (4) 與本節相互核對。
- 特別之處：依新工單優先等級決定凍結哪些既有工單的機台及時段，其餘工單與新工單共同求解；低優先到達時可凍結所有舊單。
- 求解：BWSA-RL，多目標黑寡婦蜘蛛演算法配合強化學習參數調整。
- 穩定性：機台與開始時間是否改變的指示值；不是時間偏移幅度。
- 邊界：不能把它概括成所有新單都僅插入空檔。部分優先級下仍會重新最佳化可調整舊單；分級本身不是缺點。

## 本輪篩選取捨

- 第一段已有 [1][15][32]，不因這次搜尋重寫或重複長篇介紹。
- [41] 偏好引導 VNS 與 [42] 穩定性獎勵 PPO 可保留為其他方法證據，但不是本次「小範圍修復／插入」主軸的優先來源。
- Al-Hinai 與 ElMekkawy2011 的兩階段 HGA 主要建立可因應故障的預測排程，不能僅因有穩定性就當作故障後局部修復的直接證據。
- Sun 等的 “A rescheduling strategy based on deep reinforcement learning for new order insertion” 原始摘要／結論以完工時間與利用率為目標；目前未核實直接的新舊排程差異目標，不納入本段穩定性核心來源。
- Peng 與 Su2016 的新工單 CP 主要最佳化最大完工時間；不能因採用插入或 CP，就直接稱為穩定性求解。
- 新增候選尚未編入正式參考文獻；不得提前使用 [43] 等未登錄編號。Qiao、Caldeira 及 Akturk 的原文閱讀深度分別列明，後續若需精確公式再補讀。

## 敘事配置

第一段保留已確認的多目標搜尋內容。第二段聚焦故障發生後如何局部修復，以時間片段、允許的操作或工作中心交換形成方法比較。第三段聚焦新工單到達後如何插入，以鬆弛時間、保留順序及優先凍結形成方法比較；同時保留各篇求解演算法。第四段本輪不動，後續正文修訂時再依使用者指定範圍處理。

## 使用者補充：第三段亦須有完整重排並考量穩定性

以下補充優先於上段第三段僅談插入的配置。新工單到達是共同情境；完整重排中以目標控制變動，以及插入中保留安排，均可納入同段比較。不是把完整重排一概寫成未考慮穩定性，也不把穩定性目標誤當成凍結限制。

### Gao 等（2019），既有 [32]：已核實的 FJSP 完整重排範圍

- [機構原文 PDF](https://dr.ntu.edu.sg/server/api/core/bitstreams/83428271-3668-42de-b5f0-fe5bb9190bef/content)、本地 `fulltext/Gao2019_DJaya.txt` 第 II.B 節，本輪重讀：原文明示新工單 J4 與既有工單所有尚未開始工序共同重新安排。
- 不穩定度為既有工序的機台改派百分比，與單項生產績效形成雙目標，以離散 Jaya 求解。
- 因第一段已介紹此篇，不另長篇重述演算法與指標；可在第三段比較範圍時簡短回指。它支持完整重排仍可最佳化穩定性，不能由此斷言一定小幅改動或固定順序。

### Valledor 等（2020），新增候選：明確採用完整重排

Valledor, Pablo, Gomez, Alberto, Priore, Paolo, and Puente, Javier. “Modelling and Solving Rescheduling Problems in Dynamic Permutation Flow Shop Environments.” *Complexity*, 2020, 2862186, 17 pages. DOI: [10.1155/2020/2862186](https://doi.org/10.1155/2020/2862186)。

- [出版社原文](https://onlinelibrary.wiley.com/doi/10.1155/2020/2862186)：本輪讀摘要、第 3 節方法選擇、第 3.1 節穩定性說明及第 3.2 節 Rescheduling Architecture。並非只從綜論推斷其範圍。
- 第 3.2 節明示 complete rescheduling；採週期性、預測反應式架構，處理新工單、機台故障及加工時間變動。
- 求解：重新啟動的迭代 Pareto 貪婪演算法（restarted iterated Pareto greedy, RIPG），同時最佳化最大完工時間、總加權遲交及穩定性。
- 穩定性：與前一重排期間選定的基準排程比較，衡量未開始工單開始時間的絕對偏移，並納入變動距當前重排時點的懲罰。未複製網頁抽取不完整的公式係數。
- 特別之處：允許完整重排，但以穩定性目標評價對原安排的更動；從 Pareto 解中選代表解作為下次基準。
- 邊界：排列式流程排程（permutation flow shop），不是 FJSP。尚未重現演算法或核對每個實驗數值。新增候選尚未分配正式編號。

### 其他候選的核實狀態

本輪另讀 Rangsaritratsamee 等2004 的[原始摘要與緒論](https://www.sciencedirect.com/science/article/pii/S0360835203000950)，以及 Fattahi 與 Fallahi2010 的[原始摘要與可見方法片段](https://www.sciencedirect.com/science/article/pii/S1755581709000455)。兩者可支持以遺傳局部搜尋兼顧效率與穩定性，但本輪未核對全部範圍限制，暫不將其列作已明確證實完整重排的核心來源。

本輪僅更新研究規劃與來源紀錄，正文、第一段及正式書目未更動。

## 使用者授權修改第二、三段：寫入前檢查

本次以現有 Markdown 為底稿，保留第一、四段及 2.1、2.3。新增正式書目 [43] Qiao2020_Matchup、[44] Valledor2020_RIPG、[45] Caldeira2020_IBSA，原有編號不動；書目以 Crossref 與前述原始來源核對。

| 句群 | 必要功能及敘事位置 | 已核對證據／邊界 |
| --- | --- | --- |
| 第二段起句 | 從前段多目標搜尋轉入故障後保留安排的修復 | 由以下三種實際方法綜整，不宣稱所有局部修復效果較佳 |
| Qiao | 以時間區間與接回點限制修復，交代單機／機台群組 match-up 方法 | [43] 作者機構摘要；不寫未讀的公式或具體局部求解子程序 |
| Novas | 以允許的操作限制變動，與 match-up 的區間限制不同 | [40] 第 5、6 節；批次製程、CP、移動／改派／凍結；開始時間偏移評估 |
| Didden | 以交換對象限制變動，補上不同求解機制及量測 | [27] 第 3–5 節；協商式工作中心內交換、改派次數及平均加權遲交 |
| 第三段 Gao | 只補充第一段未交代的完整重排範圍 | [32] 第 II.B 節新單與全部未開始工序；不重述 Jaya 演算法介紹 |
| Valledor | 明確的完整重排＋穩定性目標及不同求解方法 | [44] 第 3.1–3.2 節；排列式流程排程、RIPG、三目標、開始時間偏移 |
| Caldeira | 由完整重排接續插入策略，保留鬆弛時間與回溯搜尋特色 | [45] 原始摘要／方法概述；不推論完全不改舊工序 |
| Akkan | 補充保留順序與重新插入的對照、績效優先條件 | [33] 原始摘要／解法片段；單機規劃，不混稱線上 FJSP |

寫入前逐句檢查：每句均提供不同方法特徵、控制對象或求解資訊；不存在只為轉折而重述背景的長段。第三段的完整重排與插入均已核實含穩定性，但不把兩者當成互斥的演算法分類。原有第四段的學習方法此次不改，也不把其中 [28] 的凍結機制再搬到第三段造成重複。

## 本次寫入後檢查

- 第二段按故障後的修復區間、允許操作與交換對象綜整三篇研究；第三段按完整重排→插入處理綜整四篇，[32] 只補充範圍，沒有重複第一段的演算法介紹。
- 逐句讀回後，將 CP 操作敘述改為「設定各工作可採用的……操作」，並調整第三段開頭，避免相鄰段落都以「針對」起句。
- 機械比較確認只更動第二、三段；第一、四段、2.1、2.3、第一章及既有書目 1–42 均保留。新增 [43]–[45] 的編號、作者、卷期及正式年份核對完成，[29] 仍未使用。
- 範圍差異明示為半導體製造、批次製程、排列式流程排程、FJSP 與單機規劃，未把其他環境混稱 FJSP，也未將完整重排等同沒有穩定性考量。
- 快照、Crossref 資料與檢查結果存於 `CIIE/qa/section22_events_20261024/`。本輪未修改 Word。

## 合併第四段：寫入前檢查

依使用者最新要求，取消獨立的學習式方法段落，依事件將內容整合。原第四段兩篇均處理新工單到達，因此併入第三段；第二段故障修復內容保留。

- [42] Hammami 句保留初始排程偏移與完工時間的加權獎勵、GNN 及 PPO，接在第三段目標求解研究之後。用途是提供不同求解機制，未據摘要推定它必然採完整重排。
- [28] Akram 句合併優先凍結、黑寡婦蜘蛛演算法與強化學習調參，以及機台／時間改變指示。接在插入研究之後，補充保留安排的方式；不稱所有優先級均只插空檔。
- 原第四段的概括起句與比較結句刪除，避免另立學習方法分類而偏離按事件綜整的流程。
- 第一段、第二段及 2.1、2.3 保留，不改書目編號。前版快照為 `qa/section22_events_20261024/02-literature-before-merge.md`。

寫入後已讀回 2.2：現為三段，[28] 與 [42] 均在第三段保留，第四段獨立分類與比較結句已移除。第二段仍只處理故障修復，第一段未改；新增及移動的句子未加入新的原文主張，沿用已核對來源。

## 第三段限於 FJSP 並明示求解方法

最新要求為「解法要有、JSP 不要放」。第三段以 FJSP 為範圍，移除 [42] 一般 JSP，並一併移除 [33] 單機及 [44] 排列式流程排程，避免用不同環境補充此段。僅調整第三段，不將這些文獻設為全篇停用。

寫入前逐句檢查：[32] 句保留新單與全部未開始既有工序的完整重排範圍，明示離散 Jaya 求解，證據為第 II.B–II.C 節；[45] 句維持已核對的鬆弛插入、改良回溯搜尋及三目標，未加入未讀指標公式；[28] 句維持優先凍結、BWSA-RL 搜尋、強化學習調整繁殖與變異參數，以及機台／時間改變指示。三者依完整重排→插入→保留安排推進，不新增研究目的或未驗證的優越性敘述。

前版快照：`qa/section22_events_20261024/02-literature-before-fjsp-only.md`。第一、二段及其他小節保留，原有引用編號不變。
