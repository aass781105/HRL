# HRL 與 hyper-heuristic 原文閱讀紀錄

閱讀日期：2026-09-16。本文只作證據與方法邊界紀錄，不是論文章節正文。

## 1. 書目、來源與實際閱讀範圍

### Sutton、Precup 與 Singh（1999）

Sutton, R. S., Precup, D., & Singh, S. (1999). Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning. *Artificial Intelligence, 112*(1–2), 181–211. https://doi.org/10.1016/S0004-3702(99)00052-1

- [原文下載來源](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf)；本機檔 `refs/fulltext/Sutton1999.pdf`，42 頁作者稿；本文以下頁碼均指這份 PDF 的頁碼，不等同出版頁碼。
- pypdf、pdfplumber、pdfium 的文字抽取均受原 PDF 字型編碼影響而嚴重亂碼；**沒有把抽取成功當作讀畢**。改以本機 PDF 逐頁影像閱讀 PDF pp. 1、3–20、35–37：涵蓋導論後段、§1 MDP、完整 §2 Options、完整 §3 SMDP 方法、§4 開頭、§7 後段與完整 §8 Conclusion。未逐頁閱讀 §4 後續及 §5–7 主體，不聲稱全文逐字讀畢。
- `Sutton1999.txt` 只保留抽取結果以供追蹤，不能直接用來引文；本紀錄的公式與論點已由頁面影像核對。書目卷期與頁碼另以 [出版商頁面](https://www.sciencedirect.com/science/article/pii/S0004370299000521)核對。

### Burke 等人（2013）

Burke, E. K., Gendreau, M., Hyde, M., Kendall, G., Ochoa, G., Özcan, E., & Qu, R. (2013). Hyper-heuristics: A survey of the state of the art. *Journal of the Operational Research Society, 64*(12), 1695–1724. https://doi.org/10.1057/jors.2013.71

- [原文](https://people.cs.nott.ac.uk/pszrq/files/HHSurveyJORS2013.pdf)；本機 `refs/fulltext/Burke2013.pdf`，29 頁作者稿。pypdf 抽取為同名 txt，頁標記保留。
- 精讀 PDF p. 1、pp. 3–4、7–9、20–22，涵蓋 §3 分類、§4.1 定義、§4.1.7 討論、§4.2 與 §4.2.1 的選擇及接受架構、§4.2.2 範例、§6 Related areas、完整 §7 Discussion and future work；另讀 §5.6 尾段。應用案例清單與其餘 §4–5 並未逐篇追查，不把 survey 的轉引視為已讀那些研究。
- 出版資訊由 [作者機構典藏](https://nottingham-repository.worktribe.com/output/1000431/hyper-heuristics-a-survey-of-the-state-of-the-art)核對，典藏說明此 PDF 為 post-peer-review、pre-copyedit 版本，出版版頁碼不能直接以 PDF 頁數換算。

### Dietterich（2000）

Dietterich, T. G. (2000). Hierarchical reinforcement learning with the MAXQ value function decomposition. *Journal of Artificial Intelligence Research, 13*, 227–303. https://doi.org/10.1613/jair.639

- [原文下載來源](https://aima.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/dietterich-2000.pdf)；本機 `refs/fulltext/Dietterich2000.pdf`，77 頁。pypdf 同名 txt 有字內空格和特殊符號轉碼，英文論述仍可閱讀；數學符號引用以其語義重述，不直接貼上亂碼。
- 精讀 PDF p. 1、pp. 12–16、21–24、27–28、34–48、71–74：含 §3.2–3.3 子任務與價值分解、完整 §4.1 最適性比較、§4.2 開頭與 Theorem 3 條件、完整 §5.1–5.2 狀態抽象及定理、§5.3 問題引入、完整 §8 討論與 §9 結論。未完整讀所有收斂證明、實驗及 related work，不宣稱全文逐字讀畢。
- 此 PDF 為出版頁碼 227–303，PDF 第 p 頁對應印刷頁 p+226。例如 Theorem 4 在 PDF p. 46／出版 p. 272。

## 2. Sutton（1999）：本研究可以引用什麼

| 可支持的論點 | 原文位置 | 使用條件與不能延伸之處 |
|---|---|---|
| options 將單步動作擴展為可持續多步的策略，三個構成為啟動集合 I、內部策略 π、終止規則 β | §2，PDF pp. 7–9 | 必須交代什麼時候可選、選後怎麼執行、什麼事件交還控制權；四個模式名稱本身不是完整 option 定義 |
| 高層可選擇一個 option，執行至其終止後再選擇下一個 | §2，PDF p. 9 | 若高層能任意中斷，需另定中斷機制；若每次選擇只產生單次排程修改，其時間延伸部分應說明為修改後至下一到達事件間的執行 |
| 給定底層 MDP 與固定 options 集合，執行每個 option 至終止所形成的決策過程為 SMDP | §3 Theorem 1 與證明，PDF pp. 10–11 | 起始狀態與 option 必須足以決定獎勵、下一狀態與持續時間的聯合分布；此定理不證明任意人工特徵向量皆為 Markov |
| 高層 transition 應記錄累積折扣獎勵和持續步數；bootstrap 使用 γ^k | §3，PDF pp. 11–13，式 (6)–(12)；§3.2，PDF p. 19 | k 為底層時間步數，並非自動等於 PPO 內部推論步數、搜尋迭代數或 CPU 秒數 |
| options 限制策略集合，所得最優值可能低於完整 primitive-action 最優值 | PDF pp. 12–14 | 可引用為設計取捨，不能宣稱 Gate 能達到全域最優 |
| 時間抽象可能加速規劃或學習，但不保證總計算成本下降 | §3.1，PDF p. 18；§8，PDF pp. 36–37 | 貪婪插入較快、Gate 減少重排次數等主張須由本研究量測；原文甚至說不當增加 options 可能拖慢規劃 |

適合方法章採用的關係式（本研究重新命名符號）：在第 e 次到達事件時間 t_e 作出模式選擇 m_e，令 τ_e=t_{e+1}−t_e。若時間以離散基準步數 k_e 計量，則 R_e=Σ_{j=0}^{k_e−1}γ^j r_{t_e+j+1}，且回報遞迴為 G_e=R_e+γ^{k_e}G_{e+1}。若研究實際使用「每到達事件固定折扣 γ」，應誠實說明這是以事件序號為時間尺度的折扣目標，不能宣稱已按實際經過時間折扣。連續時間可另選 exp(−ρτ_e)，但這是本研究建模選擇，不能寫成 Sutton 本文提供的原式。

## 3. Burke（2013）：為什麼 Gate 更直接對應策略選擇

| 可支持的論點 | 原文位置 | 本研究的適當解讀 |
|---|---|---|
| hyper-heuristic 搜尋的是 heuristics 或其組件所構成的空間 | §3，PDF p. 3；§7，PDF p. 21 | 高層在既定四種反應模式中選擇，較直接對應 selection 的思想；底層才產生或修改排程 |
| selection 是選既有 heuristics；generation 是用組件生成新 heuristics | §3，PDF p. 3 | Gate 學會何時呼叫 PPO 或 greedy 不等同自動生成新的 heuristic |
| constructive 方法延伸部分解；perturbative 方法修改完整候選解 | §3，PDF p. 3；§4.1，p. 4；§4.2，pp. 7–8 | 本研究應以保留哪些舊決策、允許改動哪些工序與位置界定模式，不能只以「PPO」或「greedy」名稱判斷修改範圍 |
| 啟發式選擇和新解接受是可分離元件 | §4.2，PDF p. 8 | Gate 選了某模式之後，仍須定義可行性檢查、接受、回復或 fallback；HOLD 可以作為保留現況的反應模式 |
| 強化學習可作為高層選擇機制 | §4.2.1，PDF pp. 8–9 | 可以引用其概念關聯；該 survey 的 RL 範例多為 heuristics 分數更新，不能當成 PPO 或本研究 Gate 的直接效能證據 |
| online learning 在解當前實例時學習；offline learning 用訓練實例取得可重用知識 | §3，PDF p. 3；§7，PDF p. 21 | 若先訓練後凍結 Gate／PPO，在線遇到工件才推論，是「離線訓練、線上決策」，不是因有即時決策便稱 online learning |
| 跨問題泛用性依賴問題無關高層資訊與問題專屬底層元件的介面 | §7，PDF pp. 21–22 | 若 Gate 特徵大量使用 FJSP 專屬量，不要宣稱已達跨領域 hyper-heuristic 的泛用性；可保守稱受 selection hyper-heuristic 啟發的階層化模式選擇 |

**與 HRL 的差異（綜合推論）**：hyper-heuristic 描述「選擇哪種解題方法」的搜尋層次；HRL／options 還要交代子策略、時間延伸與終止如何組成序列決策。二者可重疊，但存在高層 selector 不足以直接證成某一 HRL 理論模型。較合適的定位為「到達事件驅動之階層化策略選擇架構」，並用 options 作時間抽象的建模依據；若尚未驗證充分狀態及 SMDP 更新，稱「具有 semi-MDP 時間結構的決策建模」比直接聲稱已滿足其全部理論條件更精確。

## 4. Dietterich（2000）：應引用為概念背景與限制

MAXQ 的具體內容是子任務圖、子任務終止條件、pseudo-reward，以及 Q(i,s,a)=V(a,s)+C(i,s,a) 的加性價值分解（§3.2–3.3；PDF pp. 12–16／出版 pp. 238–242）。它不是「高層 Gate 搭配低層 PPO」的通用同義詞。本研究未實作 completion function C、MAXQ-Q 更新與相應子任務圖，便不應寫成 MAXQ 架構、MAXQ 改良法或借用 MAXQ 收斂保證。

- **階層的限制與最適性**：§4.1（PDF pp. 21–24／出版 pp. 247–250）區分全域最優、在給定階層中的最優，以及子任務在固定下層策略下各自最優的 recursive optimality。這些並不相同；不當 pseudo-reward 可造成任意差的 recursive-optimal 解。Gate 從四模式選擇也會限制可達策略集合，但其具體損失必須另行驗證。
- **固定下層的意義**：§3.3 Theorem 1（PDF p. 15／出版 p. 241）以固定子策略得到 stationary SMDP。若本研究先預訓練 PPO，再固定 PPO 訓練 Gate，這可作為減少上層環境非定態性的設計理由；不能說因此自動滿足所有馬可夫或收斂條件。
- **狀態抽象不是任意統計摘要**：§5.1（PDF pp. 34–45／出版 pp. 260–271）提出 Max Node Irrelevance、Leaf Irrelevance、Result Distribution Irrelevance、Termination、Shielding 五類條件。Max Node Irrelevance 涉及轉移分布因子化，以及子任務價值與 pseudo-reward 對被忽略變數的一致性（Definition 12，PDF p. 36）。若用機台平均負載、平均鬆弛時間等摘要，仍可能把不同工序先後、可用機台集合、剩餘加工時間結構映為同一向量，故不能僅引用此文便稱這些摘要保留 Markov 性。
- **duration 也影響抽象安全性**：§5.1.3（PDF pp. 41–42／出版 pp. 267–268）說明在折扣問題中，即使結果狀態相同，持續時間分布差異仍會透過 γ^N 改變價值；無折扣累積獎勵時可弱化部分條件。本研究不能忽略事件間隔卻同時聲稱按實時間折扣。
- **收斂定理條件**：Theorem 3（PDF p. 27／出版 p. 253）與 Theorem 4（PDF p. 46／出版 p. 272）有 proper episodic MDP 或折扣無限期 MDP、bounded rewards、ordered GLIE、學習率條件（和發散、平方和收斂），加上適用的安全抽象等假設。這是 MAXQ-Q／MAXQ-0 的條件式理論結果，不能轉移成神經網路 PPO 或 DQN selector 的一般保證。
- **討論與結論**：§8–9（PDF pp. 71–74／出版 pp. 297–300）強調子任務重用、抽象與最適性之間的取捨。適合用來說明研究設計理由和限制，不支持「階層式方法必然優於單層方法」。

## 5. 對本研究四模式定義的檢查事項

以下為依三篇理論推導的寫作／模型核對事項，**不是上述文獻提出的四種模式**：

1. 共通決策時點：工件到達時整理在製與待排程資訊，Gate 在可行模式集合中選擇；新工件到達、工序完成、機台空閒與 episode 結束不可混為同一事件。
2. HOLD：須交代新工件在待派佇列中如何等待，以及下次何時重新處理；既有排程繼續執行並不等於機台全部停止。不得让 HOLD 造成尚未納入排程的工件從目標值或 episode 終止判斷中消失。
3. PPO_RESCHEDULE：具體寫明哪些未開始工序可重排、是否允許機台重指派；已完成與正在加工工序是否鎖定，應依原架構明定。
4. PPO_APPEND：具體寫明「追加」是否限制於機台序列尾端、是否保留舊工序順序及開始時間；若仍能搬動舊工序，便不應與 reschedule 只靠名稱區分。
5. GREEDY_INSERTION：具體寫明插入可用空隙／位置、對既有開始時間或順序的影響、成本準則；greedy 一詞不代表保證無擾動或必然最快。
6. 每模式交還控制權的時間點、區間獎勵、實體時間 τ、計算延遲是否加入環境，必須一致。若只以「呼叫排程器完成」作 option 終止，不能又把下次到達前的生產時間稱成同一 option 的持續時間，除非已在定義中納入。
7. 寫作採「摘要觀測向量」或「狀態特徵表徵」；在未證明充分性前，避免「該向量完整描述系統，故滿足 Markov 性」。必要時承認這是部分資訊下的近似決策策略。
8. 方法主張與驗證分開：文獻支持分層、時間抽象與策略選擇的建模動機；是否降低 tardiness、降低 makespan、提高穩定性或縮短計算時間，均須由研究實驗回答，不能提前寫成已獲證實結果。

## 6. 可直接交給正文撰寫者的引用對照

- 說明「依情境選擇不同排程反應方法」：優先引 Burke et al.（2013），§3、§4.2.1。
- 說明「高層與底層的不同時間尺度、動作持續時間、啟動與終止」：引 Sutton et al.（1999），§2–3。
- 說明「階層可促進子任務重用，但有抽象與最適性的取捨」：引 Dietterich（2000），§4.1、§5、§8。
- **不要寫**「根據 MAXQ，四個動作即可保證分解最優」、「PPO 可保證在本研究收斂」、「高層狀態統計值充分描述全部排程狀態」、「options 一定降低總運算成本」。
