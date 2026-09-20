# 排程學習文獻原文閱讀紀錄（新增五篇）

本紀錄對應 `learning.json`，五篇皆已取得並閱讀作者公開的原文 PDF，閱讀範圍包含問題設定、方法與結論，而非只讀摘要。以下頁碼均指本地 PDF 頁碼；正式卷期頁碼另列於書目。未逐頁讀完的附錄、表格或參考文獻不列為已核實範圍，不以綜述的引用清單替代各篇原文閱讀。

## 書目與版本核對

| Key | 正式引用版本 | 實讀版本／本地檔 | 書目核對來源 |
|---|---|---|---|
| Zhang2020 | Zhang, Song, Cao, Zhang, Tan, & Xu (2020). *Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning*. NeurIPS 33, 1621–1632. | [作者 arXiv 原文](https://arxiv.org/pdf/2010.12367)，17頁，`refs/fulltext/Zhang2020.pdf` | [NeurIPS原始會議目錄](https://papers.nips.cc/paper/2020/hash/11958dfee29b6709f48a9ba0387a2431-Abstract.html)、[作者機構典藏](https://ink.library.smu.edu.sg/sis_research/8133/) |
| Park2021 | Park, Chun, Kim, Kim, & Park (2021). *Learning to schedule job-shop problems: representation and policy learning using graph neural network and reinforcement learning*. IJPR 59(11), 3360–3377. | [作者 arXiv 原文](https://arxiv.org/pdf/2106.01086)，20頁，`refs/fulltext/Park2021.pdf` | [DOI](https://doi.org/10.1080/00207543.2020.1870013)、Crossref、[KAIST典藏](https://pure.kaist.ac.kr/en/publications/learning-to-schedule-job-shop-problems-representation-and-policy-/) |
| Tassel2021 | Tassel, Gebser, & Schekotihin (2021). *A Reinforcement Learning Environment For Job-Shop Scheduling*. arXiv:2104.03760. | [作者 arXiv v1 原文](https://arxiv.org/pdf/2104.03760)，9頁，`refs/fulltext/Tassel2021.pdf` | 原文首頁與[arXiv識別DOI](https://doi.org/10.48550/arXiv.2104.03760)；不虛構正式期刊卷期 |
| Wang2024 | Wang, Wang, Sun, Deng, & Chen (2024). *Flexible Job Shop Scheduling via Dual Attention Network-Based Reinforcement Learning*. IEEE TNNLS 35(3), 3091–3102. | [作者 arXiv 原文](https://arxiv.org/pdf/2305.05119)，11頁，`refs/fulltext/Wang2024.pdf` | [正式DOI](https://doi.org/10.1109/TNNLS.2023.3306421)及Crossref |
| Smit2025 | Smit et al. (2025). *Graph neural networks for job shop scheduling problems: A survey*. Computers & Operations Research 176, 106914. | [作者 arXiv v3 原文](https://arxiv.org/pdf/2406.14096)，45頁，`refs/fulltext/Smit2024.pdf` | [正式DOI](https://doi.org/10.1016/j.cor.2024.106914)、Crossref、[TU/e典藏](https://research.tue.nl/nl/publications/graph-neural-networks-for-job-shop-scheduling-problems-a-survey-2/) |

版本注意：Zhang2020 原文末作者署名為 Chi Xu，會議目錄顯示 Xu Chi，本記錄依原文作 Xu, C.；沒有核對到正式會議 DOI，故留空。Wang 的 arXiv 年與 DOI 字串含2023，正式卷期年為2024。Smit 的下載檔名保留預印本年2024，正式引用 key 與年份為 Smit2025；不得因 DOI 字串含2024改用2024。完整作者列表在 JSON。

## 原文閱讀與可引用論點

### Zhang2020：由圖表示直接學習工序派工

實讀：p.1、pp.3–6（§3、完整§4、§5實驗設置）、p.9（實驗末段、完整§6及Broader Impact）。其餘效能表及補充材料未逐表核實，不引用提升百分比。

- §3–4.1（pp.3–4）研究標準 JSP：每道工序的加工機台已指定，保留工序先後與機台容量限制，以 makespan 為目標。動作選擇當前可排工序，環境安排加工時點。因此它可支持「直接學習工序派工」，不能稱為可替代機台的 FJSP 聯合選擇。
- §4.2（p.5）以 GIN 對修改後的析取圖產生工序及全圖嵌入，節點包括是否已排程與完工時間下界等資訊，並採較稀疏的加邊處理。共享參數與圖聚合容許不同規模輸入，沒有宣稱任意分布下皆能泛化。
- §4.1（p.4）相鄰 makespan 下界差獎勵，在 γ=1 時可望遠鏡相消為初始下界減最終 makespan。此等價需終態下界等於實際 makespan；不能移植成任意加權多目標獎勵的保證。
- §4.3、§5（p.6）使用 PPO、生成訓練實例及未見實例測試；這與 Tassel 的單實例訓練目標不同。§6（p.9）把不確定性及其他 shop 擴充列為未來工作，不能寫成已完成動態 FJSP。

正文位置：2.4 的動作粒度、圖表示與 PPO。第3章若比較差分獎勵，必須另推導本文交期、完工與穩定性項的目標關係。

### Park2021：關係別圖聚合與有效派工時點

實讀：p.1、pp.4–9（完整§3–4、§5.1–5.3及§5.4開頭）、pp.16–17（運算時間、完整§8）。

- §3.1–4.1（pp.4–7）節點描述工序加工、等待、剩餘等狀態，分別聚合前序、後序與共享機台鄰居，再形成全局表示。此處可支撐圖關係需要保留的論述，而非主張所有摘要統計皆有 Markov 充分性。
- §3.2–3.3（pp.5–6）把有選擇空間的派工時點作為代理決策點，略過無選擇的 transition，累積中間獎勵。原文區分模擬時間與 transition 序號並採半 MDP 描述。這有助於說明事件索引不同於加工時間，但其決策事件不等於本文的新訂單釋放事件。
- §4.2、§5.3（pp.8–9）actor 僅對可行工序評分，critic 使用圖層級特徵，以 PPO 聯合學習。
- §5.2（p.8）負等待工件數稠密獎勵被作者視為與 makespan 相關，不能寫成相等；§8（pp.16–17）也指出規模增加時的圖運算成本，以及 flexible shop、tardiness 等延伸方向。

正文位置：2.4 的圖表示及事件間累積回饋；第3章的事件索引說明。限制：靜態標準 JSP 的狀態隨時間更新，不等於已測試隨機新單到達。

### Tassel2021：環境語義、No-Op及單實例訓練

實讀：p.1、pp.3–7（完整環境、方法、實驗、結論）；p.2背景及pp.8–9參考文獻未逐頁閱讀。

- Basic Environment（p.3）：單一 dispatcher 選 job 或 No-Op，以布林合法動作向量表達約束；無法再配置工序時，環境跳至下一個有意義時間點。
- Search-space Reduction（pp.3–4）：No-Op 受到額外條件與領域剪枝限制。等待後，部分原已可選的工作會維持不可選直到出現新候選；另有 non-final prioritization 等設計。效能應歸因於代理與環境共同設計，不能寫成 PPO 單獨勝過全部基線。
- Reward Function（pp.4–5）：回饋使用配置加工量與機台 idle holes，與 makespan 有關但不是同一量。State Representation、Action Selection（p.5）：每工件7個特徵展平送入 MLP，再遮罩非法動作。
- Training Process、Comparison with Literature Results（pp.6–7）：以每一實例限時訓練並記錄最佳排程；原文明確區分這種作法與先在生成實例預訓練、再對未見實例推論的政策泛化。因此不能把此文結果當成部署時不需重新訓練的推論結果。

**與本文 HOLD 的必要區分：** Tassel 的 No-Op 是下層派工暫不把當前工序配置到可用機台，並受其特定合法性與剪枝規則約束；本文 HOLD 是上層在新訂單到達後，選擇保留待釋放工件並維持既有排程的控制決策。兩者的決策時點、受控對象、等待成本及後續可行行動不同。此文能支持「等待需明確環境語義與遮罩」，不能證明本文 HOLD 的交期或穩定性效益。

正文位置：2.4 的環境／遮罩與訓練成本；2.5及第3章界定 HOLD。本文不同狀態摘要不能借用該文對其特徵 Markov 性的宣稱。

### Wang2024：FJSP工序–機台聯合動作與雙重注意力

實讀：p.1、pp.3–7（完整§II–III、§IV.A–C開頭）、p.10（§IV.E、完整§V、附錄特徵定義大部）；未逐表核實全部效能表。

- §II.A（p.3）明列所有工件在 Ts=0 到達；研究靜態 FJSP、不可中斷、makespan 最小化。不能因環境隨加工時間推進，就稱其已處理隨機插單。
- §III.A（pp.4–5）動作為可立即加工的工序–機台配對；隨排程進展移除不再與後續決策有關的工序及機台。若本文需要對舊排程計算偏離，仍須保留所需基準資訊，不能無條件複製此刪除策略。
- §III.B（pp.5–6）DANIEL 分別處理工序前後序關係及機台對共同可加工工序的競爭；§III.C–D（p.6）將工序、機台、全局與配對特徵共同評分，以 PPO 訓練直接建構排程。
- §III.A（p.5）使用下界差分回饋，γ=1 時對應最終 makespan；§V（p.10）把新工件到達等動態不確定性列為後續方向。

正文位置：2.1與2.4，對比標準 JSP 的工序選擇與 FJSP 的配對選擇；2.5界定本文是在事件時點控制重排自由度。沒有 tardiness、排程穩定性或本文四模式 Gate 的直接效果證據。

### Smit2025：分類、比較條件與實務研究限制

實讀：pp.1–8（導論、完整§2）、pp.11–14（§4.1後段、§4.2.1–4.2.2）、pp.30–37（完整§5–7）。未逐篇核對該綜述所有被引研究，不能擴張已讀篇數。

- §2（pp.5–7）區分 JSP、FJSP、dynamic JSP 與 dynamic FJSP。是否有可替代機台、是否有時間變化事件，是不同比較維度。
- §4.2.2（p.14）整理部分排程／問題圖的狀態、工序與工序–機台配對的行動差別。可支持文獻比較欄位，不能把所有被綜述方法當成本研究已驗證基線。
- §5.1（pp.30–31）指出不同圖表示尚無一致最佳方案；基準、目標、計算條件差異限制跨研究比較。§5.2及§6（pp.31–35）區分建構式派工與搜尋／改進方法，訓練成本應與推論或搜尋成本分開。
- §6–7（pp.35–37）討論實務多目標、約束、穩健性、可解釋性與動態 benchmark。這些可用於設定評估範圍，不能當作本研究 Gate 新穎性或效果的證明。

正文位置：2.4末段的比較原則、2.5研究範圍、第3章評估公平性。避免使用綜述中的「首次」「最佳」等需要另查原文的強宣稱。

## 可直接採用的對照表

| 文獻 | 問題／目標 | 主要決策 | 訓練與應用方式 | 與本文最相關限制 |
|---|---|---|---|---|
| Zhang2020 | 靜態標準JSP／makespan | 可排工序 | 生成實例訓練，未見實例測試 | 不決定替代機台，未驗證插單或穩定性 |
| Park2021 | 標準JSP／makespan導向 | 可用機台之工序 | 學習圖表示及派工政策 | 有效派工事件不是新單釋放事件；代理reward不等於makespan |
| Tassel2021 | 靜態標準JSP／makespan | job或受約束No-Op | 每實例限時訓練，取最佳解 | No-Op不是待釋放池HOLD；須納入訓練時間及環境剪枝 |
| Wang2024 | 所有工件同時到達FJSP／makespan | 可行工序–機台配對 | 學習雙重注意力與PPO政策 | 動態到達屬未來方向，未測本文多目標 |
| Smit2025 | 跨JSP/FJSP及變形的綜述 | 多種粒度 | 文獻分類與討論 | 只支持綜合觀察，不是Gate的效果實驗 |

五篇可以補強「圖表示—動作粒度—環境語義—訓練成本」的文獻脈絡；本文的動態釋放、穩定性計算與四模式控制效果仍須由本文方法定義及後續實驗驗證。
