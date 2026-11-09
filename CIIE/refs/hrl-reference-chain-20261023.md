# HRL 於動態排程與重排程：引用鏈增補

整理日期：2026-10-23。依使用者要求，先沿既有文獻的參考文獻回溯，再補充相關新研究。本輪僅建立候選與閱讀紀錄，未改動 1.1、1.2 或 Word，未新增正文引用編號。

後續範圍修正：使用者明確指定要以 Lei 等人（2024）為起點，最新查找結果見 [Lei2024 相關文獻](lei2024-related-reading-20261023.md)。本檔保留先前 Xu2025 起點的查找過程及已核實內容，不再作為目前搜尋主軸。

## 查找路徑

以本稿 [26] Xu 等人（2025）的原始 PDF 為主要起點，並延伸至本稿 [23] Wu 等人（2023）：

| 起點與原文書目位置 | 找到的文獻 | 核對結果 |
| --- | --- | --- |
| [26] 參考文獻第 34 筆，PDF 第 38 頁 | Luo 等人（2021），THDQN | 出版社摘要、緒論及方法概述片段；Crossref 書目 |
| [26] 參考文獻第 35 筆，PDF 第 38 頁 | Luo 等人（2022），HMAPPO | IEEE 原始摘要及出版資訊；Crossref 書目 |
| [26] 參考文獻第 38 筆 → 本稿 [23]，再讀其第 9 筆，PDF 第 26 頁 | Chang 等人（2022），HRL | 出版社完整 PDF；方法相關章節及書目 |
| Chang 等人（2022）第 14 筆，PDF 第 24 頁 | 再次指向 Luo 等人（2021） | 交叉確認引用鏈 |

起點 PDF：[Xu2025_DLIDQN.pdf](fulltext/Xu2025_DLIDQN.pdf)。起點的書目數字是各篇內部編號，不等於本稿編號。

Ding 等人（2025）與 Wu 等人（2026）來自補充檢索，尚未核實它們與上述起點之間的直接引用關係，不能寫成沿既有參考文獻找到的兩篇。IEEE／ScienceDirect 部分頁面直接開啟受限，實讀的是搜尋工具所回傳的出版社原始摘要、緒論及章節片段，不宣稱取得付費全文。

## 四篇可優先補入比較的候選

### Luo 等人（2021）：上層選目標、下層選複合派工規則

Luo, Shu, Zhang, Linxuan, and Fan, Yushun (2021). “Dynamic multi-objective scheduling for flexible job shop by deep reinforcement learning.” *Computers & Industrial Engineering*, 159, 107489. DOI: [10.1016/j.cie.2021.107489](https://doi.org/10.1016/j.cie.2021.107489)。

- 原始來源：[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0360835221003934)。
- 情境：新工單到達的動態 FJSP。摘要開頭雖提到機台故障的一般背景，正式研究情境明列新工單插入，不能因此另寫成已研究故障事件。
- 方法：THDQN；上層依狀態選擇暫時最佳化目標，下層選擇複合派工規則，安排工序與機台。
- 目標：總加權遲交與平均機台利用率。上層有四種目標／獎勵形式，下層有六種複合規則。
- 實讀範圍：出版社原始摘要、緒論、問題與方法概述片段，未取得完整 PDF。上述分工由原始摘要直接支持。
- 可用於 1.2：支持「依生產狀態調整最佳化目標，由下層執行派工」這一類 HRL 分工，亦可作為 [26] 的前置脈絡。
- 不可擴張：不能憑摘要認定其所有狀態、約束或實驗均未間接考量穩定性；可準確說其已列出的兩項最佳化目標不是新舊排程差異。

### Luo 等人（2022）：目標、工單與機台分層協作

Luo, Shu, Zhang, Linxuan, and Fan, Yushun (2022). “Real-Time Scheduling for Dynamic Partial-No-Wait Multiobjective Flexible Job Shop by Deep Reinforcement Learning.” *IEEE Transactions on Automation Science and Engineering*, 19(4), 3020–3038. DOI: [10.1109/TASE.2021.3104716](https://doi.org/10.1109/TASE.2021.3104716)。

- 原始來源：[IEEE](https://ieeexplore.ieee.org/document/9521514/)。
- 情境：新工單插入、機台故障，另有部分工序不可等待的製程限制。
- 方法：HMAPPO，包含目標代理人、工單代理人與機台代理人；上層定期選擇暫時目標，下層分別選擇工單選擇規則與機台指派規則。
- 原始摘要明列五種工單規則、六種機台規則；緒論寫作不需要展開數量。
- 實讀範圍：IEEE 原始摘要及出版資訊，未取得完整方法 PDF。因此本輪不對完整目標式、穩定性定義或所有動作作否定判斷。
- 可用於 1.2：支持 HRL 不只用於單一規則選擇，亦能將目標控制與不同執行決策分層處理；與本研究使用 PPO 的方法背景相關，但不能因此當成相同上層動作架構。
- 年份：IEEE 顯示線上發表日 2021-08-24，正式卷期為 2022 年 10 月，正文採 2022。

### Chang 等人（2022）：結合生產偏好的目標與派工分層

Chang, Jingru, Yu, Dong, Zhou, Zheng, He, Wuwei, and Zhang, Lipeng (2022). “Hierarchical Reinforcement Learning for Multi-Objective Real-Time Flexible Scheduling in a Smart Shop Floor.” *Machines*, 10(12), 1195. DOI: [10.3390/machines10121195](https://doi.org/10.3390/machines10121195)。

- 原始來源：[出版社文章](https://www.mdpi.com/2075-1702/10/12/1195)、[出版社 PDF](https://mdpi-res.com/d_attachment/machines/machines-10-01195/article_deploy/machines-10-01195.pdf)。
- 本地：[PDF](hrl-reference-chain-20261023/Chang2022_HRL.pdf)、[文字](hrl-reference-chain-20261023/Chang2022_HRL.txt)。
- 情境：隨機工單到達的多目標動態 FJSP，並以齒輪加工車間作應用。
- 方法：上層選擇暫時生產目標，下層依該目標選擇派工規則，並將決策者對生產目標的偏好作為狀態特徵。
- 主要目標：提前／遲交懲罰及總機台負載。這些不等於新舊排程的時間偏移或機台改派成本。
- 實讀範圍：PDF 第 1 頁摘要、第 8–9 頁階層分工與輸出、第 12–13 頁目標與獎勵、第 24–25 頁書目；未逐表重算實驗。
- 與本稿 [4] 區別：同為 Chang 等人 2022 年作品，但 [4] 是 *Processes*, 10(4), 760、DOI `10.3390/pr10040760`，不是這篇 HRL 研究，不能共用 [4] 的編號或標題。
- 可用於 1.2：與 Luo2021、Xu2025 歸同一目標—派工分層類別，避免三篇各自成一段。

### Ding 等人（2025）：多目標對應多個下層策略

Ding, Linshan, Guan, Zailin, Luo, Dan, and Yue, Lei (2025). “Data-driven hierarchical multi-policy deep reinforcement learning framework for multi-objective multiplicity dynamic flexible job shop scheduling.” *Journal of Manufacturing Systems*, 80, 536–562. DOI: [10.1016/j.jmsy.2025.03.019](https://doi.org/10.1016/j.jmsy.2025.03.019)。

- 原始來源：[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0278612525000809)。
- 情境：新訂單到達與機台故障的多目標動態 FJSP。
- 方法：上層控制策略選擇暫時最佳化目標，下層三個目標策略網路負責具體派工規則；採階層多策略 soft actor-critic 與兩階段訓練。
- 目標：最大完工時間、總遲交時間及總能源消耗。
- 實讀範圍：出版社原始摘要、緒論／研究貢獻、方法概述與結論片段；未取得完整 PDF，不對所有細部動作與限制下結論。
- 可用於 1.2／第二章：補充較新的多策略分工，並呈現「多個下層策略各處理不同目標」的另一種組織方式。
- 此篇由補充檢索找到，尚未核實與起點 [26] 的直接引用關係。

## 現有書目應一併比較，不能當成新找到的作品

### 本稿 [23] Wu 等人（2023）

“Efficient Multi-Objective Optimization on Dynamic Flexible Job Shop Scheduling Using Deep Reinforcement Learning Approach.” *Processes*, 11(7), 2018. DOI: [10.3390/pr11072018](https://doi.org/10.3390/pr11072018)。

- 原文：[出版社](https://www.mdpi.com/2227-9717/11/7/2018)；本地 [PDF](hrl-reference-chain-20261023/Wu2023.pdf)／[文字](hrl-reference-chain-20261023/Wu2023.txt)。
- 新工單到達；上層選目標，下層選派工規則，目標為最大完工時間與總遲交。
- 本輪重讀第 24 頁結論、第 26–27 頁書目，確認其第 9 筆指向 Chang2022_HRL、第 19 筆指向 Luo2021。上層六種目標形式與下層七種規則見結論。本輪未重新逐節審核整篇方法。

### 本稿 [24] Wu 等人（2025）：已將機台改派納入目標

Wu, Rui, Zheng, Jianxin, and Yin, Xiyan (2025). “Dynamic Scheduling for Multi-Objective Flexible Job Shops with Machine Breakdown by Deep Reinforcement Learning.” *Processes*, 13(4), 1246. DOI: [10.3390/pr13041246](https://doi.org/10.3390/pr13041246)。

- 原文：[出版社](https://www.mdpi.com/2227-9717/13/4/1246)、[出版社 PDF](https://mdpi-res.com/d_attachment/processes/processes-13-01246/article_deploy/processes-13-01246.pdf)；本地 [PDF](hrl-reference-chain-20261023/Wu2025.pdf)／[文字](hrl-reference-chain-20261023/Wu2025.txt)。
- 情境：隨機機台故障。
- 目標：總遲交與機台改派；第 2.2 節式 (2) 以各工序新舊機台不同的指示函數加總，故其 machine offset 是機台改派次數，不是時間偏移量。
- 方法：第 3 節先分別訓練遲交與改派目標代理人，各包含工單與機台選擇子代理人；最上層混合代理人在測試時以自適應權重產生 Pareto 方案。
- 實讀範圍：第 1 頁摘要、第 4–5 頁問題與目標、第 7 頁框架及說明、第 12–13 頁獎勵與 Pareto 產生程序。未逐表核對效能。
- 寫作意義：已有階層式 DRL 結合排程變動指標的先例，不能宣稱「現有 HRL 重排程均未考量穩定性」。可將故障情境、機台改派量測及本研究的到達事件、調整決策與累積成本分別比較，不把事件不同本身寫成方法缺點。

## 延伸領域候選

Wu, Zhanwen, Zhang, Feng, Wang, Jinxin, Dong, Weihang, Zhu, Zhaolong, Guo, Xiaolei, and Cao, Pingxiang (2026). “Hierarchical deep reinforcement learning for dynamic lot-sizing, dispatching, and rescheduling in hybrid flow shops.” *Advanced Engineering Informatics*, 69, 104084. DOI: [10.1016/j.aei.2025.104084](https://doi.org/10.1016/j.aei.2025.104084)。

- 原始來源：[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1474034625009772)。
- 新訂單到達；將批量決策、派工及重排程交由協作代理人處理。
- **研究對象是混合式流程工廠，不是 FJSP**。可用於說明 HRL 的分工方向，不直接當作 DFJSP 的相同問題比較。
- 僅讀出版社原始摘要、緒論與結論片段，未取得完整 PDF，不推論重排代理人的全部動作或穩定性量測。
- 正式卷期為 2026；DOI 含 2025 不表示應改用 2025 年。Crossref 書目與出版社卷期已核對。

## 對後續寫作的建議

1. 1.2 依「工單釋放—排程執行」「最佳化目標—派工規則」「多目標策略協作」分工方向組織，而非逐篇列演算法。前者已有 [8]，第二類可補 Luo2021／Luo2022，第三類可補 Ding2025；Chang2022 可於第二章比較偏好資訊。
2. 把「HRL 適合分層處理」與「是否考量排程變動」分開討論。Wu2025 是必須保留的反例，不能以少數未含穩定性目標的研究推論整個領域沒有相關考量。
3. 「首次」「所有方法均未」「完全沒有方法選擇」等全面缺口，本輪證據不足以支持。摘要已證實的架構可作中性介紹；涉及未公開動作、目標或實驗的細部否定主張，須再讀完整方法。

## 保存與追溯

原文、帶頁碼文字、五篇候選的 Crossref 記錄及下載摘要存於 [資料夾](hrl-reference-chain-20261023/)，檔案雜湊與來源見 [retrieval-report.json](hrl-reference-chain-20261023/retrieval-report.json)。尚未使用本稿 [30] 以後的編號；舊書目及 [28]、[29] 的使用狀態不變。
