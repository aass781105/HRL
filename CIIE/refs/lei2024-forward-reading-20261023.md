# 引用 Lei 等人（2024）的後續研究

整理日期：2026-10-23。本輪回應使用者「那引用他的呢」，改做前向引用查找。目標固定為 DOI `10.1109/TII.2023.3272661`，不以題目相近或同作者代替實際引用關係。未修改正文、正式引用編號或 Word。

後續使用更新：使用者要求在 1.2 第一段補充方法文獻後，已將本檔 Zhang 等人（2026）登錄為 [30]、Wang 等人（2025，含運輸）登錄為 [31]，並僅引用工廠分派與廠內排程、工單—機台—運輸三層協調的分工描述。其餘候選尚未新增正式編號。下方查找當時未編號的敘述保留作歷史紀錄。

## 查找與核對方式

1. OpenAlex 查得目標 ID `W4368232742`，以 `cites:W4368232742` 取得候選，再回各篇原始書目確認。
2. 本輪索引只保存首批 100 筆，不是全部引用文獻清單，不將索引返回的總數當成完整搜尋成果。部分索引年份是線上年份，正式書目另核對卷期。
3. 原始索引：[目標記錄](hrl-reference-chain-20261023/Lei2024_openalex.json)、[首批候選](hrl-reference-chain-20261023/Lei2024_citing_openalex.json)。
4. 七篇候選的 Crossref 原始書目與參考文獻存於 [資料夾](lei2024-forward-20261023/)，比對見 [verification-summary.json](lei2024-forward-20261023/verification-summary.json)。Wang 等人運輸篇的引用項未附 DOI，另依完整題名、六位作者、期刊與卷頁核實，並已將原始引用項及比對依據補入 JSON。
5. IEEE／ScienceDirect 付費正文未取得時，只採出版社原始摘要、緒論或方法概述片段；不宣稱全文閱讀，也不憑未見穩定性字樣就作全面否定。

## 優先閱讀的四篇

### Huang 等人（2025）：動態分散式 JSP 的階層多動作選擇

Huang, Jiang-Ping, Gao, Liang, and Li, Xin-Yu (2025). “A Hierarchical Multi-Action Deep Reinforcement Learning Method for Dynamic Distributed Job-Shop Scheduling Problem With Job Arrivals.” *IEEE Transactions on Automation Science and Engineering*, 22, 2501–2513. DOI: [10.1109/TASE.2024.3380644](https://doi.org/10.1109/TASE.2024.3380644)。

- 原始方法來源：[IEEE 原始摘要](https://ieeexplore.ieee.org/abstract/document/10488144)。
- **引用證據**：[Crossref 原始記錄](lei2024-forward-20261023/Huang_MDRL_crossref.json)的 `reference` 第 `ref38` 項直接列 `10.1109/TII.2023.3272661`。
- 情境：新工單到達的動態分散式 JSP；不是將所有分散式 JSP 一概改稱 FJSP。
- 方法：工序集合與工廠集合組成階層多動作空間，以兩個決策網路處理工單分派／工序排序，配合圖神經網路與 PPO 訓練。
- 與 Lei 的比較：同樣以協作決策處理動態到達，但分層控制對象是工序與工廠，不能憑階層架構就說上層也有釋放／等待選項。
- 閱讀範圍：原始摘要與 Note to Practitioners；完整動作式、所有實驗與穩定性定義尚待全文。
- 年份：IEEE 顯示線上發表日 2024-04-01，正式卷期與 Crossref 為 2025；本紀錄採 2025，不因 DOI 含 2024 而改年。

### Wang 等人（2025）：工單、機台與運輸三層協調

Wang, Wenda, Zhang, Yi, Wang, Yong, Pan, Ge, and Feng, Yiping (2025). “Hierarchical multi-agent deep reinforcement learning for dynamic flexible job-shop scheduling with transportation.” *International Journal of Production Research*, online publication, 1–28. DOI: [10.1080/00207543.2025.2511239](https://doi.org/10.1080/00207543.2025.2511239)。

- 原始方法來源：[出版社摘要與作者資料](https://www.tandfonline.com/doi/full/10.1080/00207543.2025.2511239)、[作者官方程式庫](https://github.com/ClouDaDaDa/DFJSPT_code)。
- **引用證據**：[Crossref 原始記錄](lei2024-forward-20261023/HMD_Transport_crossref.json)共 80 筆引用，其中 `e_1_3_4_38_1` 的 `unstructured` 欄位完整列出 Lei、Guo、Wang、Zhang、Meng、Qian 六位作者、目標題名、*IEEE Transactions on Industrial Informatics* 20(1), 1007–1018。該項未填 DOI，不能只因 DOI 自動比對空白而誤判未引用。
- 方法：高層選工單，中層選加工機台，低層選運輸機器人；結合模仿學習改善訓練。
- 與 Lei 的比較：以執行決策拆分來處理運輸耦合，層級數增加不代表已有工單釋放或調整模式的高層選擇。
- 閱讀範圍：出版社原始摘要、資料與作者說明；未完整讀方法 PDF／審核程式，不對穩定性目標、全部擾動類型作否定結論。
- 年份：出版社線上日期 2025-06-03；本輪 Crossref 尚無正式卷期，暫依線上資訊，不自行補卷期。

### Zhang 等人（2026）：工廠分派與廠內排程協作

Zhang, Zi-Qi, Fang, Ming-Huang, Qian, Bin, Hu, Rong, and Chen, Wei (2026). “A hierarchical collaborative multi-agent deep reinforcement learning framework for distributed flexible job shop scheduling problems considering energy efficiency and dynamic disruption in IIoTs.” *Applied Soft Computing*, 186, 113992. DOI: [10.1016/j.asoc.2025.113992](https://doi.org/10.1016/j.asoc.2025.113992)。

- 原始方法來源：[出版社文章](https://www.sciencedirect.com/science/article/pii/S1568494625013055)。
- **引用證據**：[Crossref 原始記錄](lei2024-forward-20261023/HCMADRL_crossref.json)中 `10.1016/j.asoc.2025.113992_bib12` 列出目標 DOI、題名及卷頁。
- 方法：分派代理人依未指派工單及各廠即時狀態選擇工廠，排程代理人處理廠內工序與機台安排。新單到達時預排並回傳狀態，供工廠分派更新。
- 目標與能源：正式研究以總遲交最小化為目標，另有加工速度調整策略處理能源消耗；不能自行改寫為和本研究相同的完工、遲交、穩定性三目標。
- 與 Lei 的比較：可補充「分派—排程協作」的階層分工，不能只因同樣有未指派工單就認定上層採同一等待／釋放動作。
- 閱讀範圍：出版社原始摘要、研究貢獻及方法概述片段；未取得完整 PDF，不作所有動作／穩定性評估的全面結論。
- 年份：正式卷期為 2026 年 1 月，DOI 含 2025；本紀錄採 2026。

### Pei 等人（2025）：HRL-GAT 與動態重排

Pei, Zhijie, Yang, Xiaoying, Li, Bo, and Yang, Xin (2025). “An Integrated HRL-GAT approach for dynamic cooperative scheduling in two-stage distributed hybrid flow shops.” *Journal of Computational Design and Engineering*, 12(12), 178–200. DOI: [10.1093/jcde/qwaf114](https://doi.org/10.1093/jcde/qwaf114)。

- 原始來源：[出版社全文 HTML](https://academic.oup.com/jcde/article/12/12/178/8313641)。
- **引用證據**：出版社參考文獻直接列目標題名與 DOI；[Crossref 原始記錄](lei2024-forward-20261023/Pei_HRLGAT_crossref.json)的 `2026050910315203700_bib16` 亦列出目標 DOI。
- 方法：高層依全域資訊產生排程指引，低層在動作遮罩下選擇可行動作；結合圖注意力表示，另比較動態重排情境的策略使用方式。
- 範圍：研究對象是兩階段分散式混合流程工廠，**不是 FJSP**；可作 HRL 重排分工延伸，不直接當成同一問題的結果比較。
- 閱讀範圍：出版社摘要、方法概述及參考文獻；未逐節審核全部方法或重算重排實驗，不引用改善百分比作本研究效果推論。

## 已確認引用，但另列的研究

### Yuan 等人（2025）：數位分身與多代理人 PPO

Yuan, Minghai, Zhang, Zhen, Mao, Kefu, Ye, Yang, and Pei, Fengque (2025). “Digital-twin-based dynamic flexible job shop scheduling problem via multi-agent proximal policy optimisation.” *Digital Twin*, 2. DOI: [10.1080/27525783.2025.2507007](https://doi.org/10.1080/27525783.2025.2507007)。

- [出版社原始來源](https://www.tandfonline.com/doi/abs/10.1080/27525783.2025.2507007)及 [Crossref](lei2024-forward-20261023/DigitalTwin_MAPPO_crossref.json)核對題名、作者與目標 DOI。
- 原始摘要為數位分身結合多代理人 PPO 的動態 FJSP；尚未完整確認其是否有和 Lei 相同的上層控制。不能將多代理人 PPO 一概分類成相同的 HRL 釋放架構。
- Crossref 的 printed／online 日期欄位不一致；本輪僅使用兩者共同的 2025 年，不引用未核實的月日或頁碼。

### Du 等人（2024）：穩定性相關線索，方法待讀

Du, Jiarong, Li, Fangyu, and Han, Honggui (2024). “Dynamic Stability-Aware Scheduling based on Dueling Double Deep Q-Network in FJSP.” *2024 36th Chinese Control and Decision Conference (CCDC)*, 5715–5720. DOI: [10.1109/CCDC62350.2024.10588333](https://doi.org/10.1109/CCDC62350.2024.10588333)。

- [Crossref 原始記錄](lei2024-forward-20261023/StabilityAware_crossref.json)的 `ref18` 直接列 Lei 的目標 DOI。
- 題名明確涉及穩定性與 Dueling Double DQN。尚未取得可核實的原始方法，**不能先斷言穩定性定義、動態事件類型、上層動作或效果**。
- 這是後續應讀的穩定性線索，不直接列成已確認採用 HRL 的作品。

### Zhao 等人（2026）：雙暫存區是演算法編碼調整

Zhao, Fuqing, Zhou, Junang, Wang, Ling, and Sang, Hongyan (2026). “A Hierarchical Optimization Algorithm With Dual-Cache Synced Tuning Mechanism for Distributed Flexible Job Shop Scheduling Problem.” *IEEE Transactions on Cybernetics*, 56(10), 5477–5490. DOI: [10.1109/TCYB.2025.3644904](https://doi.org/10.1109/TCYB.2025.3644904)。

- [Crossref](lei2024-forward-20261023/DualCache_crossref.json)的 `ref37` 確認引用 Lei2024。
- [原始論文摘要](https://pubmed.ncbi.nlm.nih.gov/41442296/)說明，雙 RL 調整交叉與突變率，DSTM 調整工序序列與工廠指派編碼。**dual-cache 不表示新工單的暫存／釋放區，也不能因 hierarchical 一詞就當成 Lei 式上層重排控制。**
- 本輪分類為有引用關係但方法方向不同的延伸，不納入 HRL 動態重排核心清單。

## 對正文的使用邊界

- 可按「工廠指派—廠內排程」「工單—機台—運輸」等實際決策分工補充第二章，避免只羅列 HRL 名稱。
- 引用 Lei 僅能證明引用關係，不能自動證明直接改良、沿用其全部架構或補足同一缺口。
- 未讀完整目標與動作前，不據這些摘要宣稱所有後續研究均未控制重排範圍或未考量穩定性。
- 新增正式引用時仍以 `bibliography-current.json` 為準，本輪候選未占用 [30] 以後編號。
