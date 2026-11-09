# 排程穩定性：JCR Q1 候選文獻

查核日期：2026-10-23。依使用者要求，補找不同穩定性處理思路的文獻，優先考慮新工單到達與動態 FJSP。本清單初次整理時均為候選；Pfeiffer2007 曾以 [29] 納入 1.1，現依使用者最新指示暫不引用，其他五篇維持候選。

## 分區依據

為避免不同資料庫及年份混用，統一以 **JCR 2024 資料、2025 年 6 月公布的 JIF Quartile** 核對；這不是各篇論文發表當年的分區，也不是 SJR 或 AIS 分區。原始清單由羅馬尼亞研究資助機構 UEFISCDI 公開保存：

- [公開 JCR 分區清單](https://uefiscdi.gov.ro/resource-865584-JCR_2024.iunie2025.pdf)
- [本地 PDF](q1-stability-candidates-20261023/JCR_2024_June2025.pdf)
- [抽取的表頭、分類及匹配行](q1-stability-candidates-20261023/JCR_2024_June2025.json)

| 期刊 | 核對分類 | JIF 分區 | PDF 頁碼 |
| :--- | :--- | :---: | :--- |
| IEEE Transactions on Cybernetics | Automation & Control Systems；Computer Science, Artificial Intelligence；Computer Science, Cybernetics | Q1 | 38、119、125 |
| Computers & Operations Research | Operations Research & Management Science | Q1 | 558 |
| Computers & Industrial Engineering | Engineering, Industrial；Computer Science, Interdisciplinary Applications | Q1 | 247、136 |
| Computers in Industry | Computer Science, Interdisciplinary Applications | Q1 | 137 |

特別注意：*Computers & Operations Research* 在 Industrial Engineering 與 Computer Science, Interdisciplinary Applications 的同年 JIF 分區是 Q2；本清單的 Q1 指 Operations Research & Management Science。已視覺核對原清單第 558 頁的表頭及該期刊行。

補充的較新公開彙整亦列出 COR 與 CIE 為 2025 JCR Q1，分別見 [Comillas 大學期刊頁](https://www.iit.comillas.edu/publicacion/info_revista/en/282/Computers_%26_Operations_Research)及 [UPV 教師整理](https://victoryepes.blogs.upv.es/2026/06/19/factor-de-impacto-jcr-2025/)。為維持所有候選一致的核對標準，主表仍採上列同一份 2024 資料。

## 候選比較

| 文獻 | 處理思路 | 與目前研究的關係 | 本次閱讀深度 |
| :--- | :--- | :--- | :--- |
| Wilouwou 等，2025 | 把決策者對穩定性的偏好納入搜尋 | 新工單到達、FJSP；可支持穩定性需求及取捨 | 出版社摘要、緒論與可見章節片段 |
| Akkan，2015 | 插入新工序，於最小最大遲交條件下改善時間穩定性 | 可補充保留順序、插入與時間偏移的思路 | 出版社摘要、緒論及解法片段 |
| Gao 等，2019 | 同時最佳化機台改派比例與生產績效 | 直接處理新工單到達的 FJSP | 原文 PDF 第 II.B–II.C 節、方法概述及摘要 |
| Sun 等，2026 | 分析並控制最佳化範圍 | 直接關係到調整範圍與穩定性的研究定位 | 出版社可見緒論、結果概述與結論片段 |
| Lin 與 Yang，2026 | 學習保留／重新開放工序，再進行局部求解 | 與學習式調整範圍最接近，須優先深入比對 | 出版社摘要、亮點及結論片段 |
| Pfeiffer 等，2007 | 以模擬比較週期及混合重排政策 | 適合支持重排時機與穩定性的背景 | 出版社摘要、緒論及評估章節片段 |

## Wilouwou 等（2025）：穩定性偏好

Wilouwou, Essognim Richard, Khannoussi, Arwa, Olteanu, Alexandru-Liviu, and Sevaux, Marc. “Flexible job shop rescheduling using user preferences.” *Computers & Operations Research*, 184, 107213. DOI: [10.1016/j.cor.2025.107213](https://doi.org/10.1016/j.cor.2025.107213)。

- 對象：新工單到達後的 FJSP 重排。
- 做法：以 MRSort 表達決策者對穩定性的品質分類偏好，結合變動鄰域搜尋，探討預先給定偏好及互動式偏好兩種方式。
- 用途：支持不同生產需求會有不同穩定性偏好，以及效率與穩定性的取捨；不能把需求差異本身當成方法缺點。
- 證據：[出版社原文摘要、緒論及第 5 節片段](https://www.sciencedirect.com/science/article/pii/S0305054825002412)。未取得完整方法 PDF，不能宣稱已逐一核對其所有穩定性指標。
- 書目：[Crossref 原始紀錄](q1-stability-candidates-20261023/Wilouwou2025_crossref.json)。正式卷期為 2025 年 12 月，不以搜尋引擎抓取日期定年。

## Akkan（2015）：新工序插入與時間穩定性

Akkan, Can. “Improving schedule stability in single-machine rescheduling for new operation insertion.” *Computers & Operations Research*, 64, 198–209. DOI: [10.1016/j.cor.2015.05.015](https://doi.org/10.1016/j.cor.2015.05.015)。

- 對象：單機既有計畫中插入新工序。
- 做法：在具有最小最大遲交時間的排程中改善穩定性，以新舊開始時間絕對偏差總和衡量變動；比較保留原順序的 SLIDE 與允許重新插入的局部搜尋等方法。
- 用途：提供插入、順序保留及時間偏移的不同處理方式。
- 範圍：研究的是執行前的規劃排程，並非本文的線上多機 FJSP。不能直接把單機結果解釋成本文插入方法的績效。
- 證據：[出版社摘要、緒論及 Solution algorithms 片段](https://www.sciencedirect.com/science/article/pii/S0305054815001422)；未取得完整 PDF。[Crossref 書目](q1-stability-candidates-20261023/Akkan2015_crossref.json)。

## Gao 等（2019）：機台改派與生產績效的雙目標

Gao, Kaizhou, Yang, Fajun, Zhou, MengChu, Pan, Quanke, and Suganthan, Ponnuthurai Nagaratnam. “Flexible Job-Shop Rescheduling for New Job Insertion by Using Discrete Jaya Algorithm.” *IEEE Transactions on Cybernetics*, 49(5), 1944–1955. DOI: [10.1109/TCYB.2018.2817240](https://doi.org/10.1109/TCYB.2018.2817240)。

- 對象：泵浦再製造中的新工單插入；新工單與既有未開始工序一同重排。
- 做法：以離散 Jaya 及局部搜尋，同時最佳化不穩定度與一項生產績效；不同實驗分別搭配完工、流程時間或負載指標。
- 穩定性：第 II.B 節將其定義為既有工單工序的機台改派百分比。此指標不直接計算時間偏移幅度或順序翻轉，這是量測範圍，並不表示未考量穩定性。
- 證據：[NTU 原文](https://dr.ntu.edu.sg/server/api/core/bitstreams/83428271-3668-42de-b5f0-fe5bb9190bef/content)、[本地 PDF](fulltext/Gao2019_DJaya.pdf)、[帶頁碼文字](fulltext/Gao2019_DJaya.txt)。實讀第 II.B–II.C 節與方法概述，未重現全部實驗。
- 年份：原稿／線上紀錄為 2018，正式卷期為 2019；採正式卷期年。[Crossref 書目](q1-stability-candidates-20261023/Gao2019_DJaya_crossref.json)。此篇與既有 Gao2006 不同。

## Sun 等（2026）：最佳化範圍

Sun, Ruirui, Cheng, Guanghe, Ding, Qingyan, and Zhao, Xiaojie. “Impact of optimization scope on solution quality and stability in dynamic flexible job shop rescheduling.” *Computers & Industrial Engineering*, 215, 111943. DOI: [10.1016/j.cie.2026.111943](https://doi.org/10.1016/j.cie.2026.111943)。

- 做法：比較不同最佳化範圍，提出針對受影響範圍的事件驅動重排 ERRE，討論品質、穩定性與計算效率。
- 用途：對「調整範圍會影響穩定性」提供直接相關的近年研究。
- 證據：[出版社緒論與結論片段](https://www.sciencedirect.com/science/article/abs/pii/S0360835226001440)、[Crossref 書目](q1-stability-candidates-20261023/Sun2026_Scope_crossref.json)。未取得完整方法 PDF，事件設定、範圍定義及實驗量測仍待詳讀。
- 研究定位：已有受影響範圍的設計，不能再籠統主張既有方法都不選擇調整範圍；也不能未讀全文即宣稱與本文方法相同。

## Lin 與 Yang（2026）：學習式選擇性修復

Lin, Zikun, and Yang, Mingqi. “An incumbent-aware selective-repair framework for dynamic flexible job shop scheduling.” *Computers & Industrial Engineering*, 221, 112299. DOI: [10.1016/j.cie.2026.112299](https://doi.org/10.1016/j.cie.2026.112299)。

- 做法：SLR2 使用異質排程圖與雙輸出圖神經網路，決定活動視窗中哪些工序保留、哪些重新開放，再由 CP-SAT 修復開放的鄰域。
- 用途：需優先比對的近年研究，因為它已將學習用於選擇修復範圍並考量穩定性。
- 證據：[出版社摘要、亮點及結論片段](https://www.sciencedirect.com/science/article/abs/pii/S0360835226005000)、[Crossref 書目](q1-stability-candidates-20261023/Lin2026_SLR2_crossref.json)。未取得完整方法 PDF，尚不能判定其事件、訓練獎勵與本文上層動作如何對應。
- 術語：此處 release 指重新開放既有工序的決策，不宜直接等同暫存工單的釋放。
- 年份：Crossref 正式卷期為 2026 年 11 月；本次 2026-10-23 已可查到出版社摘要頁。Crossref 未提供可核對的 published-online 日期，因此不另推定其線上發表日。

## Pfeiffer 等（2007）：重排時機的穩定性評估

Pfeiffer, András, Kádár, Botond, and Monostori, László. “Stability-oriented evaluation of rescheduling strategies, by using simulation.” *Computers in Industry*, 58(7), 630–643. DOI: [10.1016/j.compind.2007.05.009](https://doi.org/10.1016/j.compind.2007.05.009)。

- 做法：以模擬評估週期與混合重排政策，包含單機、多機及工業案例，探討重排週期、穩定性設定與績效的關係。
- 用途：補足目前清單偏向求解演算法的部分，作為「何時重排」與穩定性取捨的背景。
- 證據：[出版社摘要、緒論及評估章節片段](https://www.sciencedirect.com/science/article/abs/pii/S0166361507000681)、[Crossref 書目](q1-stability-candidates-20261023/Pfeiffer2007_crossref.json)。未取得完整 PDF，不引用尚未核對的數值或宣稱所有環境存在相同最佳週期。

## 建議使用順序與證據限制

1. 1.1 的不同做法例證可先考慮 Wilouwou2025、Akkan2015 與 Gao2019，不必全部加入。
2. Sun2026、Lin2026 與調整範圍的研究定位較接近，應優先取得全文，再決定 1.2 與第二章如何比較；目前沒有據此改寫研究缺口。
3. Pfeiffer2007 適合補充觸發時機及模擬比較，不把歷史研究排除在外，也不因期刊 Q1 就視為與本文完全相同的問題。
4. 分區核對不等於方法及結果已全面驗證。本紀錄區分原文 PDF 實讀與出版社可見摘要／片段。Pfeiffer2007 保留登錄編號 [29]，但目前暫不使用；歷史閱讀與引用範圍見 [閱讀核對紀錄](section11-stability-reading-20261023.md)。其他候選未加入 `bibliography-current.json`。1.2、第二章與 Word 未更動。
