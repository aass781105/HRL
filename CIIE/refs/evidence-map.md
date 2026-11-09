# 引文證據與原文閱讀範圍

以下為實際引用來源；已讀原文相關段落，不將搜尋摘要等同原文。未宣稱25篇全部取得。下載日期2026-09-16；PDF頁碼指本地檔案頁碼，作者接受稿與正式刊頁可能不同。

| 鍵 | 書目／來源類型 | 原文閱讀與可用事實 | 論點位置 | 限制 |
|---|---|---|---|---|
| An2023 | An et al., IEEE TCYB 53(5),3101–3113，作者上傳接受稿 | Sec II.C、II.E Eq13、II.F、III.A；保留、完整、空檔插入三策略；換機/順序/時間階層式不穩定度 | 2.2、2.3 | 文中含PM，本研究不含；其空檔插入與本研究可右移插入不同；其權重不等於本研究係數 |
| Burke2013 | Burke et al., JORS 64,1695–1724，作者機構PDF | 分層選擇啟發式與直接搜解不同；詳theory-reading.md | 2.5 | 概念來源非本文實驗 |
| Chang2022 | Chang et al., Processes 10,760，publisher PDF | pp1–4、Sec3.4–3.7、Sec4–6；DDQN選4種複合規則、隨機到達、目標早完工與遲交懲罰 | 1.1、2.2、2.4 | 不將早完工遲交目標混同TD，不引用其二手引文作本文來源 |
| Dietterich2000 | Dietterich, JAIR13,227–303，機構PDF | MAXQ分解與遞迴最適條件；詳theory-reading.md | 2.5 | 本文不使用MAXQ |
| Gao2006 | Gao,Gen,Sun, GECCO'06,1157–1164，會議機構PDF | Sec2、3、4、5、7；雙向量表示、機台與排序聯合決策、GA結合瓶頸局部搜尋 | 1.1、2.1 | 這是2006會議篇，不能冒充原列表2007期刊篇；未採其三目標不衝突斷言 |
| Lei2024 | Lei et al., IEEE TII20(1),1007–1018，原刊排版公開全文轉錄 | 原刊pp1010–1013 SecIII，高層DDQN二元release、兩個下層工序/機台代理；pp1016–1017結論與多目標未來工作 | 1.2、2.5 | 全文目前由第三方Scribd呈現，書目用作者官網及Crossref核對；非作者自存PDF，需於最終投稿前核對publisher版 |
| Schulman2017 | Schulman et al., arXiv1707.06347v2，原文PDF | 全文12頁；Sec3 Eq7 clipping、Sec5 actor-critic；不是硬trust-region保證 | 2.4、3 | 原文非FJSP實驗 |
| Song2022 | Song et al., IEEE TII19(2),1600–1610(2023)，2022接受稿 | pp1–10 SecIII–VI與附錄，異質圖、工序機台配對、PPO與靜態makespan；未包含本文TD與穩定性 | 1.1、2.1、2.4、3 | 鍵沿用下載年，正式參考文獻列2023 |
| Sutton1999 | Sutton,Precup,Singh, AI112,181–211，機構PDF | options、SMDP、持續時間折扣；詳theory-reading.md | 2.5、3 | 摘要觀察不保證Markov，不能宣稱本方法繼承收斂定理 |
| Vieira2003 | Vieira,Herrmann,Lin, J Scheduling6,39–62，作者機構原稿 | PDF pp7–15、17–24；策略/政策/方法、週期/事件/混合、穩定性vsrobustness、部分與全部重排 | 1.1、1.2、2.2、2.3 | 綜論框架，不將其引述個別研究當作已閱讀那些原文 |

## 原文網址

- An: https://www.researchgate.net/publication/359238776_Multiobjective_Flexible_Job-Shop_Rescheduling_With_New_Job_Insertion_and_Machine_Preventive_Maintenance （作者Youjun An上傳，2022-03-18；正式卷期2023）。
- Lei: https://www.scribd.com/document/751477259/Large-Scale-Dynamic-Scheduling-for-Flexible-Job-Shop-With-Random-Arrivals-of-New ；作者核對 https://lei-kun.github.io/ ；DOI 10.1109/TII.2023.3272661。
- Chang: https://mdpi-res.com/d_attachment/processes/processes-10-00760/article_deploy/processes-10-00760-v2.pdf
- 其他下載原文詳 fulltext/retrieval.json。

## 證據邊界

本研究修改自由度選擇是針對上述文獻與使用者架構形成的研究定位，不是窮盡所有文獻後宣稱全球首次。原清單未取得/未確認項不寫入正式文獻。

## 2026-10-23 文獻增補

1.2 新增 Xu2025_DLIDQN，暫編 [26]。原文位置、可用主張、取得來源及使用限制詳見 [1.2 HRL 文獻增補與引用核對](section12-hrl-reading-20261023.md)。目前正文編號以 [bibliography-current.json](bibliography-current.json) 為準，保留既有 [1]–[25] 的對應。

1.1 依不同穩定性處理思路增補 [27] Didden2024（協商式局部修復）及 [28] Akram2026（依優先等級凍結安排），並保留 [15] 的多目標取捨。原文位置、支持範圍及敘事流程見 [1.1 排程穩定性文獻核對](section11-stability-reading-20261023.md)。既有 [1]–[26] 的編號與書目紀錄不變。

依後續指定，1.1 再納入 [29] Pfeiffer2007，支持週期式與混合式重排政策的動態模擬評估。採用範圍限於出版社可見原文的相關段落，不引用未核對的實驗數值。現行流程固定為第一段「穩定性」、第二段「既有作法」；[29] 的政策評估與 [27] 的修復情境均屬第二段。先前位於結尾的本研究問題已移除，不以其代替文獻缺口論證。

後續使用狀態：使用者指定 [28] Akram2026 暫不使用，已移除正文引用及對應敘述。書目與歷史閱讀紀錄保留，其他引用編號不變。

最新使用狀態：[29] Pfeiffer2007 亦暫不引用，已移除正文中的週期及混合重排政策評估敘述；保留書目、原編號及歷史閱讀紀錄。

再更新：[28] Akram2026 依使用者最新指示恢復引用。1.1 第二段已獲授權重新撰寫，直接介紹目標最佳化、優先凍結與局部修復三種做法，先不加入不足；[29] 仍暫不引用。
