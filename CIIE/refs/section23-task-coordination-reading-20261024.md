# 2.3 文獻篇數調整與任務協調研究

日期：2026-10-24。使用者澄清「第一段少一點、第二段多一點」指文獻數量。寫入前已更新 `../LITERATURE_NARRATIVE_FLOW.md`，維持三段分類及 Ma 在 Lei 之前；文獻篇數由六／二／二改為四／四／二。此次不改 2.1、2.2、第一章或 Word。

## 文獻取捨與逐句前置檢查

- 第一段刪除 [35] Luo2021 與 [37] Chang2022 的介紹，保留 [23][26][36][24] 的不同求解架構。刪除共同介紹中的 Luo 後，僅修正 Wu 的獨立句及 DDQN 縮寫定義；其餘三篇原文保留。兩篇舊書目不刪除、不重新編號，也不列為全篇停用。
- 第二段原 [30][31] 保留；在運輸分工後接 [46] 的樹狀 DDQN 及局部注意力，增加階層動作的不同實作，再以 [47] 生產／保養協作補充不同任務的協調，避免按目標選擇或代理人數分類。
- 第三段逐字保留；新增文獻不作為釋放時機、排程穩定性或全領域缺口的證據。

## [46] Geng2025_HSTT

Geng, Yadian, and Zhao, Ning (2025). “A Tree neural network deep reinforcement learning for flexible job shop scheduling with transportation constraints.” *Swarm and Evolutionary Computation*, 98, 102102. DOI: [10.1016/j.swevo.2025.102102](https://doi.org/10.1016/j.swevo.2025.102102)。

- 原始來源：[出版社文章頁](https://www.sciencedirect.com/science/article/pii/S2210650225002603)，核對摘要、緒論貢獻、第 4 節 DDQN 方法概述及結論片段；署名另以[作者機構頁](https://me.ustb.edu.cn/szdw/xsjs/wlgcx1/e6ff43b33caa4e2abfb05332c819d077.htm)核對。原頁直接開啟受到 403 限制，所讀為搜尋工具可取得的出版社原文索引內容；未取得完整 PDF。
- 可用主張：FJSP-T；工序選擇、相容機台指派與 AGV 分派組成階層式多動作空間；HSTT 以 DDQN 為基礎，結合樹狀表示與局部注意力限制搜尋分支。摘要以最大完工時間為目標。
- 寫入句功能：與 [31] 相近的運輸決策，採用不同的樹狀 Q 學習方法，提供具體比較。
- 邊界：階層式動作不等於已證實的時間抽象 HRL；不寫成三個獨立代理人，不主張處理隨機新工單或考量新舊排程差異，不引用未重算的效能數字。原文對 HSTT／Improved DDQN 的稱呼有差異，正文採摘要及貢獻一致使用的 HSTT。

## [47] Yang2026_HMAPPO_PM

Yang, Xin, Yang, Xiaoying, Du, Jinhao, and Pei, Zhijie (2026). “HMA-PPO for integrated production and preventive maintenance scheduling in distributed flexible job shops with job arrivals.” *Journal of Computational Design and Engineering*, 13(9), 116–141. DOI: [10.1093/jcde/qwag080](https://doi.org/10.1093/jcde/qwag080)。

- 原始來源：[Oxford Academic 正式文章](https://academic.oup.com/jcde/article/13/9/116/8796012)、[同頁 RSS 參數版本](https://academic.oup.com/jcde/article/13/9/116/8796012?rss=1)。核對作者、正式卷期頁碼與 2026-09-15 發表日，及第 3.1、3.4、4.1、4.7 節；直接頁面重導受限，所讀為搜尋工具可取得的出版社原文索引內容，未取得 PDF。
- 可用主張：動態新工單與機台劣化並存的分散式 FJSP；HMA-PPO 設生產與預防保養兩個協作代理人；生產代理人依序作出工序、工廠、機台決策，保養代理人在機台完成作業時判斷是否保養。兩代理人各有策略，由不同事件觸發，並以 PPO 更新。
- 寫入句功能：將第二段由工廠／運輸的資源協調擴展至生產與保養的任務協作，保留實際求解方式與觸發差異。
- 邊界：兩代理人不寫成上下隸屬；本文的階層結構也包含生產代理人內部的多動作選擇。不將設備健康恢復或學習收斂的穩定性，混作新舊排程差異；不引申上層釋放或排程調整模式的選擇。

## 書目處理

兩篇均以出版社原文資料建檔。Crossref API 的本地連線與瀏覽開啟均未成功，未偽造原始 API 記錄；書目依據與讀取邊界如上。既有 [1]–[45] 保留，新編號為 [46][47]。

## 寫入後檢查

已讀回完整 2.3，三段的不同文獻數量依序為四／四／兩篇；第一段 [23][26][36][24]，第二段 [30][31][46][47]，第三段 [39][8]。與 `../qa/section22_events_20261024/02-literature-before-reference-rebalance.md` 比較，2.1、2.2 及第三段逐字保留。書目 JSON 可正常解析，共 47 筆且編號不重複；與 `../qa/section22_events_20261024/bibliography-before-reference-rebalance.json` 比較，原 45 筆內容完全一致。新增句只概述任務分工、求解機制與情境，不加入效能宣稱或將其歸為目標選擇類。
