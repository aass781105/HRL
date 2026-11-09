# 以 Lei 等人（2024）為起點的相關文獻

整理日期：2026-10-23。使用者已明確指定本稿 [8] Lei2024 為查找起點。本紀錄取代先前以 [26] Xu2025 為主軸的搜尋安排；不表示撤回先前已核實的文獻事實。本輪未改正文、書目編號或 Word。

## 起點與證據

Lei, Kun, Guo, Peng, Wang, Yi, Zhang, Jian, Meng, Xiangyin, and Qian, Linmao (2024). “Large-Scale Dynamic Scheduling for Flexible Job-Shop With Random Arrivals of New Jobs by Hierarchical Reinforcement Learning.” *IEEE Transactions on Industrial Informatics*, 20(1), 1007–1018. DOI: [10.1109/TII.2023.3272661](https://doi.org/10.1109/TII.2023.3272661)。

- 核對來源：[作者個人頁](https://lei-kun.github.io/)、[出版社](https://ieeexplore.ieee.org/document/10114974/)、[Crossref 原始記錄](hrl-reference-chain-20261023/Lei2024_crossref.json)。
- Crossref 的出版社參考文獻欄位共 **50 筆**，下述「原文第幾筆」均指這篇內部編號，不是本稿數字引用。
- 原文方法與書目另由[原刊全文轉錄](https://www.scribd.com/document/751477259/Large-Scale-Dynamic-Scheduling-for-Flexible-Job-Shop-With-Random-Arrivals-of-New)交叉核對：第 III 節、原刊第 1011 頁明列上層二元釋放動作；原刊第 1017–1018 頁書目與 Crossref 對應一致。此為第三方平台承載的論文本身轉錄，不是已取得 IEEE 原始 PDF。
- 作者個人頁用線上年份 2023；本稿維持正式卷期年 2024。

本次依三種關係整理：**相近的釋放—求解分工、同作者研究線、原文引用的其他 HRL 動態排程分工**。不能將所有相關文獻都描述成工單釋放控制，也不能將多動作／多代理人一律稱為 HRL。

## 1. 最接近釋放時機與下層求解分工：Ma 等人（2021）

Ma, Yi, Hao, Xiaotian, Hao, Jianye, Lu, Jiawen, Liu, Xing, Tong, Xialiang, Yuan, Mingxuan, Li, Zhigang, Tang, Jie, and Meng, Zhaopeng (2021). “A Hierarchical Reinforcement Learning Based Optimization Framework for Large-scale Dynamic Pickup and Delivery Problems.” *Advances in Neural Information Processing Systems*, 34, 23609–23620.

- **直接關係：Lei2024 原文第 16 筆參考文獻**，由 Crossref 與原文書目雙重確認。
- 原始來源：[NeurIPS 文章頁](https://papers.nips.cc/paper_files/paper/2021/hash/c6a01432c8138d46ba39957a8250e027-Abstract.html)、[正式論文 PDF](https://proceedings.neurips.cc/paper/2021/file/c6a01432c8138d46ba39957a8250e027-Paper.pdf)。
- 本地：[PDF](hrl-reference-chain-20261023/Ma2021_DPDP.pdf)／[帶頁碼文字](hrl-reference-chain-20261023/Ma2021_DPDP.txt)，12 頁。
- 處理線上訂單到達；上層決定是否繼續暫存訂單或釋放，將動態問題分解成不同規模的靜態子問題，下層以學習策略選擇改善算子求解。
- 原始第 3.2.2 節（PDF 第 5 頁）明列上層二元釋放動作；第 3.3 節（第 6 頁）說明下層選擇改善算子。
- 實讀第 1–3 頁背景與問題、第 4–6 頁架構及上下層方法，未逐表驗證效果。
- **範圍：這是物流取送貨問題，不是製造排程。** 可支撐等待／釋放與下層求解的分工思路，不直接當作 DFJSP 的實驗比較，亦不僅憑引用關係斷言 Lei2024 所有元件均源自此篇。

## 2. 同作者前期動態排程：Lei 等人（2022，IJCNN）

Lei, Kun, Guo, Peng, Wang, Yi, Xiong, Jianyu, and Zhao, Wenchao (2022). “An End-to-end Hierarchical Reinforcement Learning Framework for Large-scale Dynamic Flexible Job-shop Scheduling Problem.” *2022 International Joint Conference on Neural Networks (IJCNN)*. DOI: [10.1109/IJCNN55064.2022.9892005](https://doi.org/10.1109/IJCNN55064.2022.9892005)。

- **關係：同作者、相近題目與研究問題的前期會議作品**。它不在本輪取得的 Lei2024 50 筆參考文獻中，不能稱為原文直接引用。
- 正式書目：[Crossref](hrl-reference-chain-20261023/Lei2022_IJCNN_crossref.json)與 [IEEE 識別頁](https://ieeexplore.ieee.org/document/9892005/)。
- 本輪只可靠核實題名、作者、會議及 DOI；IEEE 內容受驗證頁限制，尚未取得原始摘要／完整 PDF。第三方另有題名相同但年份、作者異常的記錄，不採其方法細節。
- **待讀**：完整上下層動作、目標及其與 2024 期刊作品的增補差異。本輪不宣稱它一定是期刊版的直接前身或完整相同架構，也不將二者當作已證實的兩種獨立方法。

## 3. 同作者下層方法背景：Lei 等人（2022，ESWA）

Lei, Kun, Guo, Peng, Zhao, Wenchao, Wang, Yi, Qian, Linmao, Meng, Xiangyin, and Tang, Liansheng (2022). “A multi-action deep reinforcement learning framework for flexible Job-shop scheduling problem.” *Expert Systems with Applications*, 205, 117796. DOI: [10.1016/j.eswa.2022.117796](https://doi.org/10.1016/j.eswa.2022.117796)。

- **直接關係：Lei2024 原文第 32 筆參考文獻**，原文下層動作介紹也引用 [32]，另在實驗中討論靜態子問題。
- 原始來源：[出版社文章](https://www.sciencedirect.com/science/article/pii/S0957417422010624)、[作者官方程式庫](https://github.com/Lei-Kun/End-to-end-DRL-for-FJSP)、[Crossref](hrl-reference-chain-20261023/Lei2022_MultiAction_crossref.json)。作者頁亦列出此篇及官方程式庫。
- 以圖神經網路與兩個子策略分別處理工序選擇、機台選擇，以 multi-PPO 訓練；本輪核對原始摘要及官方程式庫說明，未完整審核其全部程式碼或方法 PDF。
- 此篇可作為工序—機台聯合決策及下層排程的背景，不把它單獨當成已含新工單暫存／釋放上層的 HRL 重排程研究。作者個人頁的簡略作者列少列末位 Tang，正式書目採 Crossref／出版社七位作者。

## 4. 原文直接引用的其他 HRL 動態排程

| Lei2024 原文編號 | 文獻 | 已核實的分工 | 與釋放—求解分工的關係 |
| --- | --- | --- | --- |
| 42 | Luo, Shu, Zhang, Linxuan, and Fan, Yushun (2022). “Real-Time Scheduling for Dynamic Partial-No-Wait Multiobjective Flexible Job Shop by Deep Reinforcement Learning.” *IEEE Transactions on Automation Science and Engineering*, 19(4), 3020–3038. [DOI](https://doi.org/10.1109/TASE.2021.3104716) | 上層選暫時目標；下層分別選工單與機台規則；新單與故障 | 同為 HRL 動態排程，控制對象不同，不能描述成上層決定釋放 |
| 45 | Luo, Shu, Zhang, Linxuan, and Fan, Yushun (2021). “Dynamic multi-objective scheduling for flexible job shop by deep reinforcement learning.” *Computers & Industrial Engineering*, 159, 107489. [DOI](https://doi.org/10.1016/j.cie.2021.107489) | 上層選最佳化目標；下層選複合派工規則；新工單插入 | 可與 Lei2024 比較不同階層分工，不是另一篇相同的釋放決策方法 |

方法證據為 [IEEE 原始摘要](https://ieeexplore.ieee.org/document/9521514/)及 [ScienceDirect 原始摘要、緒論及方法概述片段](https://www.sciencedirect.com/science/article/pii/S0360835221003934)，閱讀邊界見 [先前候選紀錄](hrl-reference-chain-20261023.md)。兩篇的**直接引用關係本輪已在 Lei2024 的原始書目中確認**，不再只是由 Xu2025 間接推得。

## 5. 其他已核對線索及不採用的歸類

- 原文第 47 筆：Wang, Hao, Cheng, Junfu, Liu, Chang, Zhang, Yuanyuan, Hu, Shunfang, and Chen, Liangyin (2022). “Multi-objective reinforcement learning framework for dynamic flexible job shop scheduling problem with uncertain events.” *Applied Soft Computing*, 131, 109717. [DOI](https://doi.org/10.1016/j.asoc.2022.109717)。原始摘要列新單插入、取消、工序修改、增加機台、換刀與故障六事件，以及兩個改良深度 Q 網路與局部搜尋。**不能只憑兩個網路就認定為與 Lei 相同的 HRL 釋放架構**；完整動作分工待原文方法核對。
- 原文第 48 筆：Liu, Renke, Piplani, Rajesh, and Toro, Carlos (2022). “Deep reinforcement learning for dynamic scheduling of a flexible job shop.” *International Journal of Production Research*, 60(13), 4049–4069. [DOI](https://doi.org/10.1080/00207543.2022.2058432)。本輪僅核對原文引用與正式書目，不據此判定為 HRL。
- 額外檢索的 *A Scalable Two-Level Deep Reinforcement Learning Framework for Joint WIP Control and Job Sequencing in Flow Shops*（2025）雖在控制分工上相關，但出版社結論將採用 HRL 列為未來工作，不直接列成已實作同類 HRL 的證據；且尚未核實它直接引用 Lei2024。

## 後續寫作用途

- 介紹「釋放時機—下層求解」時，以 Lei2024 為製造情境的主要依據；需要交代其他領域的同類分工時，可補其直接引用的 Ma2021，明示物流情境。
- 第二章可沿 Lei2022_MultiAction → Lei2024 說明工序與機台協作如何成為動態上層決策的執行部分；對 IJCNN2022 與期刊作品的具體差異先保留，待全文確認。
- 與 Luo2021／Luo2022 比較時，分類依上層控制什麼、下層執行什麼，不反覆列網路名稱，也不把不同生產需求本身當作缺點。
- 本輪沒有證明「所有相關研究均未考量穩定性」或「沒有其他調整模式選擇」。先前 [24] Wu2025 的機台改派目標事實仍有效。
