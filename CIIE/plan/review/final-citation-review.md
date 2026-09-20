# 摘要及前三章引用複核

複核日期：2026-09-16。範圍：`chapters/00-abstract.md`、`01-introduction.md`、`02-literature.md`、`03-method.md`、`99-english-abstract.md` 與 `refs/evidence-map.md`。本次未修改正文。

## 結論

就本次查閱的原文段落與證據紀錄，核心引文主張有支持；未發現虛構實驗數值、已達成效能改善或全球首次等聲稱。中文與英文摘要均將比較實驗寫為規劃。Lei2024 已作為最接近前作明確介紹，研究定位限定於釋放時機與修改自由度共同控制，以及交期與穩定性成本；沒有把階層式學習、暫存工單或二元釋放冒認為本研究首創。

需完成以下兩項小幅修正後，引用表述可通過本次複核；本結論不等於已窮盡相關文獻或已驗證方法成效。

## 必要修正

1. `chapters/03-method.md:39`：「並非直接沿用其動態環境」改成「並非直接沿用其原始環境」或「因此須另行建立快照子問題的排程環境」。Song 的原研究為靜態 FJSP；雖然按事件逐步派工，不能將其稱為動態工單到達環境。本文前文對靜態／動態的區分正確，這裡僅需移除誤導性用語。原文 Sec. III 決策過程及 action space 說明可行配對須前置工序完成、機台閒置並立即開始加工；正文對改為「可排定配對」的改動已清楚揭露。
2. `refs/evidence-map.md:11`：Gao2006 的證據位置「Sec2、3、4、7」補入「5」。瓶頸移動及關鍵路徑鄰域主要在 Sec. 5 / 5.1；Sec. 3.1 支持雙向量表示。正文描述可保留。此項為證據定位完善，沒有發現方法內容誤引。

## 主要核對結果

| 主張 | 原文核對與判斷 |
|---|---|
| Vieira 的重排政策／方法區分及 stability／robustness | 本地原文的 rescheduling taxonomy 與相關定義支持週期、事件、混合政策及右移、部分、完整重排的整理；正文未混同穩定性與穩健性。 |
| Gao 的編碼及瓶頸搜尋 | 本地 Gao2006 原文 Sec. 3.1、5、7 支持；使用的確為 GECCO 2006 會議篇，正文與證據表未冒充原清單中的 2007 期刊篇。 |
| Song 的異質圖、工序—機台配對與靜態 makespan | 本地原文 Sec. III 與決策描述支持。第三章已將自身快照解碼、遮罩修改與原方法區分；僅需修正上列「動態環境」一詞。鍵名 Song2022 與正式刊年 2023 的差異已在證據表揭露。 |
| Chang 的四種規則及事件觸發 | 本地原文 Sec. 3.4 的四種複合規則及後續系統事件定義支持；新工單到達或工序完成觸發重排，提前／延遲懲罰亦有原文依據。 |
| An 的三種策略及穩定性 | 作者公開稿 Sec. II.C 支持保留、完整重排及空隙插入；插入策略要求既有排程不变及連續空隙足夠。Sec. II.E 式 (13) 支持機台、順序、開始時間變動分級，並在多種變動並存時採最高嚴重程度。本文已將自己的 ASD、pair-flip、MC 及容許右移的插入模式與原作區分。 |
| Sutton／Dietterich／Burke／PPO 的理論背景 | `refs/theory-reading.md` 提供原文頁面與適用限制，正文未聲稱自身實作 MAXQ，也未搬用其收斂保證；PPO clipping 未被寫成可行性或效能保證。 |
| Lei 的高層釋放與下層排程 | 查閱原刊全文轉錄 Sec. III：高層為 DDQN；兩個狀態特徵為暫存工單數與機台完成時間變異，動作為二元釋放；下層分工工序與機台。第一章 1.2、第二章 2.5 的描述及差異定位與此一致。 |

## 來源及範圍限制

Lei2024 的全文內容目前透過第三方 Scribd 原刊排版轉錄查閱，並非作者或出版社直接提供的 PDF；證據表已如實註記。可核對本文使用的具體段落，但應保留「投稿前核對出版社版」事項，不把它描述成已取得出版社原始 PDF。本次沒有以「原文未出現某詞」推論全球文獻不存在該研究。

An 的公開全文為作者上傳稿：[ResearchGate 原文](https://www.researchgate.net/publication/359238776_Multiobjective_Flexible_Job-Shop_Rescheduling_With_New_Job_Insertion_and_Machine_Preventive_Maintenance)。Lei 的近似前作全文：[原刊排版轉錄](https://www.scribd.com/document/751477259/Large-Scale-Dynamic-Scheduling-for-Flexible-Job-Shop-With-Random-Arrivals-of-New)。其餘核對使用 `refs/fulltext/` 本地原文及 `refs/theory-reading.md` 的明確閱讀紀錄。

本次確認的是所引主張與已查閱原文位置的對應，沒有宣稱原始 25 篇均已取得、逐字讀完或可引用。
