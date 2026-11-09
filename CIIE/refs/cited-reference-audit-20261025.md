# 正文引用與參考文獻核對

## 本輪範圍

依現行 `chapters-25` 七個分章 Markdown 的實際數字引用，保留25篇，建立 [參考文獻](../chapters-25/參考文獻.md)。依第一作者姓氏、名字及後續作者的字母序排序，作者相同再依年份與題名排序。格式採「作者，題名，期刊或會議，卷（期），頁碼或文章編號（年份）」。只更動正文引用編號，不改正文措辭與段落。

當前結構化書目為 [bibliography-current.json](bibliography-current.json)，完整舊新編號及逐篇來源為 [renumbering-20261025-cited-alphabetical.json](renumbering-20261025-cited-alphabetical.json)。舊45篇書目及修改前分章保留於 `qa/references_20261025/before/`；未引用文獻不再占用當前編號。

## 來源與欄位檢查

本輪依專案已保存的 Crossref 原始資料、原文首頁與閱讀紀錄核對作者順序、題名、出版年、刊名、卷期及頁碼。Gao2006 的已存 Crossref 題名錯誤重複兩次，已依 `fulltext/Gao2006.txt` 的原文首頁採單一題名。Dietterich 的已存資料縮寫為 T. G.，依 `fulltext/Dietterich2000.txt` 保留 Thomas G.。Vieira 的原文首頁及 Crossref 均使用 Guilherme E.，書目採此署名。

Ouelhadj與Petrovic採正式卷期出版年2009，2008為線上發表年，證據見 `reading-manifest-25.json` 與 `expanded/classical-reading.md`。Song 的 key 仍為 Song2022，對外書目採正式卷期年2023；Lei採2024而非其 DOI 中的2023。key保留供歷史紀錄識別，不當作正式出版年。

Schulman2017及Ma2021未任意補上 DOI，依保存的原文與正式 arXiv／NeurIPS資料列示。Yang2026的作者、13(9)、116–141與[出版社頁面](https://academic.oup.com/jcde/article/13/9/116/8796012)相符。

Wang2025含運輸作業文獻目前僅有已保存的線上先行出版資料，卷期尚未重新查證，故保留「advance online publication, 1–28 (2025)」，不推定正式卷期。

自動核准審查拒絕批次向公開Crossref查詢本地 DOI 清單，理由是未明確授權向外部服務傳送該清單。該批次查詢未執行；本輪改以專案既存原始紀錄完成查核，不宣稱所有書目均已取得最新線上資料。

## 內文與圖中編號

三個有引用的分章為第一、二、三章。每個引用位置依文獻 key 檢查重編前後對象相同，連續多篇引用按新編號遞增排列。摘要、第四、五章及英文摘要未新增引用或修改文字。

圖4三處仍沿用Word舊編號[16]，所指均為Wang2024，對應前版MD[22]、現行[20]。已同步原生VSDX、SVG及MD使用的PNG；其他圖片未改動。

核對程式為 `qa/verify_cited_references_20261025.py`，結果存於 `qa/references_20261025/verification.json`。本輪核對為書目欄位與引用對象的一致性，不代表重新通讀所有文獻或重新審查每項方法主張。
