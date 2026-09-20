# 補足25篇 Learning scheduling 文獻包

- 任務：找5篇尚未列入現有10篇、關於深度強化學習排程、圖狀態與工序機台决策的真實文獻，取得並閱讀原文。優先 Zhang2020 Learning to Dispatch for Job Shop Scheduling、Park2021 Learning to schedule job-shop problems、Tassel2021 A reinforcement learning environment of the job-shop scheduling problem、近期FJSP dual attention、排程DRL原文綜述（非泛用RL教科書）。若候選無法取得原文，換同領域可讀原文。
- 讀 refs/evidence-map.md、chapters/02-literature.md；不要重用Song2023/Schulman2017等既有10篇。另組agent在找經典重排程，另組找動態FJSP。請聚焦學習模型／表示與JSP/FJSP方法。
- 獨占输出 refs/expanded/learning.json、refs/expanded/learning-reading.md；可新增 refs/fulltext/<唯一鍵>.pdf/.txt。禁止修改主章節或build_manuscript.py。
- 每篇JSON包含 key, authors(完整姓名字串陣列), year, title, venue, volume, issue, pages, doi, original_url, local_pdf(可null), reference(核對書目字串), read_sections, claims(3-5個保守可用論點), limitations, proposed_citation_location。
- 原文必須實際閱讀，不只下載抽字；至少問題、方法及结论，主張对应具体section/pages。標出JSP vs FJSP、靜態 vs 動態及makespan vs tardiness，不將不同問題論文效能直接轉移。優先出版社、作者、機構或arXiv版本，正式卷期及年份需核實。
- Python固定 C:/Users/TY_HONG/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe，pypdf已有。網路可web搜尋，下載公開PDF在需要時require_escalated。不變更系統工具。
- 不虛構結果、不以摘要湊數、不將綜述轉引當作已讀各篇原文。務必交付5篇，阻塞時換相關可讀來源。
- 完成回報5keys、可整合的比較軸與風險；不直接寫正文，主代理統整。
