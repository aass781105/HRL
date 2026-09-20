# 補足25篇 Dynamic FJSP 文獻包

- 任務：找5篇尚未列入既有10篇的動態FJSP／動態生產排程／重排程與DRL研究，取得並讀原文相關章節。可優先修正原清單 Shu Luo2020 new job insertions、LuoZhangFan2021 dynamic multiobjective（若原文可讀），以及較新動態FJSP多代理／reward shaping／交期研究；無全文便換可讀原文，保持直接相關而非塞泛用RL。
- 讀 refs/evidence-map.md、refs/original-list-audit.md、chapters/02-literature.md。不要重用既有An、Chang、Lei等10篇。另一組經典方法、另一組靜態學習方法，請聚焦動態事件與目標／穩定性。
- 獨占輸出 refs/expanded/dynamic.json、refs/expanded/dynamic-reading.md；可新增 refs/fulltext/<唯一鍵>.pdf/.txt。禁止修改主章節與build_manuscript.py。
- 每篇JSON包含 key, authors(完整姓名字串陣列), year, title, venue, volume, issue, pages, doi, original_url, local_pdf(可null), reference(核實書目字串), read_sections, claims(3-5個保守論點), limitations, proposed_citation_location。
- 原文需讀問題、方法、结论及支撐所用claims的具體位置；不只下載抽字或讀摘要。記下動態來源、新工單何時加入、重排觸發、舊作業可修改範圍、reward/objective、是否評估stability；缺項如實寫未明，不猜。
- Python固定 C:/Users/TY_HONG/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe，pypdf已有。web搜全文，必要時require_escalated下載公開原文。優先作者、機構、出版社PDF，不绕付費。
- 不把學習算法作者誤配、不從題目推方法、不虛構結果。若找不到目標paper全文，改用相近直接相關可讀paper，務必完成5篇。
- 完成回報5keys、對本稿新穎性有無影響及风险；主代理整合正文。
