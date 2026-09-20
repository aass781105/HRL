# 補足25篇 Classical / dynamic rescheduling 文獻包

- 任務：找出5篇尚未列入現有10篇、與FJSP、動態重排程、效率及穩定性直接相關的真實文獻，取得並閱讀原文的相關方法章節。優先追查原清單可修正的經典文獻，例如Brandimarte1993、Ouelhadj2009、Fattahi2010、ShenYao2015、Pujawan2004；若無法取得原文，可以另找同主題可信開放原文替代，不能用摘要湊數。
- 先讀 refs/evidence-map.md、refs/original-list-audit.md、chapters/02-literature.md。遵循已讀evidence-driven-writing及literature-review技能；本文並非systematic review。
- 獨占輸出 refs/expanded/classical.json、refs/expanded/classical-reading.md；可新增 refs/fulltext/<唯一鍵>.pdf/.txt。禁止修改主章節或build_manuscript.py。
- 每篇JSON項目包含 key, authors(姓名字串陣列), year, title, venue, volume, issue, pages, doi, original_url, local_pdf(可null), reference(完整已核對書目字串), read_sections, claims(3-5個保守可用論點), limitations, proposed_citation_location。
- 原文必須實際閱讀，不只下載與抽字；讀法及頁碼誠實記錄。若來源為作者稿/第三方轉錄要標示，优先作者/機構/出版社PDF。至少讀問題、方法、結论；引用特定指標一定讀原式。未讀實驗勿聲稱讀完全文。
- 需要web搜尋；公開PDF可用urllib下載，restricted若失敗可require_escalated。Python固定 C:/Users/TY_HONG/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe，已有pypdf。勿暴露憑證，勿用付費繞過。
- 不虛構作者、年份、DOI或结果；不将相似書目冒充原清單。發現來源阻塞就換可讀且同主題來源，目標確實交付5篇。
- 完成後回報5個keys、最重要新發現、引用風險。不要直接寫正文，主代理統整。
