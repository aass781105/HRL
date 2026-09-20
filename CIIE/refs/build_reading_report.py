from pathlib import Path
import json,re

root=Path(__file__).resolve().parent.parent
rows=json.loads((root/'refs/bibliography-25.json').read_text(encoding='utf-8'))
chapters=list((root/'chapters-25').glob('*.md'))
scopes={
'An2023':'作者上傳原稿Sec.II.C、II.E式(13)、II.F及III.A：三種重排策略、不穩定度與演算法。',
'Burke2013':'作者機構PDF pp.1、3–4、7–9、20–22：超啟發式分類、選擇與接受、討論及限制。',
'Chang2022':'出版社PDF pp.1–4、Sec.3.4–3.7及Sec.4–6：事件、DDQN複合規則、早完工與遲交目標。',
'Dietterich2000':'機構PDF p.1、pp.12–16、21–24、27–28、34–48、71–74：MAXQ分解、最適性、抽象條件與討論。',
'Gao2006':'GECCO2006原文Sec.2–5及7：問題、雙向量表示、GA／瓶頸搜尋及結論。不是原清單Gao2007期刊版。',
'Lei2024':'原刊全文轉錄pp.1010–1013 Sec.III及pp.1016–1017：二元釋放、下層代理與結論。來源為第三方Scribd，書目以作者網站及Crossref核對。',
'Schulman2017':'arXiv v2原文共12頁已讀，尤其Sec.3式(7)與Sec.5；不將PPO視為可行性或收斂保證。',
'Song2022':'2022接受稿pp.1–10、Sec.III–VI及附錄：異質圖、工序機台配對、PPO與靜態makespan。書目使用正式2023卷期。',
'Sutton1999':'42頁作者稿以頁面影像讀p.1、pp.3–20、35–37：options、SMDP及持續時間。原PDF抽字亂碼，未把文字抽取成功当成讀畢。',
'Vieira2003':'作者稿PDF pp.7–15、17–24：策略／政策／方法、觸發時機與穩定性。'
}
def locs(key):
    out=[]
    for p in chapters:
        head='摘要'
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            if line.startswith('#'):head=line.lstrip('# ').strip()
            if '[@'+key+']' in line and head not in out:out.append(head)
    return '；'.join(out)
for r in rows:
    if r['source_group']=='base':
        path=root/'refs/fulltext'/(r['key']+'.pdf')
        r['local_pdf']=str(path.relative_to(root)).replace('\\','/') if path.exists() else None
        r['read_sections']=scopes[r['key']]
    r['manuscript_locations']=locs(r['key'])
    assert r['manuscript_locations'],r['key']
pdfcount=sum(bool(r.get('local_pdf')) for r in rows)
header=f'''# 25篇文獻閱讀與整合紀錄

本次依使用者授權自行檢索、修正與替換來源，保留前版10篇，新增15篇，合計25篇不同論文。**這25篇均已閱讀支持正文主張的原文章節，並全部實際引用於摘要與前三章版本的正文；不是將原清單25篇全數讀畢的宣稱，也不是只增加書目。**

[25篇文獻版 Word](C:/Users/TY_HONG/Desktop/CIIE/CIIE2026_摘要與前三章_25篇文獻版.docx)另存為新檔，原10篇版本保留。[Markdown稿](C:/Users/TY_HONG/Desktop/CIIE/CIIE2026_摘要與前三章_25篇文獻版.md)亦同步更新。

## 本次調整

緒論補入生產協調及排程變動的實務動機；文獻探討依事件、控制層級、穩定性、圖表示及獎勵重新整合；方法章補明模擬時鐘、差分獎勵的適用界線與計算成本比較。研究定位已納入Shen與Yao、Lei及兩組不同作者的Wu研究，明確承認效率與穩定性、學習式釋放及階層目標選擇皆已有先例。本文只提出多種修改範圍共同控制的可檢驗設計，不宣稱全球首次或實證改善。

新增來源分為經典重排與穩定性5篇、學習式表示5篇、動態／不確定性方法5篇。Oh2022的動態性為加工及換線變異，並無回合中新工單到達；正文已明確區分。Tassel2021為arXiv預印本，PPO亦為預印本；其餘有正式期刊或會議出版資料，不將本清單稱為25篇Q1期刊。

## 閱讀與取得界線

共{pdfcount}篇保留本地PDF，另{25-pdfcount}篇由出版社全文HTML、作者上傳全文或原刊轉錄閱讀。下載PDF或查到DOI不等於讀畢；每篇下方列出實讀章節，沒有宣稱未讀的實驗、附錄或綜述引用文獻也已讀完。Lei2024使用第三方Scribd原刊轉錄，投稿前仍宜取得出版社PDF再核對。An、Ouelhadj、Pujawan及Tiacci使用作者上傳全文；Oh使用出版社HTML。

23筆DOI已由Crossref或DataCite再次取得正式metadata；另外兩篇為以arXiv原文核對的Schulman2017，以及以NeurIPS會議頁與原文核對的Zhang2020。出版年以正式卷期為準，因此Song列2023、Wang列2024、Smit列2025。Gao2006的Crossref題名重複，依原文保留一次；Ouelhadj的2008線上日期未取代2009卷期年。

## 25篇總表

編號與Word參考文獻一致。表中的來源指本次實際閱讀版本；出版資訊另見各篇完整書目。

| 編號 | 論文與出版年 | 原文取得 | 本文引用位置 |
|---|---|---|---|
'''
lines=[header]
for r in rows:
    year=r.get('year') or re.search(r'\((\d{4})\)',r['reference'])[1]
    title=r.get('title') or re.search('“(.+?)”',r['reference'])[1].rstrip('.')
    kind='本地PDF' if r.get('local_pdf') else ('出版社HTML' if r['key']=='Oh2022' else '原文全文網頁')
    lines.append(f'| {r["number"]} | {r["sort_author"]}等，{year}：{title} | [{kind}]({r["original_url"]}) | {r["manuscript_locations"]} |\n')
lines.append('\n## 逐篇閱讀依據\n')
for r in rows:
    lines.append(f'\n### [{r["number"]}] {r["key"]}\n\n{r["reference"]}\n')
    if r.get('local_pdf'):lines.append(f'\n[已保存的原文PDF](C:/Users/TY_HONG/Desktop/CIIE/{r["local_pdf"]})。\n')
    scope=r['read_sections'];scope='；'.join(scope) if isinstance(scope,list) else scope
    lines.append('\n實讀範圍：'+scope+'\n')
    if r.get('claims'):lines.append('\n可用論點：'+' '.join(r['claims'])+'\n')
    if r.get('limitations'):lines.append('\n使用限制：'+' '.join(r['limitations'])+'\n')
    lines.append(f'\n[完整閱讀紀錄](C:/Users/TY_HONG/Desktop/CIIE/{r["read_record"]})。\n')
lines.append('''
## 驗證與後續研究資料

最終稿依CIIE範本編排，七頁、兩張比較表、七個原生Word編號公式，英文摘要187字。正文引用與參考文獻1–25逐一相符；自動檢查另排除重複DOI、未解析引用與遺漏來源。Word轉成頁面影像後逐頁檢查，最終紀錄在qa/verification-25.json及plan/review。

作者中英文姓名、單位及聯絡資料仍未提供，相應位置留白。網路與PPO數值參數、資料分布及實驗结果尚待實作；本次沒有自行填造。原始paper清單的錯配與未能確認項保留於refs/original-list-audit.md，本次以可讀且相關的真實研究替換，沒有將候選論文冒充原列項目。
''')
out=root/'25篇文獻閱讀與整合紀錄.md'
out.write_text(''.join(lines).replace('当成','當成').replace('结果','結果'),encoding='utf-8')
(root/'refs/reading-manifest-25.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'report':str(out),'papers':len(rows),'local_pdfs':pdfcount,'web_originals':25-pdfcount},ensure_ascii=False))
