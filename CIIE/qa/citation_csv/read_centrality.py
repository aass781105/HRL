import csv
import json
import re
import sys
import unicodedata
from pathlib import Path
from pypdf import PdfReader

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader((root/'CIIE_25篇文獻分類與引用對照.csv').open(encoding='utf-8-sig',newline='')))
norm = lambda s: re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD',s).lower())
start, end = map(int, sys.argv[1:3])
for row in rows:
    n = int(row['CIIE參考文獻順序'])
    if not start <= n <= end: continue
    title = row['文獻標題']
    candidates = [p for p in (root/'reference_paper').glob('*.pdf') if norm(title).startswith(norm(p.stem)) or norm(p.stem)==norm(title)]
    assert len(candidates)==1,(title,candidates)
    reader = PdfReader(candidates[0])
    first = '\n'.join(p.extract_text() or '' for p in reader.pages[:3])
    m = re.search(r'abstract\s*[—:–-]?(.*?)(?:Index Terms|Keywords|Key words|Categories and Subject|1\.?\s*Introduction|I\.\s*INTRODUCTION)',first,re.I|re.S)
    abstract = m.group(0) if m else first[:4200]
    print(f'\n[{n}] {title}\nPAGES={len(reader.pages)}\nABSTRACT\n{abstract[:4800]}')
    print('CIIE_USE',row['CIIE內文引用用途'])
    print('CIIE_QUOTES',row['CIIE引用原句與段落上下文'])
    if n in [1,5,7,11,14,16,17,18,19,22,25]:
        texts = [p.extract_text() or '' for p in reader.pages]
        pattern = re.compile(r'(?:\d+\.?|[IVX]+\.)?\s*CONCLUSIONS?(?:\s+AND\s+FUTURE\s+WORK)?',re.I)
        hits = [(i+1,m.start()) for i,t in enumerate(texts) for m in pattern.finditer(t) if m.start()<len(t)]
        # Print last substantive conclusion heading before references when recognizable.
        suitable=[]
        for page,off in hits:
            t=texts[page-1]
            after=t[off:off+2400]
            if page>len(texts)*0.35 and len(after)>400: suitable.append((page,after))
        if suitable:
            page, text=suitable[-1]
            print('CONCLUSION_EXCERPT_PDF',page,'\n',text[:2100])
