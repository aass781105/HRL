"""Read the current 25-reference Word manuscript and preserve citation locations."""
import json
import re
import sys
import unicodedata
from pathlib import Path
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[2]
stem = 'CIIE2026_摘要與前三章_25篇文獻版'
docpath = root / (stem + '.docx')
doc = Document(docpath)
bib = json.loads((root / 'refs/bibliography-25.json').read_text(encoding='utf-8-sig'))
normalize = lambda s: re.sub(r'\s+', '', unicodedata.normalize('NFKC', s))
pdfpages = [normalize(p.extract_text() or '') for p in PdfReader(root / 'qa' / (stem + '.pdf')).pages]
entries = {i: [] for i in range(1, 26)}
reference_text = {}
section = ''
section_para = 0
body_para = 0
table_no = 0
in_refs = False

def add(text, location, table=False):
    refs = sorted(set(int(n) for n in re.findall(r'\[(\d+)\]', text)))
    if not refs:
        return
    anchor = normalize(text)
    # Exact consecutive text is required; omit PDF page if it cannot be located.
    anchor = anchor[:min(35, len(anchor))]
    pages = [i + 1 for i,t in enumerate(pdfpages) if anchor and anchor in t]
    if pages:
        location += '；對照PDF第' + '、'.join(map(str, pages)) + '頁'
    for n in refs:
        assert n in entries, f'Unknown reference {n}'
        entries[n].append({'location': location, 'text': text, 'kind': 'table' if table else 'paragraph'})

for child in doc.element.body.iterchildren():
    if child.tag.endswith('}p'):
        body_para += 1
        p = Paragraph(child, doc)
        text = p.text.strip()
        if text == '參考文獻':
            in_refs = True
            continue
        if in_refs:
            match = re.match(r'^\[(\d+)\]\s*(.+)', text)
            if match:
                reference_text[int(match[1])] = match[2]
            continue
        if re.match(r'^\d+(?:\.\d+)?\s+\S', text):
            section, section_para = text, 0
            continue
        if not text:
            continue
        section_para += 1
        add(text, f'{section}／第{section_para}段（Word正文段落{body_para}）')
    elif child.tag.endswith('}tbl') and not in_refs:
        table_no += 1
        table = Table(child, doc)
        for row_no, row in enumerate(table.rows, 1):
            text = '｜'.join(c.text.strip() for c in row.cells)
            add(text, f'{section}／表{table_no}第{row_no}列（含表頭）', table=True)

assert len(reference_text) == len(bib) == 25
for i, item in enumerate(bib, 1):
    assert normalize(reference_text[i]) == normalize(item['reference']), f'Bibliography mismatch at {i}'
    assert entries[i], f'Missing citations for {i}'

payload = {'manuscript': str(docpath), 'pdf': str(root / 'qa' / (stem + '.pdf')),
           'references': bib, 'citations': entries,
           'note': '以25篇文獻版DOCX為準。小節段落含公式／表題等非空文字段落、不含小節標題與表格；Word正文段落為文件頂層段落順序。PDF頁碼僅列找到相同原文的位置。'}
out = Path(__file__).with_name('citation_sources.json')
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'references':len(bib), 'citation_occurrences':sum(map(len, entries.values())),
                  'counts':{i:len(e) for i,e in entries.items()}, 'source':str(docpath)},ensure_ascii=False))
