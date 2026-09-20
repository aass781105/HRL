from pathlib import Path
import re, json, zipfile
from lxml import etree
from pypdf import PdfReader
from docx import Document

root=Path(__file__).resolve().parent.parent
docx=root/'CIIE2026_摘要與前三章.docx'
doc=Document(docx)
md=(root/'CIIE2026_摘要與前三章.md').read_text(encoding='utf-8')
pdf=PdfReader(root/'qa/CIIE2026_摘要與前三章.pdf')
english=(root/'chapters/99-english-abstract.md').read_text(encoding='utf-8').split('### ABSTRACT')[1].split('Keywords:')[0].strip()
words=len(english.split())
body,refs=md.split('## 參考文獻')
citations=set(int(n) for n in re.findall(r'\[(\d+)\]',body))
reference_ids=[int(n) for n in re.findall(r'^\[(\d+)\]',refs,re.M)]
assert citations==set(range(1,11)),citations
assert reference_ids==list(range(1,11)),reference_ids
assert not re.search(r'\[@|TODO|TBD|待補|其動態環境',md)
assert words<=250
assert docx.stat().st_size<2_000_000
assert len(pdf.pages)<=10
assert len(doc.tables)==2
assert all(str(i)+' ' in md for i in range(1,4))
texts=[p.text for p in doc.paragraphs]
eq_ids=[int(m[1]) for t in texts if (m:=re.search(r'\t\((\d+)\)$',t))]
assert eq_ids==list(range(1,8)),eq_ids
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
with zipfile.ZipFile(docx) as z:
    xml=etree.fromstring(z.read('word/document.xml'))
    assert not xml.xpath('//w:ins|//w:del|//w:commentRangeStart',namespaces=ns)
    native_math=len(xml.xpath('//m:oMath',namespaces=ns))
    assert native_math>=7
    for hf in [n for n in z.namelist() if re.match(r'word/(header|footer)\d+.xml',n)]:
        assert not etree.fromstring(z.read(hf)).xpath('//w:t/text()',namespaces=ns)
    section_columns=xml.xpath('//w:sectPr/w:cols/@w:num',namespaces=ns)
    assert section_columns==['1','2'],section_columns
assert '其原始環境' in ''.join(texts)
report={'status':'PASS','pages':len(pdf.pages),'english_abstract_words':words,'references':10,'tables':2,'numbered_equations':7,'native_math_objects':native_math,'bytes':docx.stat().st_size,'section_columns':section_columns,'render':'Microsoft Word COM PDF + bundled Poppler 140 dpi; all 5 pages visually inspected','limits':'Authors pending; no empirical results supplied; Lei full text read from third-party transcription'}
(root/'qa/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
