from pathlib import Path
import re, json, zipfile
from lxml import etree
from pypdf import PdfReader
from docx import Document

root=Path(__file__).resolve().parent.parent
stem='CIIE2026_摘要與前三章_25篇文獻版'
docx=root/(stem+'.docx')
doc=Document(docx)
md=(root/(stem+'.md')).read_text(encoding='utf-8')
bib=json.loads((root/'refs/bibliography-25.json').read_text(encoding='utf-8'))
pdf=PdfReader(root/'qa'/(stem+'.pdf'))
english=(root/'chapters-25/99-english-abstract.md').read_text(encoding='utf-8').split('### ABSTRACT')[1].split('Keywords:')[0].strip()
body,refs=md.split('## 參考文獻')
citations=set(int(n) for n in re.findall(r'\[(\d+)\]',body))
reference_ids=[int(n) for n in re.findall(r'^\[(\d+)\]',refs,re.M)]
assert citations==set(range(1,26)),citations
assert reference_ids==list(range(1,26)),reference_ids
assert len(bib)==len({r['key'] for r in bib})==25
assert all(Path(root/r['read_record']).exists() for r in bib)
assert not re.search(r'\[@|TODO|TBD|待補|其動態環境',md)
assert len(english.split())<=250
assert docx.stat().st_size<2_000_000
assert len(pdf.pages)<=10
assert len(doc.tables)==2
texts=[p.text for p in doc.paragraphs]
eq_ids=[int(m[1]) for t in texts if (m:=re.search(r'\t\((\d+)\)$',t))]
assert eq_ids==list(range(1,8)),eq_ids
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
with zipfile.ZipFile(docx) as z:
    xml=etree.fromstring(z.read('word/document.xml'))
    assert not xml.xpath('//w:ins|//w:del|//w:commentRangeStart',namespaces=ns)
    assert len(xml.xpath('//m:oMath',namespaces=ns))>=7
    for hf in [n for n in z.namelist() if re.match(r'word/(header|footer)\d+.xml',n)]:
        assert not etree.fromstring(z.read(hf)).xpath('//w:t/text()',namespaces=ns)
    assert xml.xpath('//w:sectPr/w:cols/@w:num',namespaces=ns)==['1','2']
report={'status':'PASS','pages':len(pdf.pages),'english_abstract_words':len(english.split()),'references_in_body_and_bibliography':25,'unique_papers':25,'tables':2,'numbered_equations':7,'bytes':docx.stat().st_size,'source_groups':{g:sum(r['source_group']==g for r in bib) for g in ['base','classical','learning','dynamic']}}
(root/'qa/verification-25.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
