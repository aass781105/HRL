import json
import re
import sys
from pathlib import Path
from docx import Document
from pypdf import PdfReader

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[2]
stem = 'CIIE2026_摘要與前三章_25篇文獻版'
doc = Document(root / (stem + '.docx'))
print('DOCX_CITATION_PARAGRAPHS')
for i, p in enumerate(doc.paragraphs, 1):
    if re.search(r'\[\d+\]', p.text) and not re.match(r'^\[\d+\]', p.text):
        print(i, p.text[:105])

needles = ['A discrete', 'Distributional', 'Large-Scale_', 'Schedule_nervousness', 'A survey of dynamic', 'Multiobjective Flexible', 'A Hybrid']
for needle in needles:
    path = next((root / 'reference_paper').glob(needle + '*.pdf'))
    reader = PdfReader(path)
    print('\nPAPER', path.name, 'PAGES', len(reader.pages))
    text = '\n'.join(p.extract_text() or '' for p in reader.pages[:2])
    # Abstract gives the problem/method without mixing in cited prior work.
    match = re.search(r'abstract\s*[—:–-]?(.*?)(?:Index Terms|Keywords|Key words|1\.?\s*Introduction|I\.\s*INTRODUCTION)', text, re.I | re.S)
    print((match.group(0) if match else text[:5500])[:5500])
    if needle == 'Multiobjective Flexible':
        for i,p in enumerate(reader.pages):
            t = p.extract_text() or ''
            for m in re.finditer(r'minimiz|instability|objective functions',t,re.I):
                if i in [2,3,4]: print('PDF',i+1,re.sub(r'\s+',' ',t[max(0,m.start()-170):m.end()+310]))
    if needle in ['Large-Scale_', 'A Hybrid']:
        for i,p in enumerate(reader.pages):
            t = p.extract_text() or ''
            for m in re.finditer(r'objective|reward function|PPO|DDQN|actor.critic',t,re.I):
                if i in [1,2,3,4,5]: print('METHOD_PDF',i+1,re.sub(r'\s+',' ',t[max(0,m.start()-100):m.end()+250]))
