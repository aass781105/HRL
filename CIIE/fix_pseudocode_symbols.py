from pathlib import Path
from datetime import datetime
import re, shutil
import win32com.client

root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_symbol_fix_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
targets=[]
active=False
for p in doc.Paragraphs:
    text=p.Range.Text
    if text.startswith(('Algorithm 1.','Algorithm 2.')): active=True
    if active and not text.strip(): active=False
    if active:
        for m in re.finditer(r'\b[smar]_k\b|\bC_max\b|πθ|Vφ',text):
            targets.append((p.Range.Start+m.start(),p.Range.Start+m.end(),m.group()))
app.UndoRecord.StartCustomRecord('Format pseudocode mathematical subscripts')
try:
    for start,end,old in reversed(targets):
        new=old.replace('_','')
        r=doc.Range(start,end)
        r.Text=new
        r=doc.Range(start,start+len(new))
        r.Font.Subscript=0
        r.Font.Italic=-1
        sub=doc.Range(start+1,start+len(new))
        sub.Font.Subscript=-1
        if old=='C_max': sub.Font.Italic=0
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/symbol_fix.pdf'),17)
    print('Formatted',len(targets),'variable occurrences; saved existing Word document.')
finally:
    app.UndoRecord.EndCustomRecord()
