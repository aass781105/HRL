from pathlib import Path
from datetime import datetime
import re,shutil
import win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
source=(root/'CIIE2026_摘要與前三章_25篇文獻版.md').read_text(encoding='utf-8')
section=source.split('## 參考文獻',1)[1].split('\n## ',1)[0]
refs=re.findall(r'^\[\d+\].+$',section,re.M)
assert len(refs)==25
assert [int(re.match(r'\[(\d+)\]',s).group(1)) for s in refs]==list(range(1,26))
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_references_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
app.UndoRecord.StartCustomRecord('Replace template references with research bibliography')
try:
    heading=next(p for p in doc.Paragraphs if p.Range.Text.strip()=='參考文獻')
    start=heading.Range.End
    next_heading=next(p for p in doc.Paragraphs if p.Range.Start>start and p.Range.Text.strip().lower().startswith('a large language model-driven'))
    end=next_heading.Range.Start
    # Detach only the obsolete EndNote bibliography and its hidden citation data.
    for field in reversed(list(doc.Fields)):
        code=field.Code.Text
        if ('EN.REFLIST' in code and field.Result.Start>=start and field.Result.Start<end) or ('EN.CITE.DATA' in code and heading.Range.Start<=field.Code.Start<end):
            field.Unlink()
    heading=next(p for p in doc.Paragraphs if p.Range.Text.strip()=='參考文獻')
    next_heading=next(p for p in doc.Paragraphs if p.Range.Start>heading.Range.End and p.Range.Text.strip().lower().startswith('a large language model-driven'))
    start,end=heading.Range.End,next_heading.Range.Start
    text='\r'.join(refs)+'\r\r'
    doc.Range(start,end).Text=text
    r=doc.Range(start,start+len(text))
    r.ListFormat.RemoveNumbers()
    r.Font.Name='Times New Roman'
    r.Font.NameFarEast='新細明體'
    r.Font.Size=10
    r.Font.Bold=0
    r.Font.Italic=0
    r.Font.Subscript=0
    r.Font.Superscript=0
    r.Font.Hidden=0
    pf=r.ParagraphFormat
    pf.Alignment=0
    pf.LeftIndent=21
    pf.FirstLineIndent=-21
    pf.RightIndent=0
    pf.SpaceBefore=0
    pf.SpaceAfter=4
    pf.LineSpacingRule=0
    pf.DisableLineHeightGrid=-1
    pf.KeepTogether=-1
    pf.KeepWithNext=0
    pf.PageBreakBefore=0
    pf.Borders.Enable=False
    body=doc.Range(0,heading.Range.Start).Text
    cited=sorted(set(int(n) for n in re.findall(r'\[(\d+)\]',body)))
    assert all(1<=n<=25 for n in cited)
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/references_updated.pdf'),17)
    print('Replaced bibliography with 25 references; body citation IDs:',cited)
    print('Pages:',doc.ComputeStatistics(2))
finally:
    app.UndoRecord.EndCustomRecord()
