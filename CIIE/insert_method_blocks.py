from pathlib import Path
from datetime import datetime
import re, shutil
import win32com.client

root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
qa=root/'method_insert_qa'
qa.mkdir(exist_ok=True)
md=(root/'chapters-25/03-method.md').read_text(encoding='utf-8')
algorithms=re.findall(r'\*\*(Algorithm [12]\..*?)\*\*\s+```text\n(.*?)```',md,re.S)
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
assert doc.Saved, 'Save pending user edits before inserting.'
assert 'Algorithm 1. Upper-Level PPO Training Procedure' not in doc.Content.Text
shutil.copy2(path,path.with_name(path.stem+'_before_algorithms_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))

def anchor(text):
    matches=[p for p in doc.Paragraphs if text in p.Range.Text]
    assert len(matches)==1,(text,len(matches))
    return matches[0].Range.End

def base(r,size=9):
    r.Style=doc.Styles.Item(-1)
    r.Font.Name='Times New Roman'
    r.Font.NameFarEast='新細明體'
    r.Font.Size=size
    r.Font.Bold=0
    pf=r.ParagraphFormat
    pf.Alignment=0
    pf.LeftIndent=0
    pf.RightIndent=0
    pf.FirstLineIndent=0
    pf.SpaceBefore=0
    pf.SpaceAfter=0
    pf.LineSpacingRule=0
    pf.KeepWithNext=0
    pf.KeepTogether=-1
    pf.PageBreakBefore=0
    pf.DisableLineHeightGrid=-1

def algorithm(num):
    title,code=algorithms[num-1]
    pos=anchor(f'流程如演算法 {num} 所示。')
    lines=code.rstrip().splitlines()
    text=title+'\r'+'\r'.join(l.lstrip() for l in lines)+'\r'
    doc.Range(pos,pos).InsertBefore(text)
    r=doc.Range(pos,pos+len(text))
    base(r)
    paragraphs=list(r.Paragraphs)
    cap=paragraphs[0].Range
    cap.Font.Bold=-1
    cap.ParagraphFormat.SpaceBefore=6
    cap.ParagraphFormat.SpaceAfter=3
    cap.ParagraphFormat.KeepWithNext=-1
    cap.ParagraphFormat.Borders.Item(-1).LineStyle=1
    for i,line in enumerate(lines):
        p=paragraphs[i+1]
        p.Format.LeftIndent=(len(line)-len(line.lstrip()))/4*7
        if line.strip().startswith(('for ','while ','if ','else','Input:','Output:')):
            p.Format.KeepWithNext=-1
    paragraphs[-1].Format.SpaceAfter=6
    paragraphs[-1].Format.Borders.Item(-3).LineStyle=1

try:
    app.UndoRecord.StartCustomRecord('Insert chapter 3 algorithms and strategy table')
    algorithm(2)
    pos=anchor('兩者對原排程的承諾程度因而不同。')
    caption='表1. 三種下層策略之排程調整範圍\r'
    doc.Range(pos,pos).InsertBefore(caption+'\r')
    cap=doc.Range(pos,pos+len(caption))
    base(cap,10)
    cap.ParagraphFormat.Alignment=1
    cap.ParagraphFormat.SpaceBefore=6
    cap.ParagraphFormat.SpaceAfter=3
    cap.ParagraphFormat.KeepWithNext=-1
    rows=[l.strip().strip('|').split('|') for l in md.splitlines() if l.startswith('|') and '---' not in l]
    table=doc.Tables.Add(doc.Range(pos+len(caption),pos+len(caption)),len(rows),4)
    table.AllowAutoFit=False
    width=cap.Sections.Item(1).PageSetup.TextColumns.Item(1).Width
    table.PreferredWidthType=3
    table.PreferredWidth=width
    table.Rows.Alignment=1
    table.TopPadding=3
    table.BottomPadding=3
    table.LeftPadding=2
    table.RightPadding=2
    for i,ratio in enumerate([.30,.25,.20,.25],1): table.Columns.Item(i).Width=width*ratio
    base(table.Range,9)
    table.Range.ParagraphFormat.KeepWithNext=0
    table.Rows.AllowBreakAcrossPages=False
    for i,row in enumerate(rows,1):
        for j,text in enumerate(row,1):
            c=table.Cell(i,j)
            c.Range.Text=text.strip().replace('_','_\v')
            c.VerticalAlignment=1
            c.Range.ParagraphFormat.Alignment=1
    table.Rows.Item(1).HeadingFormat=-1
    table.Rows.Item(1).Range.Font.Bold=-1
    table.Borders.Enable=True
    for border in table.Borders:
        border.LineStyle=1
        border.LineWidth=2
        border.Color=0
    algorithm(1)
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(qa/'method_insert.pdf'),17)
    print('Saved',path,'pages',doc.ComputeStatistics(2),'tables',doc.Tables.Count,flush=True)
    for i in range(1,doc.ComputeStatistics(2)+1):
        start=doc.GoTo(1,1,i).Start
        end=doc.GoTo(1,1,i+1).Start if i<doc.ComputeStatistics(2) else doc.Content.End
        r=doc.Range(start,end)
        (qa/f'page-{i}.emf').write_bytes(bytes(r.EnhMetaFileBits))
    print('Exported page EMFs for visual review',flush=True)
finally:
    app.UndoRecord.EndCustomRecord()
