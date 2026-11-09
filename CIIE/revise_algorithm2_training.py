from pathlib import Path
from datetime import datetime
import re,shutil
import win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
md=(root/'chapters-25/03-method.md').read_text(encoding='utf-8')
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_algorithm2_revision_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
def find(prefix):
    return next(p for p in doc.Paragraphs if p.Range.Text.startswith(prefix))
title,code=re.search(r'\*\*(Algorithm 2\..*?)\*\*\s+```text\n(.*?)```',md,re.S).groups()
app.UndoRecord.StartCustomRecord('Revise Algorithm 2 to lower-level PPO training')
try:
    start=find('Algorithm 2.').Range.Start
    end=find('方法驗證使用').Range.Start
    lines=code.rstrip().splitlines()
    text=title+'\r'+'\r'.join(l.lstrip() for l in lines)+'\r\r'
    doc.Range(start,end).Text=text
    r=doc.Range(start,start+len(text))
    r.Font.Name='Times New Roman'
    r.Font.NameFarEast='新細明體'
    r.Font.Size=9
    r.Font.Bold=0
    r.Font.Italic=0
    r.Font.Subscript=0
    pf=r.ParagraphFormat
    pf.Alignment=0
    pf.LeftIndent=0
    pf.RightIndent=0
    pf.FirstLineIndent=0
    pf.SpaceBefore=0
    pf.SpaceAfter=0
    pf.LineSpacingRule=0
    pf.KeepTogether=-1
    pf.KeepWithNext=-1
    pf.PageBreakBefore=0
    pf.DisableLineHeightGrid=-1
    pf.Borders.Enable=False
    pars=list(r.Paragraphs)
    pars[0].Range.Font.Bold=-1
    pars[0].Format.SpaceBefore=6
    pars[0].Format.SpaceAfter=3
    pars[0].Format.Borders.Item(-1).LineStyle=1
    for i,line in enumerate(lines): pars[i+1].Format.LeftIndent=(len(line)-len(line.lstrip()))/4*7
    pars[len(lines)].Format.Borders.Item(-3).LineStyle=1
    pars[len(lines)].Format.KeepWithNext=0
    pars[-1].Format.KeepWithNext=0
    for p in pars:
        for match in reversed(list(re.finditer('C_max',p.Range.Text))):
            s=p.Range.Start+match.start()
            doc.Range(s,s+5).Text='Cmax'
            doc.Range(s,s+1).Font.Italic=-1
            doc.Range(s+1,s+4).Font.Subscript=-1
    old=find('完整重排與尾端追加分別以對應模式')
    old.Range.Delete()
    training=next(p for p in md.split('\n\n') if p.startswith('完整重排的 PPO 策略'))
    training=training.replace('$0.5C_{\\max}+0.5\\mathrm{TD}$','0.5Cmax + 0.5TD')
    lead=find('兩個學習型策略的預訓練')
    s=lead.Range.Start
    lead.Range.Text=training+'\r完整重排的下層 PPO 訓練流程如演算法 2 所示。\r'
    p=find('完整重排的 PPO 策略')
    offset=p.Range.Text.index('Cmax')
    doc.Range(p.Range.Start+offset+1,p.Range.Start+offset+4).Font.Subscript=-1
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/algorithm2_training.pdf'),17)
    print('Updated Algorithm 2 and adjacent prose; saved Word. Pages:',doc.ComputeStatistics(2))
finally:
    app.UndoRecord.EndCustomRecord()
