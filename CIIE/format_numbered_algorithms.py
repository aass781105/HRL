from pathlib import Path
from datetime import datetime
import re,shutil
import win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
md=(root/'chapters-25/03-method.md').read_text(encoding='utf-8')
blocks=re.findall(r'\*\*(Algorithm [12]\..*?)\*\*\s+```text\n(.*?)```',md,re.S)
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_numbered_algorithms_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))

def logical_lines(code):
    lines=[]
    for line in code.rstrip().splitlines():
        if line.strip().startswith(('and tail appending;','snapshot under','merge the solution','estimate, reward,','objective, value loss,')):
            lines[-1]+=' '+line.strip()
        else: lines.append(line)
    return lines

app.UndoRecord.StartCustomRecord('Number and align pseudocode steps')
try:
    try: code_style=doc.Styles.Item('CIIE Algorithm Code')
    except Exception: code_style=doc.Styles.Add('CIIE Algorithm Code',1)
    code_style.AutomaticallyUpdate=False
    for num in [2,1]:
        title,code=blocks[num-1]
        lines=logical_lines(code)
        ps=list(doc.Paragraphs)
        i=next(i for i,p in enumerate(ps) if p.Range.Text.startswith(f'Algorithm {num}.'))
        if num==2:
            j=next(j for j in range(i+1,len(ps)) if 'Return the best validated policy' in ps[j].Range.Text)
        else:
            heading=next(j for j in range(i+1,len(ps)) if ps[j].Range.Text.strip()=='下層策略')
            j=max(j for j in range(i+1,heading) if ps[j].Range.Text.strip())
        start,end=ps[i].Range.Start,ps[j].Range.End
        entries=[(title,0,False)]
        number=0
        for line in lines:
            content=line.strip()
            depth=(len(line)-len(line.lstrip()))//4
            numbered=not content.startswith(('Input:','Output:'))
            if numbered:
                number+=1
                content=f'{number}\t'+content
            entries.append((content,depth,numbered))
        text='\r'.join(e[0] for e in entries)+'\r'
        doc.Range(start,end).Text=text
        r=doc.Range(start,start+len(text))
        r.Style=code_style
        r.ListFormat.RemoveNumbers()
        r.Font.Name='Times New Roman'
        r.Font.NameFarEast='新細明體'
        r.Font.Size=9
        r.Font.Bold=0
        r.Font.Italic=0
        r.Font.Subscript=0
        paragraphs=list(r.Paragraphs)
        for idx,(content,depth,numbered) in enumerate(entries):
            p=paragraphs[idx]
            pf=p.Format
            pf.CharacterUnitLeftIndent=0
            pf.CharacterUnitRightIndent=0
            pf.CharacterUnitFirstLineIndent=0
            pf.Alignment=0
            pf.RightIndent=0
            pf.LeftIndent=18+depth*7 if numbered else 0
            pf.FirstLineIndent=-(18+depth*7) if numbered else 0
            pf.TabStops.ClearAll()
            if numbered: pf.TabStops.Add(18+depth*7,0,0)
            pf.SpaceBefore=0
            pf.SpaceAfter=1
            pf.LineSpacingRule=0
            pf.DisableLineHeightGrid=-1
            pf.KeepTogether=-1
            pf.KeepWithNext=-1 if idx<len(entries)-1 else 0
            pf.PageBreakBefore=0
            pf.Borders.Enable=False
            prefix=re.match(r'(?:\d+\t)?(end for|end while|end if|else|for|while|if|Input:|Output:|Return)\b',content)
            if prefix:
                a,b=prefix.span(1)
                doc.Range(p.Range.Start+a,p.Range.Start+b).Font.Bold=-1
        paragraphs[0].Range.Font.Bold=-1
        paragraphs[0].Format.SpaceBefore=6
        paragraphs[0].Format.SpaceAfter=3
        paragraphs[0].Format.Borders.Item(-1).LineStyle=1
        paragraphs[len(entries)-1].Format.Borders.Item(-3).LineStyle=1
        targets=[]
        for p in paragraphs[:len(entries)]:
            for match in re.finditer(r'\b[smar]_k\b|C_max|πθ|Vφ',p.Range.Text):
                targets.append((p.Range.Start+match.start(),p.Range.Start+match.end(),match.group()))
        for a,b,old in reversed(targets):
            new=old.replace('_','')
            doc.Range(a,b).Text=new
            doc.Range(a,a+len(new)).Font.Italic=-1
            doc.Range(a+1,a+len(new)).Font.Subscript=-1
            if old=='C_max': doc.Range(a+1,a+len(new)).Font.Italic=0
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/numbered_algorithms.pdf'),17)
    print('Saved numbered algorithms; pages',doc.ComputeStatistics(2))
finally:
    app.UndoRecord.EndCustomRecord()
