from pathlib import Path
import re,win32com.client
root=Path(__file__).resolve().parent
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if d.Name=='CIIE 2026_Full Paper_李信翰.docx')
ps=list(doc.Paragraphs)
body=next(p for p in ps if p.Range.Text.startswith('若下層策略超出'))
for p in ps:
    if p.Range.Text.startswith(('完整重排的 PPO 策略','完整重排的下層 PPO 訓練')):
        p.Range.ParagraphFormat=body.Format.Duplicate
        p.Format.Borders.Enable=False
        p.Range.Font.Size=10
        p.Range.Font.Name='Times New Roman'
        p.Range.Font.NameFarEast='新細明體'
        p.Range.Font.Bold=0
i=next(i for i,p in enumerate(ps) if p.Range.Text.startswith('Algorithm 2.'))
j=next(j for j in range(i+1,len(ps)) if ps[j].Range.Text.startswith('Return the best validated policy'))
code=re.search(r'\*\*Algorithm 2\..*?```text\n(.*?)```',(root/'chapters-25/03-method.md').read_text(encoding='utf-8'),re.S).group(1).rstrip().splitlines()
assert j-i==len(code)
for k,p in enumerate(ps[i:j+1]):
    p.Format.FirstLineIndent=0
    p.Format.LeftIndent=0 if k==0 else (len(code[k-1])-len(code[k-1].lstrip()))/4*7
    p.Format.SpaceBefore=0
    p.Format.SpaceAfter=0
    p.Format.Borders.Enable=False
    p.Format.KeepWithNext=-1 if k<len(code) else 0
ps[i].Format.Borders.Item(-1).LineStyle=1
ps[i].Format.SpaceBefore=6
ps[i].Format.SpaceAfter=3
ps[j].Format.Borders.Item(-3).LineStyle=1
doc.Repaginate()
doc.Save()
doc.ExportAsFixedFormat(str(root/'method_insert_qa/algorithm2_training.pdf'),17)
print('Verified paragraph count and finalized formatting')
