from pathlib import Path
from datetime import datetime
import re,shutil
import win32com.client
root=Path(__file__).resolve().parent
pairs=[('開始時間','開始加工時間'),('開工時間','開始加工時間'),('高低層','上下層'),('高層','上層'),('四種排程處理模式','四種上層動作'),('排程模式','排程調整模式'),('機台負荷','機台負載'),('舊工序','既有工序'),('舊工作','既有工序'),('新工作','新工序'),('各項回饋的計算時點','各項獎勵的計算時點'),('累積成本記為','累積穩定性成本記為'),('工序－機台','工序—機台'),('近端策略最佳化（PPO）','近端策略最佳化（Proximal Policy Optimization, PPO）'),('多層感知器（MLP）','多層感知器（Multilayer Perceptron, MLP）'),('在製工單（WIP）','在製工單（Work in Process, WIP）'),('總遲交量估計','總遲交時間估計值'),('最大完工時間與總遲交，','最大完工時間與總遲交時間，'),('兼顧總遲交與','兼顧總遲交時間與'),('考量總遲交與','考量總遲交時間與'),('將剩餘 Buffer 納入排程','將緩衝區中的剩餘工單納入排程'),('若仍有 Buffer','若緩衝區仍有待排工單')]
title='Hierarchical Reinforcement Learning for Dynamic Flexible Job Shop Scheduling Considering Schedule Stability'
abstract='Dynamic flexible job shop scheduling requires timely scheduling decisions and adjustments as new jobs arrive under varying production conditions. Full rescheduling provides opportunities to improve production performance, but may change the processing start times and relative order of existing operations, reduce schedule stability, and increase the burden of shop-floor adjustments. Conversely, maintaining the existing schedule preserves operational continuity but may delay urgent jobs and limit performance improvements. This study proposes a hierarchical reinforcement learning framework that balances production performance and schedule stability. Based on the current scheduling state, the upper-level policy selects one of four actions: holding, full rescheduling, tail appending, or constrained insertion. Holding keeps pending jobs in the buffer, whereas each release action invokes the corresponding lower-level scheduling strategy. The framework integrates job release timing with the choice of scheduling adjustment mode. Makespan, total tardiness, and cumulative stability cost are used to evaluate the balance between production performance and schedule stability.'
keywords='Keywords: dynamic flexible job shop scheduling; hierarchical reinforcement learning; schedule stability; rescheduling'

def transform(t):
    for a,b in pairs:t=t.replace(a,b)
    if re.search('[\u4e00-\u9fff]',t):
        t=t.replace('Buffer','緩衝區').replace('緩衝區（緩衝區）','緩衝區（Buffer）')
    return t

app=win32com.client.GetActiveObject('Word.Application')
path=root/'CIIE 2026_Full Paper_李信翰.docx'
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_term_unification_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
app.UndoRecord.StartCustomRecord('Unify manuscript terminology')
try:
    # Replace only text spans; retain equations, paragraph formatting and fields.
    for old,new in pairs:
        stop=next(q.Range.Start for q in doc.Paragraphs if q.Range.Text.strip()=='參考文獻')
        r=doc.Range(0,stop)
        r.Find.Execute(FindText=old,MatchCase=True,MatchWholeWord=False,Wrap=0,ReplaceWith=new,Replace=2)
    for p in reversed(list(doc.Paragraphs)):
        if re.search('[\u4e00-\u9fff]',p.Range.Text) and 'Buffer' in p.Range.Text:
            if '緩衝區（Buffer）' in p.Range.Text: continue
            r=p.Range.Duplicate
            r.Find.Execute(FindText='Buffer',MatchCase=True,Wrap=0,ReplaceWith='緩衝區',Replace=2)
    for p in list(doc.Paragraphs):
        t=p.Range.Text.strip()
        if t.startswith('A Large Language Model-Driven'):p.Range.Text=title+'\r'
        elif t.startswith('Flexible Job Shop Scheduling (FJSP) extends'):p.Range.Text=abstract+'\r'
    ps=list(doc.Paragraphs)
    idx=next(i for i,p in enumerate(ps) if p.Range.Text.strip().startswith('Keywords: Smart Manufacturing'))
    start=ps[idx].Range.Start
    end=ps[idx+2].Range.End if ps[idx+2].Range.Text.strip()=='Model' else ps[idx].Range.End
    doc.Range(start,end).Text=keywords+'\r'
    doc.Repaginate();doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/terms_unified.pdf'),17)
    print('Saved Word; English author spelling still requires confirmation.')
finally:app.UndoRecord.EndCustomRecord()

# Mechanical terminology synchronization; retained authoring sources.
for path in (root/'chapters-25').glob('*.md'):
    if path.name=='99-english-abstract.md':
        path.write_text('## '+title+'\n\n### ABSTRACT\n\n'+abstract+'\n\n'+keywords+'\n',encoding='utf-8')
    else:
        raw=path.read_text(encoding='utf-8')
        path.write_text('\n'.join(transform(line) for line in raw.split('\n')),encoding='utf-8')
