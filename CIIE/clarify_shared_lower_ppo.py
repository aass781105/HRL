from pathlib import Path
from datetime import datetime
import shutil,win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
md=(root/'chapters-25/03-method.md').read_text(encoding='utf-8')
intro=next(p for p in md.split('\n\n') if p.startswith('本研究的下層 PPO 模型主要參考'))
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_shared_ppo_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
app.UndoRecord.StartCustomRecord('Clarify shared lower PPO and differences from Wang')
try:
    p=next(p for p in doc.Paragraphs if p.Range.Text.startswith('完整重排以'))
    text=p.Range.Text
    old=text[text.index('完整重排與尾端追加兩個學習型策略'):text.index('排程建構時')]
    r=p.Range.Duplicate
    r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
    assert r.Find.Execute(old,True,False,False,False,False,True,0,False,'',2)
    p=next(p for p in doc.Paragraphs if p.Range.Text.startswith('完整重排以'))
    s=p.Range.Start
    doc.Range(s,s).InsertBefore(intro+'\r')
    replacements=[
      ('兩個學習型下層策略完成預訓練並固定參數後','下層 PPO 模型完成預訓練並固定參數後'),
      ('Input: Training scenarios; pretrained, frozen policies for full rescheduling and tail appending; rule-based constrained insertion method','Input: Training scenarios; one pretrained, frozen PPO policy shared by full rescheduling and tail appending; rule-based constrained insertion method'),
      ('完整重排的 PPO 策略以隨機產生','下層 PPO 模型以隨機產生'),
      ('完整重排的下層 PPO 訓練流程如演算法 2 所示。','下層 PPO 模型的訓練流程如演算法 2 所示，訓練完成後分別套用於完整重排與尾端追加的排程範圍。'),
      ('Algorithm 2. Lower-Level PPO Training for Full Rescheduling','Algorithm 2. Training the Shared Lower-Level PPO Model'),
      ('Output: Best validated lower-level policy for full rescheduling','Output: Best validated PPO policy shared by full rescheduling and tail appending')]
    for old,new in replacements:
        r=doc.Content
        r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
        assert r.Find.Execute(old,True,False,False,False,False,True,0,False,new,2),old
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/shared_lower_ppo.pdf'),17)
    print('Saved shared PPO clarification and reference differences.')
finally: app.UndoRecord.EndCustomRecord()
