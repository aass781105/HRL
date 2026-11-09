from pathlib import Path
from datetime import datetime
import shutil,win32com.client
root=Path(__file__).resolve().parent
pairs=[
('以模擬起點為時間零點，兩項指標定義為：','以模擬起點為時間零點，最大完工時間與總遲交時間分別依式（1）與式（2）計算：'),
('並沿用下列加權目標作為整體評估依據：','並以式（5）的加權目標作為整體評估依據：'),
('每個工單到達事件觸發一次上層決策，且同一事件可包含一筆或多筆新工單。','本研究的事件驅動階層式排程架構如圖 1 所示。新工單到達後進入緩衝區，並觸發一次上層決策；同一到達事件可包含一筆或多筆工單。'),
('釋放時，系統根據當前排程快照，','沿圖 1 的釋放分支，系統根據當前排程狀態，'),
('下層策略求得可行排程後，將結果併回現行排程；環境再依更新後的排程執行，直到下一到達事件重新形成決策狀態。','所選下層策略求得可行排程後，將靜態子問題的結果併回動態排程。更新後的排程持續執行，並於下一到達事件再次形成上層決策狀態，構成圖中的排程更新與事件循環。'),
('穩定性獎勵使用第 3.1 節的單次成本','穩定性獎勵採用式（3）定義的單次穩定性成本'),
('相鄰檢查點的遲交獎勵為：','相鄰檢查點的遲交獎勵依式（6）計算：'),
('工單的寬裕時間定義為：','工單的寬裕時間依式（9）定義：'),
('上層 PPO 以裁剪目標更新策略。','上層 PPO 以式（11）的裁剪目標更新策略。'),
('下層 PPO 模型完成預訓練並固定參數後，上層 PPO 的訓練流程如演算法 1 所示。','下層 PPO 模型完成預訓練並固定參數後，上層依演算法 1 收集事件決策軌跡，並以所獲獎勵更新策略。'),
('下層 PPO 模型的訓練流程如演算法 2 所示，訓練完成後分別套用於完整重排與尾端追加的排程範圍。','演算法 2 彙整下層 PPO 的排程軌跡收集、策略更新與驗證選模流程；訓練完成的模型分別套用於完整重排與尾端追加的排程範圍。')]
path=root/'CIIE 2026_Full Paper_李信翰.docx'
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_method_links_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
app.UndoRecord.StartCustomRecord('Integrate figure algorithm and equation references')
try:
    for old,new in pairs:
        r=doc.Content
        r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
        assert r.Find.Execute(old,True,False,False,False,False,True,0,False,new,2),old
    # Restrict this generic phrase to the stability-cost definition paragraph.
    p=next(p for p in doc.Paragraphs if p.Range.Text.startswith('排程穩定性衡量每次'))
    r=p.Range.Duplicate
    r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
    assert r.Find.Execute('，定義為：',True,False,False,False,False,True,0,False,'，分別定義於式（3）與式（4）：',2)
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/method_links.pdf'),17)
    print('Saved figure, algorithm and equation references.')
finally:app.UndoRecord.EndCustomRecord()
md=root/'chapters-25/03-method.md'
text=md.read_text(encoding='utf-8')
for old,new in pairs:
    assert old in text,old
    text=text.replace(old,new)
text=text.replace('$\\mathrm{SC}_{\\mathrm{sum}}$，定義為：','$\\mathrm{SC}_{\\mathrm{sum}}$，分別定義於式（3）與式（4）：')
md.write_text(text,encoding='utf-8')
