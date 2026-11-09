from pathlib import Path
from datetime import datetime
import shutil,win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_insertion_text_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
p=next(p for p in doc.Paragraphs if p.Range.Text.startswith('受限插入分別依'))
pairs=[('逐步搜尋新工序的可行機台與插入位置。候選若造成前置關係與機台順序構成循環，或須移動鎖定工序，即予以排除；其餘候選按拓樸順序解碼，並以安全尾端追加補齊尚未插入的工序，再依','評估新工序於可行機台上的插入位置。各候選位置依'),('評分。每步取最低分的候選','評分，每步選取最低分的位置')]
app.UndoRecord.StartCustomRecord('Revise constrained insertion description')
try:
    for old,new in pairs:
        r=p.Range.Duplicate
        r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
        assert r.Find.Execute(old,True,False,False,False,False,True,0,False,new,2),old
    p=next(p for p in doc.Paragraphs if p.Range.Text.startswith('受限插入分別依'))
    assert '拓樸' not in p.Range.Text and '循環' not in p.Range.Text
    doc.Save()
    print('Saved; removed unverified details and preserved scoring equation.')
finally:app.UndoRecord.EndCustomRecord()
