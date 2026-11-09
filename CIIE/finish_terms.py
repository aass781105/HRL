import ast
from pathlib import Path
import win32com.client
root=Path(__file__).resolve().parent
tree=ast.parse((root/'unify_paper_terms.py').read_text(encoding='utf-8'))
pairs=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pairs' for t in n.targets))
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if d.Name=='CIIE 2026_Full Paper_李信翰.docx')
stop=next(p.Range.Start for p in doc.Paragraphs if p.Range.Text.strip()=='參考文獻')
for old,new in pairs:
    r=doc.Range(0,stop)
    f=r.Find
    f.ClearFormatting();f.Replacement.ClearFormatting()
    f.Execute(old,True,False,False,False,False,True,0,False,new,2)
    stop=next(p.Range.Start for p in doc.Paragraphs if p.Range.Text.strip()=='參考文獻')
for p in reversed(list(doc.Paragraphs)):
    if p.Range.Start>=stop:continue
    t=p.Range.Text
    if 'Buffer' in t and any('\u4e00'<=c<='\u9fff' for c in t):
        if '緩衝區（Buffer）' in t:continue
        r=p.Range.Duplicate
        r.Find.ClearFormatting();r.Find.Replacement.ClearFormatting()
        r.Find.Execute('Buffer',True,False,False,False,False,True,0,False,'緩衝區',2)
doc.Save()
print([(t,doc.Content.Text.count(t)) for t in ['高層','開始時間','開工時間','機台負荷']])
doc.ExportAsFixedFormat(str(root/'method_insert_qa/terms_unified.pdf'),17)
