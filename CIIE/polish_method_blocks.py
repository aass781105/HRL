from pathlib import Path
import win32com.client
root=Path(__file__).resolve().parent
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if d.Name=='CIIE 2026_Full Paper_李信翰.docx')
table=doc.Tables.Item(1)
table.Borders.Item(-7).LineStyle=0
table.Borders.Item(-8).LineStyle=0
for cell in table.Range.Cells:
    cell.Borders.Item(-7).LineStyle=0
    cell.Borders.Item(-8).LineStyle=0
table.Range.ParagraphFormat.KeepWithNext=-1
table.Rows.Item(table.Rows.Count).Range.ParagraphFormat.KeepWithNext=0
paragraphs=list(doc.Paragraphs)
for i,p in enumerate(paragraphs):
    if p.Range.Text.startswith(('Algorithm 1.','Algorithm 2.')):
        for q in paragraphs[i:]:
            if not q.Range.Text.strip(): break
            q.Format.KeepWithNext=-1
            if q.Format.Borders.Item(-3).LineStyle != 0:
                q.Format.KeepWithNext=0
                break
doc.Repaginate()
doc.Save()
doc.ExportAsFixedFormat(str(root/'method_insert_qa/method_insert.pdf'),17)
print('Saved polished layout; pages',doc.ComputeStatistics(2))
