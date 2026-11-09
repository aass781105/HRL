import win32com.client
app=win32com.client.GetActiveObject('Word.Application')
for d in app.Documents:
    print('DOC', d.FullName, 'saved', d.Saved)
    if d.Name=='CIIE 2026_Full Paper_李信翰.docx':
        for p in d.Paragraphs:
            t=p.Range.Text.strip()
            if '演算法' in t or '兩者對原排程' in t:
                print('ANCHOR',repr(t),p.Range.Start,p.Range.Font.Name,p.Range.Font.Size,'cols',p.Range.Sections.Item(1).PageSetup.TextColumns.Count)
        print('pages',d.ComputeStatistics(2),'tables',d.Tables.Count)
