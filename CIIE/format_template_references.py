from pathlib import Path
from datetime import datetime
import re,json,shutil
import win32com.client
root=Path(__file__).resolve().parent
path=root/'CIIE 2026_Full Paper_李信翰.docx'
records=json.loads((root/'refs/bibliography-25.json').read_text(encoding='utf-8'))
entries=[]
for item in records:
    raw=item['reference']
    m=re.match(r'(.+?) \((\d{4})\)\. “(.+?)” (.+)',raw)
    assert m,raw
    authors,year,title,rest=m.groups()
    title=title.rstrip('.')
    rest=re.split(r'\. doi:|\. https://',rest)[0].rstrip('.')
    # Preserve arXiv identifiers but omit optional DOI links, as in the template.
    if item['number']==14:
        venue='arXiv'
        rest='arXiv:1707.06347v2'
    else:
        venue=rest.split(',')[0]
    text=f"{item['number']}. {authors}, “{title},” {rest} ({year})."
    start=text.index(rest)
    italic=(start,start+len(venue))
    volume=re.match(r'[^,]+, (\d+)(?=\(|,)',rest)
    bold=None if not volume else (start+volume.start(1),start+volume.end(1))
    entries.append((text,italic,bold))
assert len(entries)==25
app=win32com.client.GetActiveObject('Word.Application')
doc=next(d for d in app.Documents if str(d.FullName).lower()==str(path).lower())
shutil.copy2(path,path.with_name(path.stem+'_before_reference_format_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.docx'))
heading=next(p for p in doc.Paragraphs if p.Range.Text.strip()=='參考文獻')
next_heading=next(p for p in doc.Paragraphs if p.Range.Start>heading.Range.End and p.Range.Text.strip().lower().startswith('a large language model-driven'))
start,end=heading.Range.End,next_heading.Range.Start
app.UndoRecord.StartCustomRecord('Apply conference reference format')
try:
    text='\r'.join(e[0] for e in entries)+'\r\r'
    doc.Range(start,end).Text=text
    r=doc.Range(start,start+len(text))
    try: style=doc.Styles.Item('CIIE References')
    except Exception: style=doc.Styles.Add('CIIE References',1)
    style.AutomaticallyUpdate=False
    r.Style=style
    r.ListFormat.RemoveNumbers()
    r.Font.Name='Times New Roman'
    r.Font.NameFarEast='新細明體'
    r.Font.Size=10
    r.Font.Bold=0
    r.Font.Italic=0
    r.Font.Subscript=0
    r.Font.Superscript=0
    pf=r.ParagraphFormat
    pf.CharacterUnitLeftIndent=0
    pf.CharacterUnitFirstLineIndent=0
    pf.LeftIndent=21
    pf.FirstLineIndent=-21
    pf.RightIndent=0
    pf.Alignment=3
    pf.SpaceBefore=0
    pf.SpaceAfter=4
    pf.LineSpacingRule=0
    pf.DisableLineHeightGrid=-1
    pf.KeepTogether=-1
    pf.KeepWithNext=0
    pf.PageBreakBefore=0
    pf.Borders.Enable=False
    offset=start
    for line,italic,bold in entries:
        doc.Range(offset+italic[0],offset+italic[1]).Font.Italic=-1
        if bold: doc.Range(offset+bold[0],offset+bold[1]).Font.Bold=-1
        offset+=len(line)+1
    doc.Repaginate()
    doc.Save()
    doc.ExportAsFixedFormat(str(root/'method_insert_qa/references_template.pdf'),17)
    print('Formatted 25 references; saved original Word; pages',doc.ComputeStatistics(2))
finally:
    app.UndoRecord.EndCustomRecord()
