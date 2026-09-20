"""Combine read/verified source packets; never count multiple versions as papers."""
from pathlib import Path
import ast, json, re

root=Path(__file__).resolve().parent.parent
tree=ast.parse((root/'build_manuscript.py').read_text(encoding='utf-8'))
constants={}
for n in tree.body:
    if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['KEYS','REFS']:
        constants[n.targets[0].id]=ast.literal_eval(n.value)
metadata=json.loads((root/'refs/verified-metadata.json').read_text(encoding='utf-8'))
retrieval=json.loads((root/'refs/fulltext/retrieval.json').read_text(encoding='utf-8'))
urls={r['id']:r['url'] for r in retrieval}
urls.update({'An2023':'https://www.researchgate.net/publication/359238776_Multiobjective_Flexible_Job-Shop_Rescheduling_With_New_Job_Insertion_and_Machine_Preventive_Maintenance','Lei2024':'https://www.scribd.com/document/751477259/Large-Scale-Dynamic-Scheduling-for-Flexible-Job-Shop-With-Random-Arrivals-of-New','Chang2022':'https://mdpi-res.com/d_attachment/processes/processes-10-00760/article_deploy/processes-10-00760-v2.pdf'})
base=[]
for k,r in zip(constants['KEYS'],constants['REFS']):
    m=metadata.get(k,{})
    base.append({'key':k,'reference':r,'doi':m.get('DOI'),'source_group':'base','sort_author':r.split(',')[0],'read_record':'refs/evidence-map.md','original_url':urls[k]})
rows=base.copy()
for group in ['classical','learning','dynamic']:
    packet=json.loads((root/'refs/expanded'/f'{group}.json').read_text(encoding='utf-8'))
    if isinstance(packet,dict):packet=packet.get('papers',packet.get('sources'))
    assert len(packet)==5,(group,len(packet))
    for r in packet:
        assert all(r.get(x) for x in ['key','reference','original_url','read_sections','claims']),r
        r['source_group']=group
        r.setdefault('sort_author',r['authors'][0].rsplit(' ',1)[-1])
        r['read_record']=f'refs/expanded/{group}-reading.md'
        # CIIE asks for author names; preserve published full given names.
        names=[]
        for author in r['authors']:
            given,family=author.rsplit(' ',1)
            names.append(f'{family}, {given}')
        authors=', '.join(names[:-1])+', and '+names[-1] if len(names)>1 else names[0]
        venue=r['venue']
        if r.get('volume'):venue+=', '+str(r['volume'])
        if r.get('issue'):venue+='('+str(r['issue'])+')'
        if r.get('pages'):venue+=', '+str(r['pages'])
        source_links=re.findall(r'https?://\S+',r['reference'])
        if source_links:r['bibliographic_url']=source_links[-1].rstrip('.')
        link=' doi:'+r['doi'].removeprefix('https://doi.org/')+'.' if r.get('doi') else ''
        r['reference']=f'{authors} ({r["year"]}). “{r["title"]}.” {venue}.'+link
    rows+=packet
assert len(rows)==25
assert len({r['key'] for r in rows})==25
dois=[r['doi'].lower().removeprefix('https://doi.org/') for r in rows if r.get('doi')]
assert len(dois)==len(set(dois)), 'Duplicate DOI / multiple versions counted as papers'
rows.sort(key=lambda r:(r['sort_author'].casefold(),r.get('year',int(re.search(r'\d{4}',r['key'])[0]))))
for i,r in enumerate(rows):r['number']=i+1
(root/'refs/bibliography-25.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
for r in rows:print(f"{r['number']:2d} {r['key']:24s} {r['reference'][:110]}")
