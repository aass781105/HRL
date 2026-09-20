from pathlib import Path
import urllib.request, urllib.parse, json
from concurrent.futures import ThreadPoolExecutor

root=Path(__file__).resolve().parent.parent
rows=json.loads((root/'refs/bibliography-25.json').read_text(encoding='utf-8'))
def check(row):
    doi=row.get('doi')
    if not doi:return {'key':row['key'],'status':'no DOI; original publisher/arXiv metadata must be checked','reference':row['reference']}
    doi=doi.removeprefix('https://doi.org/')
    try:
        if doi.startswith('10.48550/'):
            url='https://api.datacite.org/dois/'+urllib.parse.quote(doi,safe='')
            with urllib.request.urlopen(url,timeout=35) as response:m=json.load(response)['data']['attributes']
        else:
            url='https://api.crossref.org/works/'+urllib.parse.quote(doi,safe='')
            with urllib.request.urlopen(url,timeout=35) as response:m=json.load(response)['message']
        return {'key':row['key'],'status':'retrieved','DOI':doi,'metadata':{k:m.get(k) for k in ['title','titles','author','creators','container-title','volume','issue','page','published','publicationYear','publisher','URL']}}
    except Exception as e:return {'key':row['key'],'status':'error','DOI':doi,'error':str(e)}
with ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(check,rows))
(root/'refs/verified-metadata-25.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for r in results:
    m=r.get('metadata',{})
    print(r['key'],r['status'],m.get('title',m.get('titles')),m.get('volume'),m.get('issue'),m.get('page'),m.get('published',m.get('publicationYear')))
