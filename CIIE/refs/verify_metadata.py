import urllib.request, urllib.parse, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
dois={'An2023':'10.1109/TCYB.2022.3151855','Burke2013':'10.1057/jors.2013.71','Chang2022':'10.3390/pr10040760','Dietterich2000':'10.1613/jair.639','Gao2006':'10.1145/1143997.1144181','Lei2024':'10.1109/TII.2023.3272661','Song2022':'10.1109/TII.2022.3189725','Sutton1999':'10.1016/S0004-3702(99)00052-1','Vieira2003':'10.1023/A:1022235519958'}
def get(item):
 k,doi=item
 try:
  u='https://api.crossref.org/works/'+urllib.parse.quote(doi,safe='')
  with urllib.request.urlopen(u,timeout=30) as r: m=json.load(r)['message']
  return k,{x:m.get(x) for x in ['DOI','title','author','container-title','volume','issue','page','published','published-print','published-online','URL']}
 except Exception as e:return k,{'error':str(e)}
with ThreadPoolExecutor(max_workers=4) as ex: rows=dict(ex.map(get,dois.items()))
Path('refs/verified-metadata.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
for k,v in rows.items():print(k,v.get('title'),v.get('volume'),v.get('issue'),v.get('page'),v.get('published'),v.get('error'))
