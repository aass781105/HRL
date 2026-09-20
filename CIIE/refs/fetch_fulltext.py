from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request, json

sources={
'Schulman2017':'https://arxiv.org/pdf/1707.06347',
'Vieira2003':'https://isr.umd.edu/Labs/CIM/projects/jos-rescheduling.pdf',
'Ouelhadj2009':'https://researchportal.port.ac.uk/files/96149/JOS.pdf',
'Sutton1999':'https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf',
'Burke2013':'https://people.cs.nott.ac.uk/pszrq/files/HHSurveyJORS2013.pdf',
'Gao2006':'https://www.cs.york.ac.uk/rts/docs/GECCO_2006/docs/p1157.pdf',
'Song2022':'https://datadriving.github.io/pdf/2022-TII-songwen.pdf',
'Dietterich2000':'https://aima.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/dietterich-2000.pdf',
}
out=Path(__file__).parent/'fulltext';out.mkdir(exist_ok=True)
def fetch(item):
 key,url=item
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(req,timeout=35) as r: data=r.read()
  if not data.startswith(b'%PDF'): return {'id':key,'url':url,'status':'not PDF'}
  (out/(key+'.pdf')).write_bytes(data)
  return {'id':key,'url':url,'status':'downloaded','bytes':len(data)}
 except Exception as e: return {'id':key,'url':url,'status':str(e)}
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=4) as ex: rows=list(ex.map(fetch,sources.items()))
 (out/'retrieval.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 for row in rows: print(row)
