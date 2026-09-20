import csv
import json
import re
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[2]
target = root / 'CIIE_25篇文獻分類與引用對照.csv'
snapshot = json.loads((Path(__file__).parent / 'centrality_verification.json').read_text(encoding='utf-8'))
with target.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.reader(f))
with Path(snapshot['backup']).open(encoding='utf-8-sig', newline='') as f:
    before = list(csv.reader(f))
assert len(rows) == 26
assert all(len(row) == 26 for row in rows)
assert [row[:18] for row in rows] == [row[:18] for row in before]
assert target.read_bytes().startswith(b'\xef\xbb\xbf')
assert '\ufffd' not in target.read_text(encoding='utf-8-sig')
for n, row in enumerate(rows[1:], 1):
    assert row[0] == str(n)
    assert 1 <= int(row[18]) <= 5
    found = re.findall(r'^\((\d+)\) ([1-5])/5', row[21], flags=re.M)
    count = snapshot['occurrenceCounts'][n - 1]
    assert [int(x[0]) for x in found] == list(range(1, count + 1)), n
    assert all(row[18:])
print(json.dumps({'rows':len(rows)-1,'columns':len(rows[0]),'original_18_columns_unchanged':True,'occurrences':sum(snapshot['occurrenceCounts']),'score_counts':dict(Counter(row[18] for row in rows[1:])),'utf8_bom':True},ensure_ascii=False))
