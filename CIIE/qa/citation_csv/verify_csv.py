import csv
import io
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
here = Path(__file__).resolve().parent
root = here.parents[1]
file = root / 'CIIE_25篇文獻分類與引用對照.csv'
sources = json.loads((here / 'citation_sources.json').read_text(encoding='utf-8'))
raw = file.read_bytes()
assert raw.startswith(b'\xef\xbb\xbf')
matrix = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
assert len(matrix) == 26
assert all(len(row) == 18 for row in matrix)
assert [int(r[0]) for r in matrix[1:]] == list(range(1,26))
assert len({r[1] for r in matrix[1:]}) == 25
for row, ref in zip(matrix[1:], sources['references']):
    n = row[0]
    assert row[1] in ref['reference']
    assert row[2] in ref['reference']
    for i, occurrence in enumerate(sources['citations'][n],1):
        assert f'({i}) {occurrence["location"]}' in row[11]
        assert f'({i}) {occurrence["text"]}' in row[12]
        assert f'[{n}]' in occurrence['text']
    assert all(row)
    assert '\ufffd' not in ''.join(row)
    assert all(not re.match(r'^[=+@]', cell) for cell in row)
print(json.dumps({'rows':len(matrix)-1,'columns':len(matrix[0]),'bytes':len(raw),
    'BOM':True,'exact_quote_checks':sum(len(v) for v in sources['citations'].values()),
    'max_cell_characters':max(len(c) for row in matrix for c in row)},ensure_ascii=False))
for i in [7,13,16,18,22,24]:
    row=matrix[i+1]
    print(row[0],row[1], '\n', row[11])
