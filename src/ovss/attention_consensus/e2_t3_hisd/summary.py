"""Separate every dataset, smoke limit, PAMR setting and threshold."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

root=Path(sys.argv[1])
out=root/'summary'
out.mkdir(parents=True,exist_ok=True)
values=defaultdict(dict)
for p in sorted(root.glob('seed_*/*/selection.json')):
    meta=json.loads(p.read_text())
    seed=meta['seed_index']
    name=meta['mode']
    values[name,'hisd'][seed]=meta['mean']
    d=p.parent/f'seed_{seed}'
    for f in d.glob('*_dense*.json'):
        r=json.loads(f.read_text())
        if r['native_maps']!=3*len(meta['views']):
            raise ValueError(f)
        values[name,f.stem][seed]=r['mIoU']
    if (d/'alignment.json').exists():
        rows=json.loads((d/'alignment.json').read_text())['results']
        if len(rows)!=3*len(meta['views']):
            raise ValueError(d)
        for key in rows[0]:
            if key in ('foscttm','mean_rank') or 'R@' in key:
                values[name,key][seed]=st.mean(r[key] for r in rows)
if not values:
    raise SystemExit('No selections found')
with (out/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['mode','metric','n','mean','sample_std',*[f'seed{i}' for i in range(5)]])
    for (name,key),v in sorted(values.items()):
        x=list(v.values())
        w.writerow([name,key,len(x),st.mean(x),st.stdev(x) if len(x)>1 else '',*[v.get(i,'') for i in range(5)]])
print(out/'comparison.csv')
