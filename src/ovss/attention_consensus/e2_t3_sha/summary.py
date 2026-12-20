import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
groups = {}
for f in sorted(root.glob('A[0-3]/seed_*/*_dense.json')):
    r = json.loads(f.read_text())
    key = (f.stem[:-6], f.parent.name)
    groups.setdefault(key, {})[r['arm']] = r['mIoU']
if not groups:
    sys.exit("No full evaluations. Smoke runs are excluded.")
with (root/'summary.csv').open('w', newline='') as out:
    w = csv.writer(out)
    w.writerow(['dataset','seed','A0','A1','A2','A3','A1-A0','A2-A0','A3-A2','A3-A1','interaction'])
    paired = {}
    for (ds, seed), scores in sorted(groups.items()):
        row = [scores.get(a) for a in ('A0','A1','A2','A3')]
        if None not in row:
            a,b,c,d = row
            row += [b-a,c-a,d-c,d-b,d-c-b+a]
            paired.setdefault(ds, []).append(row)
        else:
            row += [None]*5
        w.writerow([ds,seed,*row])
    for ds, rows in paired.items():
        for fn in ([mean,stdev] if len(rows)>1 else [mean]):
            w.writerow([ds,fn.__name__+f'_n{len(rows)}',*map(fn,zip(*rows))])
print(root/'summary.csv')
