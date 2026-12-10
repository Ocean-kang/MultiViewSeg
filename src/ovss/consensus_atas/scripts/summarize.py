"""Collect full benchmark JSONs; keep smoke and PAMR settings separate."""
import argparse
import csv
import json
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('outputs/consensus_atas')); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
rows=[]
for f in sorted(a.root.rglob('*_pamr*_max0.json')):
    d=json.loads(f.read_text()); s=d['spec']
    rows.append(dict(path=str(f), arm=d['arm'],control=d['control'],seed=f.parent.name,pooling=s['pooling'],preprocessing=s['preprocessing'],ca_sha256=s['ca_sha256'],dataset=d['dataset'],pamr=d['PAMR'],amp=d['amp'],num_images=d['num_images'],mIoU=d['mIoU'],pixel_accuracy=d['pixel_accuracy'],mean_accuracy=d['mean_accuracy']))
if not rows: raise SystemExit('No full benchmark results found (smoke results intentionally excluded)')
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(a.out)
