"""Group native metrics by encoder, plus mode-specific and seed-matched OVSS summaries."""
import argparse
import json
import statistics as st
from pathlib import Path

METRICS=('foscttm','mean_rank','i2t_R@1','i2t_R@5','i2t_R@10','t2i_R@1','t2i_R@5','t2i_R@10')
DATASETS=('voc20','context59','coco_stuff171','cityscapes','ade150','voc21','context60')


def stats(values):
    return dict(mean=st.mean(values),sample_std=st.stdev(values) if len(values)>1 else None,n=len(values))


def read(p): return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--baseline-root',type=Path,required=True); p.add_argument('--seeds',nargs='+',type=int,default=[0]); a=p.parse_args()
    alignment={}; ovss={}; group_means={}; missing=[]
    for arm,root,count in [('v2',a.baseline_root,36),('v3',a.output_root/'v3',36),('joint',a.output_root/'joint',72)]:
        by_seed={}
        for seed in a.seeds:
            f=root/f'seed_{seed}/alignment.json'
            if not f.exists(): missing.append(str(f)); continue
            rows=read(f)['results']
            if len(rows)!=count or len({(r['vision'],r['text']) for r in rows})!=count: raise ValueError(f'Unexpected native maps: {f}')
            groups={'all':rows}
            for v in sorted({r['vision'].split('_')[0] for r in rows}):
                groups[v]=[r for r in rows if r['vision'].startswith(v+'_')]
                for t in sorted({r['text'] for r in groups[v]}): groups[v+'__'+t]=[r for r in groups[v] if r['text']==t]
            by_seed[str(seed)]={g:{m:st.mean(r[m] for r in rs) for m in METRICS} for g,rs in groups.items()}
        if by_seed:
            first=next(iter(by_seed.values()))
            alignment[arm]=dict(per_seed=by_seed,summary={g:{m:stats([v[g][m] for v in by_seed.values()]) for m in METRICS} for g in first})
    for mode,root in [('v2',a.baseline_root)]+[(x,a.output_root/'eval'/x) for x in ('joint','joint_v2','joint_v3','v3','ensemble')]:
        per_file={}
        for seed in a.seeds:
            for f in sorted((root/f'seed_{seed}').glob('*_dense*.json')):
                if '_smoke_' in f.stem: continue
                r=read(f)
                if mode!='v2' and r.get('mode')!=mode: raise ValueError(f'Unexpected mode in {f}')
                per_file.setdefault(f.stem,{})[str(seed)]=r['mIoU']
        if per_file: ovss[mode]={k:dict(per_seed=v,**stats(list(v.values()))) for k,v in per_file.items()}
        for suffix in ('dense','dense_pamr'):
            for g,ds in [('mean5_no_bg',DATASETS[:5]),('mean2_with_bg',DATASETS[5:]),('mean7',DATASETS)]:
                v={}
                for seed in map(str,a.seeds):
                    vals=[per_file.get(f'{d}_{suffix}',{}).get(seed) for d in ds]
                    if all(x is not None for x in vals): v[seed]=st.mean(vals)
                if v: group_means.setdefault(mode,{})[g+'_'+suffix]=dict(per_seed=v,**stats(list(v.values())))
    deltas={}
    for x,y in [('joint_v2','v2'),('joint_v3','v3'),('joint','ensemble'),('joint','v2')]:
        for k in ovss.get(x,{}).keys() & ovss.get(y,{}).keys():
            v,w=ovss[x][k]['per_seed'],ovss[y][k]['per_seed']
            dif={s:v[s]-w[s] for s in v.keys() & w.keys()}
            if dif: deltas.setdefault(x+'_minus_'+y,{})[k]=dict(per_seed=dif,**stats(list(dif.values())))
    result=dict(requested_seeds=a.seeds,alignment_aggregation='mean of native-map metrics, not fused scores',alignment=alignment,
                ovss=ovss,ovss_group_means=group_means,paired_seed_mIoU_deltas=deltas,missing_alignment_paths=missing)
    out=a.output_root/'summary.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); print(out)

if __name__=='__main__': main()
