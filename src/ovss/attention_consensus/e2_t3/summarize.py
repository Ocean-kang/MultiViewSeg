"""Aggregate the 36 native-map alignment metrics, then aggregate across seeds."""
import argparse
import json
import statistics as st
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0])
    a=p.parse_args()
    seed_results={}
    seg={}
    for seed in a.seeds:
        d=a.output_root/f'seed_{seed}'
        path=d/'alignment.json'
        if path.exists():
            rows=json.loads(path.read_text())['results']
            if len(rows)!=36 or len({(r['vision'],r['text']) for r in rows})!=36:
                raise ValueError(f'Expected 36 distinct mappings in {path}')
            groups={'all':rows}
            for t in sorted({r['text'] for r in rows}): groups[t]=[r for r in rows if r['text']==t]
            metrics=['foscttm','mean_rank','i2t_R@1','i2t_R@5','i2t_R@10','t2i_R@1','t2i_R@5','t2i_R@10']
            seed_results[str(seed)]={name:{m:st.mean(r[m] for r in subset) for m in metrics} for name,subset in groups.items()}
        for f in sorted(d.glob('*_dense*.json')):
            if '_smoke_' in f.stem:
                continue
            seg.setdefault(f.stem,{})[str(seed)]=json.loads(f.read_text())['mIoU']
    def stats(vals):
        return dict(mean=st.mean(vals),sample_std=st.stdev(vals) if len(vals)>1 else None,n=len(vals))
    overall={}
    if seed_results:
        first=next(iter(seed_results.values()))
        overall={g:{m:stats([r[g][m] for r in seed_results.values()]) for m in first[g]} for g in first}
    result=dict(alignment_aggregation='arithmetic mean of native-map metrics (not fused similarity)',
                alignment_seeds=seed_results,alignment_summary=overall,
                ovss_per_seed=seg,ovss_summary={k:stats(list(v.values())) for k,v in seg.items()},requested_seeds=a.seeds)
    groups={'mean5_no_bg':['voc20','context59','coco_stuff171','cityscapes','ade150'],
            'mean2_with_bg':['voc21','context60']}
    groups['mean7']=groups['mean5_no_bg']+groups['mean2_with_bg']
    group_means={}
    for arm in ('dense','dense_pamr'):
        for group, datasets in groups.items():
            values={}
            for seed in map(str,a.seeds):
                rows=[seg.get(f'{ds}_{arm}',{}).get(seed) for ds in datasets]
                if all(v is not None for v in rows): values[seed]=st.mean(rows)
            if values: group_means[f'{group}_{arm}']=dict(per_seed=values,**stats(list(values.values())))
    delta={}
    for ds in groups['mean7']:
        base=seg.get(f'{ds}_dense',{}); refined=seg.get(f'{ds}_dense_pamr',{})
        values={s:refined[s]-base[s] for s in sorted(base.keys() & refined.keys())}
        if values: delta[ds]=dict(per_seed=values,**stats(list(values.values())))
    result.update(ovss_group_means=group_means,ovss_pamr_delta=delta)
    out=a.output_root/'summary.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); print(out)

if __name__=='__main__': main()
