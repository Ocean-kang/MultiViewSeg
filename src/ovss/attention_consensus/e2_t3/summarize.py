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
        for f in d.glob('*_dense.json'):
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
    out=a.output_root/'summary.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); print(out)

if __name__=='__main__': main()
