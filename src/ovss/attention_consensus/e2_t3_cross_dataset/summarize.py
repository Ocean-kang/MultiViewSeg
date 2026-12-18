"""Use the original E2-T3 aggregation; compare matched seeds across the three arms."""
import argparse
import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path
from ..common import write_json, read_json
from .protocol import ARMS, BENCHMARKS
from .evaluate import verify_run, verify_result


def stats(values):
    xs=list(values.values())
    return {'per_seed':values,'mean':st.mean(xs) if xs else None,'sample_std':st.stdev(xs) if len(xs)>1 else None,'n':len(xs)}


def delta(a,b):
    return stats({s:a[s]-b[s] for s in sorted(a.keys() & b.keys(),key=int)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[0]); a=p.parse_args()
    runs={}; summaries={}; missing=[]
    signature=None; plan_id=None
    for arm in ARMS:
        good=[]
        for s in a.seeds:
            d=a.output_root/arm/f'seed_{s}'
            if not (d/'run.json').is_file(): missing.append(f'{arm}/seed_{s}/run.json'); continue
            report,_,r=verify_run(a.work,arm,a.output_root,s)
            sig={k:r[k] for k in ('plan_id','samples_per_modality','latent_dim','weighting','wp','vision_views','text_views','upstream_sha256')}
            if signature is None: signature=sig; plan_id=report['plan_id']
            if sig!=signature: raise ValueError('Cannot compare runs with different cohorts or hyperparameters')
            runs.setdefault(arm,{})[str(s)]=r
            good.append(str(s))
            if not (d/'alignment.json').exists(): missing.append(f'{arm}/seed_{s}/alignment.json')
            else:
                verify_result(d,'alignment',r,report)
                raw=read_json(d/'alignment.json')
                if raw.get('validation_only') is not True or raw.get('image_index_sha256')!=report['val']['index_sha256'] or raw.get('seed')!=r['seed']:
                    raise ValueError(f'Wrong held-out alignment: {d}')
            for ds in BENCHMARKS:
                f=d/f'{ds}_dense.json'
                if not f.is_file(): missing.append(str(f)); continue
                verify_result(d,f'{ds}_dense',r,report)
                result=read_json(f)
                if result.get('PAMR')!='disabled' or result.get('background_threshold') is not None or result.get('num_images')!=report['ovss_eval'][ds]['num_images']:
                    raise ValueError(f'Not a complete primary benchmark: {f}')
        if good:
            subprocess.run([sys.executable,'-m','ovss.attention_consensus.e2_t3.summarize','--output-root',str(a.output_root/arm),'--seeds',*good],check=True)
            summaries[arm]=read_json(a.output_root/arm/'summary.json')
    def vals(arm,ds): return summaries.get(arm,{}).get('ovss_per_seed',{}).get(f'{ds}_dense',{})
    seg={}
    for ds in BENCHMARKS:
        seg[ds]={arm:stats(vals(arm,ds)) for arm in ARMS}
        for arm in ARMS[1:]: seg[ds][f'{arm}_minus_disjoint']=delta(vals(arm,ds),vals('disjoint',ds))
    metrics=('foscttm','mean_rank','i2t_R@1','i2t_R@5','i2t_R@10','t2i_R@1','t2i_R@5','t2i_R@10')
    alignment={}
    for metric in metrics:
        def values(arm): return {s:r['all'][metric] for s,r in summaries.get(arm,{}).get('alignment_seeds',{}).items()}
        alignment[metric]={arm:stats(values(arm)) for arm in ARMS}
        for arm in ARMS[1:]: alignment[metric][f'{arm}_minus_disjoint']=delta(values(arm),values('disjoint'))
    # Per-seed rows for comparing global alignment vs dense transfer without pretending correlation implies causation.
    joined=[]
    for arm in ARMS:
        for seed in a.seeds:
            s=str(seed); global_scores=summaries.get(arm,{}).get('alignment_seeds',{}).get(s,{}).get('all',{})
            row={'arm':arm,'seed_index':seed,**{m:global_scores.get(m) for m in metrics}}
            row.update({ds:vals(arm,ds).get(s) for ds in BENCHMARKS})
            if any(row[k] is not None for k in (*metrics,*BENCHMARKS)): joined.append(row)
    a.output_root.mkdir(parents=True,exist_ok=True)
    write_json(a.output_root/'comparison.json',{'plan_id':plan_id,'requested_seeds':a.seeds,'run_signature':signature,
              'missing':missing,'ovss_mIoU_percentage_points':seg,'alignment_native_map_mean':alignment,
              'per_seed_global_dense':joined,'notes':['Sample standard deviation; null for n=1.',
              'Deltas only use common seeds; no missing result is treated as zero.',
              'Alignment averages 36 native-map metrics; it is not a fused retrieval result.']})
    with (a.output_root/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['dataset','arm_or_delta','mean','sample_std','n'])
        for ds,groups in seg.items():
            for key,r in groups.items(): w.writerow([ds,key,r['mean'],r['sample_std'],r['n']])
    with (a.output_root/'global_dense_per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['arm','seed_index',*metrics,*BENCHMARKS]); w.writeheader(); w.writerows(joined)
    print(f'Summary: {a.output_root}/comparison.json; missing={len(missing)}')

if __name__=='__main__': main()
