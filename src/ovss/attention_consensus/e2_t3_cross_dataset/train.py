"""E2-T3 training adapter for native unpaired storage, with no second split."""
import argparse
import time
import subprocess
from pathlib import Path
from dataclasses import asdict
import torch
from consensusalign.core import ConsensusAlign, WPConfig
from consensusalign.data import fitting_data, seed_at
from ..common import atomic_torch_save, write_json, read_json, sha256_file
from .prepare_data import validate_unpaired
from .protocol import digest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path); p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed-index',type=int,choices=range(5),default=0)
    # Exact E2-T3 run.sh settings, not a tuned variant.
    p.add_argument('--latent-dim',type=int,default=768)
    p.add_argument('--weighting',choices=['uniform','agreement'],default='uniform')
    p.add_argument('--clusters',type=int,default=30); p.add_argument('--restarts',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=10000); p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--workers',type=int,default=4); p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(argv)
    m,report,feature_hashes=validate_unpaired(a.manifest)
    wp=WPConfig(num_clusters=a.clusters,num_restarts=a.restarts,batch_size=a.batch_size,
                num_iterations=a.iterations,num_workers=a.workers,num_threads=a.threads)
    seed=seed_at(a.seed_index); n=report['samples_per_modality']
    if n < a.latent_dim or n < a.batch_size:
        raise ValueError('For this experiment samples must be >= latent_dim and WP batch_size. Use explicit smaller WP batch for smoke only.')
    try:
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except (OSError,subprocess.CalledProcessError): revision=None
    config={'experiment':m['experiment'],'arm':m['arm'],'plan_id':report['plan_id'],'manifest':str(a.manifest.resolve()),
            'manifest_sha256':sha256_file(a.manifest),'feature_sha256':feature_hashes,
            'seed_index':a.seed_index,'seed':seed,'data_seed':report['data_seed'],'samples_per_modality':n,
            'num_pairs':0,'anchors':0,'strict_unpaired':True,'latent_dim':a.latent_dim,'weighting':a.weighting,
            'wp':asdict(wp),'vision_views':list(m['vision']),'text_views':list(m['text']),
            'git_head':revision,'torch_version':str(torch.__version__)}
    # Include current upstream implementation hashes, even for a dirty tree.
    upstream=['src/consensusalign/core.py','src/consensusalign/data.py',
              'src/consensusalign/_wp/wasserstein_procrustes.py',
              'src/ovss/attention_consensus/e2_t3/dense_mapping.py']
    config['upstream_sha256']={f:sha256_file(f) for f in upstream}
    identity=digest(config); d=a.output.parent
    if a.output.exists() or (d/'run.json').exists():
        if a.output.exists() and (d/'run.json').exists():
            old=read_json(d/'run.json')
            if (old.get('status')=='complete' and old.get('run_identity')==identity and
                old.get('model_sha256')==sha256_file(a.output) and (d/'native_mappings/index.json').is_file()):
                entries=read_json(d/'native_mappings/index.json')['mappings']
                if len(entries)==36 and all(Path(e['path']).is_file() for e in entries):
                    print(f'Existing verified complete run: {d}'); return
        raise FileExistsError(f'Existing incomplete or incompatible run: {d}. Move it aside before rerunning; no implicit overwrite.')
    torch.set_num_threads(a.threads)
    # Upstream explicitly supports layout="unpaired": both row selectors are None.
    data,rows,anchors=fitting_data(m,seed,num_pairs=0)
    if anchors is not None or rows != {'vision':None,'text':None}:
        raise RuntimeError('Unexpected pairing or second split; aborting')
    if any(len(x)!=n for side in data.values() for x in side.values()):
        raise RuntimeError('Unexpected training sample count')
    d.mkdir(parents=True,exist_ok=True); write_json(d/'config.json',config)
    started=time.perf_counter()
    model=ConsensusAlign.fit(data['vision'],data['text'],seed=seed,latent_dim=a.latent_dim,
                             weighted=a.weighting=='agreement',anchors=None,wp=wp)
    seconds=time.perf_counter()-started
    model.state['rows']=rows
    model.state['run_identity']=identity
    model.state['experiment_meta']={'experiment':m['experiment'],'arm':m['arm'],'plan_id':report['plan_id'],
        'manifest':str(a.manifest.resolve()),'strict_unpaired':True,'num_pairs':0,'anchors':None,
        'samples_per_modality':n,'data_seed':report['data_seed']}
    # Same model state and native interface format as existing E2-T3.
    atomic_torch_save(model.state,a.output)
    mapping_rows=[]
    for v in m['vision']:
        for t in m['text']:
            interface=model.interface(v,t); target=d/'native_mappings'/f'{v}__{t}.pt'
            atomic_torch_save({'mean_x':interface.mean_x.cpu(),'mean_y':interface.mean_y.cpu(),
                               'weight':interface.weight.cpu(),'vision':v,'text':t,'seed':seed},target)
            mapping_rows.append({'vision':v,'text':t,'path':str(target.resolve())})
    if len(mapping_rows)!=36: raise RuntimeError('Expected 36 native maps')
    write_json(d/'native_mappings/index.json',{'mappings':mapping_rows})
    write_json(d/'history.json',{'history_scope':'stage-level only; upstream exposes no iteration trace',
        'events':[{'stage':'validated_independent_corpora','status':'complete'},
                  {'stage':'consensusalign_fit','status':'complete','elapsed_seconds':seconds,'anchors':0},
                  {'stage':'native_mapping_export','status':'complete','count':36}]})
    write_json(d/'run.json',{**config,'status':'complete','run_identity':identity,'model':str(a.output.resolve()),
        'model_sha256':sha256_file(a.output),'fit_seconds':seconds,'split':{'vision_train_images':n,'text_train_images':n,
        'known_pairs':0,'image_set_overlap':n if m['arm']=='full' else 0,'second_split':False}})
    print(f'PASS: {m["arm"]}, seed={seed}, N={n} x {n}, anchors=0, native_maps=36, fit={seconds:.1f}s')

if __name__=='__main__': main()
