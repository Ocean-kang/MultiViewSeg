"""Audit official splits, select matched corpora, and materialize native unpaired manifests."""
import argparse
from pathlib import Path
import torch
from tqdm import tqdm
from consensusalign.data import read_manifest, read_tensor
from ..common import (read_json, write_json, sha256_file, read_index, resolve_index_path,
                      validate_manifest_identity, atomic_torch_save)
from ..e2_t3.encoders import MODELS
from ..extraction.build_coco_index import build_index
from .protocol import (ARMS, BENCHMARKS, digest, rgb_hash, caption_key, sample_clean,
                       arm_rows, benchmark_config)

VIEWS = tuple(f'dinov2_b_head{i:02d}' for i in range(12))
TEXT = tuple(MODELS)


def source_manifest(path):
    path = Path(path).resolve()
    m = read_manifest(path)
    if m.get('layout') != 'paired-corpus' or set(m['vision']) != set(VIEWS) or set(m['text']) != set(TEXT):
        raise ValueError(f'Expected original E2-T3 paired storage manifest: {path}')
    # Exact same ordered feature identity and caption IDs as original E2-T3.
    rows, sha = validate_manifest_identity(path, m)
    signatures = {}
    for mod, keys in [('vision', VIEWS), ('text', TEXT)]:
        for key in keys:
            p = Path(m[mod][key]['path']); side = Path(str(p)+'.meta.json')
            meta = read_json(side); x = read_tensor(p)
            if meta.get('image_index_sha256') != sha:
                raise ValueError(f'Missing or incorrect authoritative index hash: {p}')
            # E2-T3 builder fixes 768 and five captions; preserve raw stored dtype.
            expected = (len(rows), 768) if mod == 'vision' else (len(rows), 5, 768)
            if tuple(x.shape) != expected or not x.is_floating_point():
                raise ValueError(f'Wrong feature shape/dtype: {p}: {tuple(x.shape)}')
            if mod == 'text':
                if meta.get('model_name') != MODELS[key] or meta.get('caption_ids') != [r['caption_ids'] for r in rows]:
                    raise ValueError(f'Wrong encoder or ordered caption IDs: {p}')
            else:
                if meta.get('view') != f'attention_head_{key[-2:]}' or not meta.get('prefix_tokens_excluded_from_attention'):
                    raise ValueError(f'Not original attention pooling: {p}')
            signatures[f'{mod}/{key}'] = {'path': str(p), 'sidecar_sha256': sha256_file(side),
                'shape': list(x.shape), 'dtype': str(x.dtype), 'size_bytes': p.stat().st_size,
                'mtime_ns': p.stat().st_mtime_ns, 'tensor_sha256': sha256_file(p), 'model_name': meta.get('model_name'),
                'settings': {k: meta.get(k) for k in ('model_name','hub_repo','image_size','max_length','feature_type','view','prefix_tokens_excluded_from_attention','caption_count_per_image')}}
    return m, rows, {'manifest': str(path), 'manifest_sha256': sha256_file(path),
                    'index': str(resolve_index_path(path,m)), 'index_sha256': sha, 'features': signatures}


def official_rows(rows, annotation, split, require_full=False):
    # Reuse upstream caption ordering/truncation, not a new grouping strategy.
    ref = build_index(Path(annotation))
    expected = {str(r['image_id']): r for r in ref['images']}
    if require_full and len(rows) != len(expected):
        raise ValueError('Source train cache must cover the full official train2014 index')
    for r in rows:
        key = str(r['image_id']); official = expected.get(key)
        if official is None or any(r.get(k) != official[k] for k in ('file_name','caption_ids','captions')):
            raise ValueError(f'{split}: row differs from official annotations: {key}')
        if not Path(r['file_name']).name.startswith(f'COCO_{split}_'):
            raise ValueError(f'Wrong official filename/split: {r["file_name"]}')
    return set(expected), {int(c) for r in ref['images'] for c in r['caption_ids']}


def inventory(paths):
    rows=[]
    for path in paths:
        path=Path(path).resolve(); stat=path.stat()
        rows.append([str(path),stat.st_size,stat.st_mtime_ns])
    return digest(sorted(rows))


def benchmark_images(root, ds):
    # Same image enumeration as E2-T3 evaluate_ovss.py; no masks read here.
    cfgpath = benchmark_config(ds); cfg = read_json(cfgpath)
    def loc(p):
        return (root / p).resolve() if p else None
    image_dir = loc(cfg['image_dir']); split = loc(cfg.get('split_file')); ext = cfg.get('image_ext','.jpg')
    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)
    if cfg.get('recursive', False):
        if split is not None: raise ValueError('Recursive split mismatch')
        paths = sorted(p for p in image_dir.rglob(f'*{ext}') if p.is_file())
    elif split is None:
        paths = sorted(image_dir.glob(f'*{ext}'))
    else:
        stems = [Path(line.split()[0]).stem for line in split.read_text().splitlines() if line.strip()]
        paths = [image_dir / f'{s}{ext}' for s in stems]
    if not paths or not all(p.is_file() for p in paths):
        raise ValueError(f'Incomplete benchmark image list: {ds}')
    return paths, {'config': str(cfgpath.resolve()), 'sha256': sha256_file(cfgpath),
                   'split_sha256': sha256_file(split) if split else None, 'num_images': len(paths),
                   'image_dir': str(image_dir), 'inventory_sha256':inventory(paths),
                   'classes_sha256':sha256_file(cfgpath.parent/cfg['classes_file']) if cfg.get('classes_file') else None}


def coco_path(root, row):
    path = (root / row['file_name']).resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    return path


def index_write(path, rows, name):
    write_json(path, {'source': name, 'num_images': len(rows), 'images': rows})


def plan(args):
    root = args.work.resolve(); root.mkdir(parents=True, exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(f'{root}/plan.json exists; immutable cohort. Use prepare with existing plan or a new WORK root.')
    m, train, train_sig = source_manifest(args.train_manifest)
    _, val, val_sig = source_manifest(args.val_manifest)
    for key, spec in train_sig['features'].items():
        if spec['settings'] != val_sig['features'][key]['settings']:
            raise ValueError(f'Train/validation feature setting mismatch: {key}')
    # Official raw annotations verify membership and all kept captions.
    ti, tc = official_rows(train,args.coco_train_json,'train2014',True)
    vi, vc = official_rows(val,args.coco_val_json,'val2014')
    if ti & vi or tc & vc: raise ValueError('Official COCO split ID/caption ID intersection')
    ade_train, ade_val = args.ade_train.resolve(), args.ade_val.resolve()
    if ade_train.name != 'training' or ade_val.name != 'validation' or ade_train.parent != ade_val.parent:
        raise ValueError('Use official ADEChallengeData2016 images/training and images/validation siblings')
    paths = sorted(ade_train.glob('*.jpg')); valpaths = sorted(ade_val.glob('*.jpg'))
    if len(paths) != 20210 or len(valpaths) != 2000:
        raise ValueError(f'Expected ADE train=20210, val=2000, got {len(paths)}, {len(valpaths)}')
    if not all(p.name.startswith('ADE_train_') for p in paths) or not all(p.name.startswith('ADE_val_') for p in valpaths):
        raise ValueError('Unexpected ADE split filenames')
    if {p.resolve() for p in paths} & {p.resolve() for p in valpaths}:
        raise ValueError('ADE train/val path overlap')
    # Evaluation images only serve leakage detection; never enter features for fitting.
    fingerprints = {}
    def fp(p):
        p = Path(p).resolve()
        if p not in fingerprints: fingerprints[p] = rgb_hash(p)
        return fingerprints[p]
    eval_hashes, eval_report = set(), {}
    for ds in BENCHMARKS:
        ev, record = benchmark_images(args.data_root, ds)
        hs = {fp(p) for p in tqdm(ev,desc=f'audit {ds}')}
        record['unique_rgb'] = len(hs); record['rgb_set_sha256'] = digest(sorted(hs))
        eval_hashes |= hs; eval_report[ds] = record
        if ds == 'ade150' and {p.resolve() for p in ev} != {p.resolve() for p in valpaths}:
            raise ValueError('ADE150 evaluator must use the official held-out ADE validation split')
    held_hashes = {fp(coco_path(args.coco_val_images,r)) for r in tqdm(val,desc='audit held-out COCO')}
    eval_hashes |= held_hashes
    val_groups = {caption_key(r) for r in val}
    # Uniform random ordering then rejection of exact duplicates. No labels, text/image matches or model scores.
    b, br = sample_clean(train,args.samples,args.data_seed,'COCO-B',lambda r: fp(coco_path(args.coco_train_images,r)),
                         eval_hashes, forbidden_ids=vi, group_key=caption_key, forbidden_groups=val_groups)
    bh = {r['rgb_sha256'] for r in b}; bi = {str(r['image_id']) for r in b}
    a, ar = sample_clean(train,args.samples,args.data_seed,'COCO-A',lambda r: fp(coco_path(args.coco_train_images,r)),
                         eval_hashes | bh, forbidden_ids=vi | bi)
    ah = {r['rgb_sha256'] for r in a}
    candidates = [{'image_id':p.stem,'file_name':str(p.resolve())} for p in paths]
    ade, dr = sample_clean(candidates,args.samples,args.data_seed,'ADE',lambda r: fp(r['file_name']),eval_hashes | bh | ah)
    selections = arm_rows(a,b,ade,args.data_seed)
    # COCO visual indices contain RGB identity only, no caption labels.
    for k in ('coco_a','coco_b'):
        selections[k] = [{f:r[f] for f in ('image_id','file_name','rgb_sha256')} for r in selections[k]]
    files = {}
    for k, rows in selections.items():
        path = root/'indices'/f'{k}.json'; index_write(path,rows,k)
        files[k] = {'path':str(path),'sha256':sha256_file(path),'ordered_ids_sha256':digest([str(r['image_id']) for r in rows])}
    report = {'status':'passed_exact_rgb_and_official_split_audit','samples_per_modality':args.samples,'data_seed':args.data_seed,
              'sampling':'fixed cohort across optimizer seeds; randomized order, reject exact RGB duplicates and repeated B caption groups',
              'train':train_sig,'val':val_sig,'indices':files,'rejections':{'COCO-A':ar,'COCO-B':br,'ADE':dr},
              'official_counts':{'coco_train_images':len(ti),'coco_val_images':len(vi),'ade_train':len(paths),'ade_val':len(valpaths)},
              'annotation_files':{str(p.resolve()):sha256_file(p) for p in (args.coco_train_json,args.coco_val_json)},
              'ade_selected_inventory_sha256':inventory([Path(r['file_name']) for r in selections['ade']]),
              'heldout_inventory_sha256':inventory([coco_path(args.coco_val_images,r) for r in val]),
              'ade_train_root':str(ade_train),'ade_val_root':str(ade_val),'data_root':str(args.data_root.resolve()),
              'coco_train_root':str(args.coco_train_images.resolve()),'coco_val_root':str(args.coco_val_images.resolve()),
              'ovss_eval':eval_report,'heldout_coco':{'n':len(val),'unique_rgb':len(held_hashes),'rgb_set_sha256':digest(sorted(held_hashes))},
              'overlap':{'disjoint_coco_ids':0,'full_coco_ids':args.samples,'cross_dataset_exact_rgb':0,
                         'selected_train_vs_all_evaluation_exact_rgb':0,'selected_B_vs_heldout_caption_groups':0,
                         'official_coco_train_val_image_ids':0,'official_coco_train_val_kept_caption_ids':0},
              'num_pairs':0,'anchors':0,'limitations':['Exact decoded RGB only; resized/cropped/recompressed near duplicates are not ruled out.',
              'Frozen encoder pretraining data are not audited.','Feature cache provenance is based on original index/model metadata and SHA256; raw image-to-feature equivalence is not recomputed.']}
    report['plan_id'] = digest(report)
    write_json(root/'data_audit.json',report); write_json(root/'plan.json',report)
    print(f'PASS: plan={report["plan_id"]}, sample count={args.samples}; exact RGB overlap with evaluation=0')


def read_plan(work):
    report=read_json(Path(work)/'plan.json'); copy=dict(report); key=copy.pop('plan_id')
    if digest(copy)!=key: raise ValueError('Plan integrity mismatch')
    for record in report['indices'].values():
        if sha256_file(record['path'])!=record['sha256']: raise ValueError('Selected index changed')
    return report


def check_source(report, part):
    r=report[part]; p=Path(r['manifest'])
    if sha256_file(p)!=r['manifest_sha256'] or sha256_file(r['index'])!=r['index_sha256']:
        raise ValueError(f'{part}: original manifest/index changed')
    for item in r['features'].values():
        f=Path(item['path']); st=f.stat()
        if (st.st_size,st.st_mtime_ns)!=(item['size_bytes'],item['mtime_ns']) or sha256_file(str(f)+'.meta.json')!=item['sidecar_sha256'] or sha256_file(f)!=item['tensor_sha256']:
            raise ValueError(f'{part}: cache changed: {f}')
    return read_manifest(p)


def verify_ade_inventory(report):
    paths=[Path(r['file_name']) for r in read_index(report['indices']['ade']['path'])['images']]
    if inventory(paths)!=report['ade_selected_inventory_sha256']:
        raise ValueError('ADE selected image files changed after audit; create new plan')


def selected_index(report, name):
    return Path(report['indices'][name]['path'])


def slice_views(report, source, name, mod, work):
    ip=selected_index(report,name); rows=read_index(ip)['images']; ids=[str(r['image_id']) for r in rows]
    original=read_index(report['train']['index'])['images']; lookup={str(r['image_id']):i for i,r in enumerate(original)}
    idx=torch.tensor([lookup[i] for i in ids],dtype=torch.long)
    out={}
    for view in (VIEWS if mod=='vision' else TEXT):
        spec=source[mod][view]; p=Path(spec['path']); target=work/'features'/name/f'{view}.pt'
        provenance={'plan_id':report['plan_id'],'source_path':str(p),'source_signature':report['train']['features'][f'{mod}/{view}'],
                    'selected_index_sha256':sha256_file(ip)}
        side=Path(str(target)+'.meta.json')
        if target.exists() or side.exists():
            if not target.exists() or not side.exists() or read_json(side).get('step17_provenance')!=provenance:
                raise ValueError(f'Incomplete/stale derived cache: {target}; remove this tensor and sidecar to regenerate')
            if sha256_file(target)!=read_json(side).get('tensor_sha256'): raise ValueError(f'Corrupt derived cache: {target}')
        else:
            x=read_tensor(p).index_select(0,idx).contiguous()
            atomic_torch_save(x,target)
            meta=read_json(str(p)+'.meta.json')
            meta.update(image_ids=ids,image_index=str(ip),image_index_sha256=sha256_file(ip),feature_shape=list(x.shape),num_images=len(ids),
                        step17_provenance=provenance,tensor_sha256=sha256_file(target))
            # Source extraction config_hash includes old index; don't misrepresent it.
            meta['source_config_hash']=meta.pop('config_hash',None)
            if mod=='text': meta['caption_ids']=[r['caption_ids'] for r in rows]
            else: meta.pop('caption_ids',None)
            write_json(side,meta)
        out[view]={**spec,'path':str(target.resolve())}
    return out


def materialize(args):
    work=args.work.resolve(); report=read_plan(work); verify_ade_inventory(report); source=check_source(report,'train'); check_source(report,'val')
    pools={k:slice_views(report,source,k,'vision',work) for k in ('coco_a','coco_b')}
    text=slice_views(report,source,'text_b','text',work)
    ade_dir=work/'features'/'ade'; pools['ade']={k:{'path':str((ade_dir/f'head{k[-2:]}.pt').resolve())} for k in VIEWS}
    # ADE features must be produced by the original extractor with source settings.
    for k,s in pools['ade'].items():
        p=Path(s['path']); meta=read_json(str(p)+'.meta.json')
        reference=report['train']['features'][f'vision/{k}']['settings']
        for field in ('model_name','hub_repo','image_size','feature_type','view','prefix_tokens_excluded_from_attention'):
            if meta.get(field)!=reference[field]: raise ValueError(f'ADE feature mismatch: {k}/{field}')
    for arm,pool in [('disjoint','coco_a'),('full','coco_b'),('cross_dataset','ade')]:
        manifest={'layout':'unpaired','task':'alignment','experiment':f'e2_t3_cross_dataset_{arm}','arm':arm,
                  'plan_id':report['plan_id'],'plan':str(work/'plan.json'),'row_indices':{'vision':str(selected_index(report,pool)), 'text':str(selected_index(report,'text_b'))},
                  'vision':pools[pool],'text':text,'protocol':{'num_pairs':0,'anchors':0,'samples_per_modality':report['samples_per_modality']}}
        path=work/'manifests'/f'{arm}.json'
        if path.exists():
            existing=read_json(path)
            if {k:v for k,v in existing.items() if k!='feature_sha256'}!=manifest:
                raise ValueError(f'Existing manifest differs from immutable plan: {path}')
            validate_unpaired(path)
        else:
            write_json(path,manifest)
            try:
                _,_,hashes=validate_unpaired(path,building=True)
                manifest['feature_sha256']=hashes
                write_json(path,manifest)
            except Exception:
                path.unlink(missing_ok=True); raise
    print('Validated all three native unpaired manifests; identical B text cache.')


def validate_unpaired(path,building=False):
    m=read_manifest(path)
    if m.get('layout')!='unpaired' or m.get('row_index') or m.get('arm') not in ARMS or m['protocol']['num_pairs']!=0 or m['protocol'].get('anchors')!=0:
        raise ValueError('Not a Step17 native unpaired manifest')
    report=read_plan(Path(m['plan']).parent)
    if m['plan_id']!=report['plan_id']: raise ValueError('Manifest/plan mismatch')
    work=Path(m['plan']).resolve().parent
    expected_pool={'disjoint':'coco_a','full':'coco_b','cross_dataset':'ade'}[m['arm']]
    sets={}; hashes={}; fingerprints={}
    for mod,keys,name in [('vision',VIEWS,expected_pool),('text',TEXT,'text_b')]:
        ip=Path(m['row_indices'][mod]); expected=selected_index(report,name)
        if ip.resolve()!=expected.resolve() or tuple(m[mod])!=tuple(keys): raise ValueError('Unexpected pool or views')
        rows=read_index(ip)['images']; ids=[str(r['image_id']) for r in rows]; sha=sha256_file(ip)
        sets[mod]=set(ids); hashes[mod]={r['rgb_sha256'] for r in rows}
        if len(ids)!=report['samples_per_modality'] or len(hashes[mod])!=len(ids): raise ValueError('Wrong sample size or RGB duplicates')
        for k in keys:
            p=Path(m[mod][k]['path']); expected_path=work/'features'/name/(f'head{k[-2:]}.pt' if name=='ade' else f'{k}.pt')
            if p.resolve()!=expected_path.resolve(): raise ValueError(f'Unexpected feature path: {p}')
            meta=read_json(str(p)+'.meta.json'); x=read_tensor(p)
            expected_shape=(len(ids),768) if mod=='vision' else (len(ids),5,768)
            if meta.get('image_ids')!=ids or meta.get('image_index_sha256')!=sha or tuple(x.shape)!=expected_shape or not x.is_floating_point():
                raise ValueError(f'Bad ordered row identity/shape: {p}')
            if mod=='text' and (meta.get('caption_ids')!=[r['caption_ids'] for r in rows] or meta.get('model_name')!=MODELS[k]):
                raise ValueError(f'Bad text identity/encoder: {p}')
            actual=sha256_file(p)
            if name!='ade':
                prov=meta.get('step17_provenance',{})
                if (prov.get('plan_id')!=report['plan_id'] or prov.get('source_signature')!=report['train']['features'][f'{mod}/{k}']
                    or prov.get('selected_index_sha256')!=sha or actual!=meta.get('tensor_sha256')):
                    raise ValueError(f'Bad derived cache integrity: {p}')
            else:
                ref=report['train']['features'][f'{mod}/{k}']['settings']
                for field in ('model_name','hub_repo','image_size','feature_type','view','prefix_tokens_excluded_from_attention'):
                    if meta.get(field)!=ref[field]: raise ValueError(f'ADE feature setting changed: {k}/{field}')
            fingerprints[f'{mod}/{k}']=actual
    n=report['samples_per_modality'] if m['arm']=='full' else 0
    if len(hashes['vision'] & hashes['text'])!=n or len(sets['vision'] & sets['text'])!=n:
        raise ValueError('Unexpected corpus overlap')
    if not building and m.get('feature_sha256')!=fingerprints: raise ValueError('Manifest feature hashes differ from materialized cache')
    return m,report,fingerprints


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    a=sub.add_parser('plan'); a.add_argument('--work',type=Path,required=True)
    for arg in ('train-manifest','val-manifest','coco-train-json','coco-val-json','coco-train-images','coco-val-images','ade-train','ade-val','data-root'):
        a.add_argument('--'+arg,type=Path,required=True)
    a.add_argument('--samples',type=int,default=20000); a.add_argument('--data-seed',type=int,default=123)
    b=sub.add_parser('materialize'); b.add_argument('--work',type=Path,required=True)
    c=sub.add_parser('check'); c.add_argument('--work',type=Path,required=True)
    args=p.parse_args()
    if args.stage=='plan':
        if not 1 <= args.samples <= 20000: p.error('samples must be in [1,20000]')
        try: plan(args)
        except Exception as exc:
            if not (args.work/'plan.json').exists(): write_json(args.work/'data_audit.json',{'status':'failed','error':str(exc)})
            raise
    elif args.stage=='materialize': materialize(args)
    else:
        report=read_plan(args.work); check_source(report,'train'); check_source(report,'val')
        for arm in ARMS: validate_unpaired(args.work/'manifests'/f'{arm}.json')
        print('PASS: all Step17 manifests and source caches')

if __name__=='__main__': main()
