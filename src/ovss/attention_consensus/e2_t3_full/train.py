"""Opt-in E2-T3 corpus protocol. Reuses the upstream fitter and native interfaces."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from consensusalign.core import ConsensusAlign, WPConfig
from consensusalign.data import read_manifest, read_tensor, seed_at
from ..common import atomic_torch_save, sha256_file, validate_manifest_identity, write_json
from .protocol import fitting_data_overlap, select_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed-index', type=int, choices=range(5), default=0)
    p.add_argument('--mode', choices=['full', 'half'], default='full')
    p.add_argument('--overlap-ratio', type=float, default=1.0)
    p.add_argument('--expected-images', type=int, default=82783)
    p.add_argument('--latent-dim', type=int, default=768)
    p.add_argument('--weighting', choices=['uniform', 'agreement'], default='uniform')
    for name, default in [('clusters',30), ('restarts',30), ('batch-size',10000),
                          ('iterations',100), ('workers',4), ('threads',4)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args(argv)
    manifest_path = a.manifest.resolve()
    manifest = read_manifest(manifest_path)
    rows, index_sha = validate_manifest_identity(manifest_path, manifest)
    n, seed = len(rows), seed_at(a.seed_index)
    if n != a.expected_images:
        raise ValueError(f'Expected {a.expected_images} training images; got {n}')
    if manifest.get('experiment') != 'e2_t3' or manifest.get('layout') != 'paired-corpus':
        raise ValueError('Expected the original E2-T3 cache manifest')
    if set(manifest['vision']) != {f'dinov2_b_head{i:02d}' for i in range(12)} or set(manifest['text']) != {'mpnet','clip_vitl14','distilroberta'}:
        raise ValueError('Expected 12 heads and 3 original text encoders')
    for mod, expected in [('vision', (n,768)), ('text', (n,5,768))]:
        for name, spec in manifest[mod].items():
            if tuple(read_tensor(spec['path']).shape) != expected:
                raise ValueError(f'Wrong cached feature shape: {mod}/{name}, expected {expected}')
    _, _, report = select_rows(n, seed, a.mode, a.overlap_ratio)
    wp = WPConfig(num_clusters=a.clusters, num_restarts=a.restarts, batch_size=a.batch_size,
                  num_iterations=a.iterations, num_workers=a.workers, num_threads=a.threads)
    record = dict(experiment='e2_t3_full' if a.mode == 'full' else 'e2_t3_half',
                  manifest=str(manifest_path), manifest_sha256=sha256_file(manifest_path),
                  image_index_sha256=index_sha, seed_index=a.seed_index, seed=int(seed),
                  num_pairs=0, anchors=0, strict_unpaired=report['intersection']==0,
                  unpaired_supervision=True, disjoint_corpus=report['intersection']==0,
                  split=report, latent_dim=a.latent_dim, weighting=a.weighting, wp=asdict(wp),
                  vision_views=list(manifest['vision']), text_views=list(manifest['text']))
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    record['run_identity'] = identity
    print(json.dumps(record, indent=2))
    if a.check_only:
        print('Protocol and manifest identity verified; no model fitting.')
        return
    out = a.output.resolve()
    d = out.parent
    run_path = d/'run.json'
    map_index = d/'native_mappings/index.json'
    if out.exists() or run_path.exists() or map_index.exists():
        if out.is_file() and run_path.is_file() and map_index.is_file():
            old = json.loads(run_path.read_text())
            maps = json.loads(map_index.read_text())['mappings']
            if (old.get('status') == 'complete' and old.get('run_identity') == identity
                    and len(maps) == 36 and all(Path(m['path']).is_file() for m in maps)):
                print('Existing matching complete run:', d)
                return
        raise FileExistsError(f'Incomplete or different run at {d}; use a fresh OUT_ROOT (no automatic overwrite)')
    torch.set_num_threads(a.threads)
    data, actual = fitting_data_overlap(manifest, n, seed, a.mode, a.overlap_ratio, a.expected_images)
    if actual != report:
        raise RuntimeError('Protocol changed unexpectedly')
    # Only per-modality normalized tensors, never true IDs/row permutations, enter fit.
    del rows, manifest
    start = time.perf_counter()
    model = ConsensusAlign.fit(data['vision'], data['text'], seed=seed,
                               latent_dim=a.latent_dim, weighted=a.weighting=='agreement',
                               anchors=None, wp=wp)
    elapsed = time.perf_counter()-start
    del data
    model.state['run_identity'] = identity
    model.state['experiment_meta'] = record
    # Unlike disjoint trainer, do not serialize true source row indices.
    model.state.pop('rows', None)
    atomic_torch_save(model.state, out)
    write_json(d/'config.json', record)
    mappings = []
    for v in record['vision_views']:
        for t in record['text_views']:
            interface = model.interface(v,t)
            path = d/'native_mappings'/f'{v}__{t}.pt'
            atomic_torch_save(dict(mean_x=interface.mean_x.cpu(), mean_y=interface.mean_y.cpu(),
                                   weight=interface.weight.cpu(), vision=v, text=t, seed=int(seed)), path)
            mappings.append(dict(vision=v,text=t,path=str(path)))
    write_json(map_index, {'mappings':mappings})
    write_json(d/'history.json', {'history_scope':'stage-level only (upstream WP has no iteration trace)',
        'events':[{'stage':'feature_loading_and_unpaired_split','status':'complete'},
                  {'stage':'consensusalign_fit','status':'complete','elapsed_seconds':elapsed,'anchors':0,'num_pairs':0},
                  {'stage':'native_mapping_export','status':'complete'}]})
    write_json(run_path, dict(record,status='complete',model=str(out),fit_seconds=elapsed))
    print(f'Saved {out}; {len(mappings)} native maps; fit_seconds={elapsed:.1f}')


if __name__ == '__main__':
    main()
