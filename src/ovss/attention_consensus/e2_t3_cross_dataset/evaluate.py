"""Guard evaluation provenance, then dispatch to the original paired evaluator."""
import argparse
from pathlib import Path
from ..common import read_json, sha256_file, write_json, read_index
from ..training.evaluate_alignment import main as evaluate_alignment
from .prepare_data import read_plan, check_source, benchmark_images, inventory, coco_path
from .protocol import ARMS, BENCHMARKS


def verify_run(work, arm, output, seed):
    report=read_plan(work); d=Path(output)/arm/f'seed_{seed}'; r=read_json(d/'run.json')
    if r.get('status')!='complete' or r.get('arm')!=arm or r.get('plan_id')!=report['plan_id'] or r.get('seed_index')!=seed or r.get('num_pairs')!=0 or r.get('anchors')!=0:
        raise ValueError(f'Run not complete or incompatible with audited cohort: {d}')
    if sha256_file(d/'model.pt')!=r.get('model_sha256'):
        raise ValueError(f'Model changed: {d}')
    if sha256_file(Path(work)/'manifests'/f'{arm}.json')!=r.get('manifest_sha256'):
        raise ValueError('Training manifest changed')
    return report,d,r


def record_result(d, name, run, report):
    path=d/f'{name}.json'
    if not path.is_file(): raise FileNotFoundError(path)
    record={'plan_id':report['plan_id'],'run_identity':run['run_identity'],
            'model_sha256':run['model_sha256'],'result_sha256':sha256_file(path)}
    write_json(d/'eval_provenance'/f'{name}.json',record)


def verify_result(d,name,run,report):
    record=read_json(d/'eval_provenance'/f'{name}.json')
    if record!={'plan_id':report['plan_id'],'run_identity':run['run_identity'],
                 'model_sha256':run['model_sha256'],'result_sha256':sha256_file(d/f'{name}.json')}:
        raise ValueError(f'Evaluation provenance mismatch: {d}/{name}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['alignment','ovss-check','ovss-record']); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True); p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True); p.add_argument('--benchmarks',nargs='+',choices=BENCHMARKS,default=list(BENCHMARKS))
    p.add_argument('--data-root',type=Path,default=Path('data')); p.add_argument('--block-size',type=int,default=256)
    a=p.parse_args()
    for seed in a.seeds:
        report,d,run=verify_run(a.work,a.arm,a.output_root,seed)
        if a.stage=='alignment':
            m=check_source(report,'val')
            if m.get('layout')!='paired-corpus': raise ValueError('Only official paired validation permitted')
            rows=read_index(report['val']['index'])['images']
            if inventory([coco_path(Path(report['coco_val_root']),r) for r in rows])!=report['heldout_inventory_sha256']:
                raise ValueError('Held-out COCO image files changed after audit')
            # No train manifest can be passed to this command.
            evaluate_alignment(['--model',str(d/'model.pt'),'--manifest',report['val']['manifest'],
                                '--out',str(d/'alignment.json'),'--block-size',str(a.block_size)])
            record_result(d,'alignment',run,report)
        else:
            if a.data_root.resolve()!=Path(report['data_root']): raise ValueError('Evaluation data root differs from audited root')
            for ds in a.benchmarks:
                _,r=benchmark_images(a.data_root,ds); expected=report['ovss_eval'][ds]
                if any(r[k]!=expected[k] for k in r): raise ValueError(f'Benchmark configuration/split changed: {ds}')
                if a.stage=='ovss-record':
                    name=f'{ds}_dense'; result=read_json(d/f'{name}.json')
                    if result.get('num_images')!=expected['num_images'] or result.get('PAMR')!='disabled' or result.get('background_threshold') is not None:
                        raise ValueError(f'Not a full primary evaluation: {d}/{name}')
                    record_result(d,name,run,report)
            print(f'PASS: {a.arm}/seed_{seed}: model and benchmark split identity')

if __name__=='__main__': main()
