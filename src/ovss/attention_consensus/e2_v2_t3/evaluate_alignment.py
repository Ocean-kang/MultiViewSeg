"""Thin validation guard around the original paired-validation evaluator."""
import argparse
from pathlib import Path
from consensusalign.core import ConsensusAlign
from consensusalign.data import read_manifest
from ..training.evaluate_alignment import main as original_main


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','manifest','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--block-size',type=int,default=256); a=p.parse_args()
    model=ConsensusAlign.load(a.model)
    tr=read_manifest(model.state['experiment_meta']['manifest'])
    val=read_manifest(a.manifest)
    if tr['dinov3_identity']!=val['dinov3_identity']:
        raise ValueError('DINOv3 training/validation source or checkpoint mismatch')
    for modality in ('vision','text'):
        if set(tr[modality])!=set(val[modality]) or set(val[modality])!=set(model.state[modality]['order']):
            raise ValueError(f'Wrong {modality} views for validation')
    if not model.state['experiment_meta']['strict_unpaired'] or model.state['experiment_meta']['num_pairs']!=0:
        raise ValueError('Expected strict unpaired fit')
    del model
    original_main(['--model',str(a.model),'--manifest',str(a.manifest),'--out',str(a.out),'--block-size',str(a.block_size)])

if __name__=='__main__': main()
