"""Reuse original E2-T3 DenseScorer per encoder; fuse only spatially aligned scores."""
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from .protocol import V2,V3

MODES=('joint','joint_v2','joint_v3','v3','ensemble')


def restrict(model, heads):
    if not set(heads).issubset(model.state['vision']['order']):
        raise ValueError('Checkpoint missing expected native visual views')
    return SimpleNamespace(state={**model.state,'vision':{**model.state['vision'],'order':heads}},interface=model.interface)


def upsample(scores, grid):
    b,p,c=scores.shape
    if p!=grid*grid: raise ValueError(f'Expected {grid*grid} patch scores; got {p}')
    return F.interpolate(scores.transpose(1,2).reshape(b,c,grid,grid),size=(448,448),mode='bilinear',align_corners=False).float()


def equal_fusion(scores):
    if not scores or any(x.shape!=scores[0].shape for x in scores): raise ValueError('Incompatible score maps')
    if len(scores)==1: return scores[0]
    total=scores[0]+scores[1]
    for score in scores[2:]: total.add_(score)
    return total.div_(len(scores))


def score_branches(branches,crop_batch):
    scores=[]
    for encoder,scorer,grid in branches:
        patches,_=encoder.encode(crop_batch,need_attention=False)
        scores.append(upsample(scorer.score(patches),grid))
    return equal_fusion(scores)


def make_predictor(checkpoint, prototypes, device, pamr=False, mode='joint', v2_checkpoint=None):
    from ..e2_t3.dense_mapping import DenseScorer
    from consensusalign.core import ConsensusAlign
    from consensusalign.data import read_manifest
    from ovss.inference import OVSSPredictor
    from ovss.dino_backend import DINOv2Reg
    from .dinov3_backend import DINOv3,source_identity
    if mode not in MODES: raise ValueError(mode)
    class Predictor(OVSSPredictor):
        def __init__(self):
            self.device=torch.device(device)
            self.num_classes=next(iter(prototypes.values())).shape[0]
            model=ConsensusAlign.load(checkpoint)
            expected=V3 if mode in ('v3','ensemble') else V2+V3
            if set(model.state['vision']['order'])!=set(expected): raise ValueError(f'Wrong checkpoint for {mode}')
            self.branches=[]; self.head_names=[]; self.vision_identity={}
            if mode in ('joint','joint_v2','ensemble'):
                if mode=='ensemble':
                    if v2_checkpoint is None: raise ValueError('Ensemble needs original E2-T3 checkpoint')
                    v2=ConsensusAlign.load(v2_checkpoint)
                    if set(v2.state['vision']['order'])!=set(V2): raise ValueError('Wrong ensemble V2 checkpoint')
                    if v2.state['seed']!=model.state['seed'] or any(not torch.equal(v2.state['rows'][k],model.state['rows'][k]) for k in ('vision','text')):
                        raise ValueError('Independent ensemble checkpoints must share seed and split')
                    if v2.state['experiment_meta']['image_index_sha256']!=model.state['experiment_meta']['image_index_sha256']:
                        raise ValueError('Independent ensemble checkpoints must share index')
                else: v2=model
                self.branches.append((DINOv2Reg(self.device,model_name='dinov2_vitb14_reg'),DenseScorer(restrict(v2,V2),prototypes,self.device),32))
                self.head_names+=V2
            if mode!='joint_v2':
                source=source_identity(); ident=source[2]
                # The original trainer records the exact training manifest in model.pt.
                manifest=read_manifest(Path(model.state['experiment_meta']['manifest']))
                if any(ident.get(k)!=v for k,v in manifest['dinov3_identity'].items()):
                    raise ValueError('DINOv3 source or weights differ from training features')
                self.vision_identity['dinov3']=ident
                self.branches.append((DINOv3(self.device,source),DenseScorer(restrict(model,V3),prototypes,self.device),28))
                self.head_names+=V3
            self.refiner=None
            if pamr:
                from ..e2_t3.refine import CropPAMR
                self.refiner=CropPAMR(self.device)
        @torch.inference_mode()
        def score_crops(self,crop_batch,attention_weight):
            if attention_weight!=0: raise ValueError('No attention postprocessing in E2-T3')
            fused=score_branches(self.branches,crop_batch)
            if self.refiner is not None: fused=self.refiner(crop_batch,fused)
            return fused
    return Predictor()
