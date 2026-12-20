"""Equal-weight native score fusion; no head softmax or attention postprocessing."""
import math
import torch
import torch.nn.functional as F
from consensusalign._wp.linalg import center_and_normalize


class DenseScorer:
    def __init__(self, model, prototypes, device):
        self.head_names = list(model.state['vision']['order'])
        self.text_names = list(model.state['text']['order'])
        if not 2<=len(self.head_names)<=12 or len(self.text_names)!=3 or set(self.text_names)!=set(prototypes):
            raise ValueError('E2-T3 requires 2-12 heads and 3 matching text spaces')
        if len({tuple(x.shape) for x in prototypes.values()})!=1:
            raise ValueError('Prototype shapes disagree')
        self.maps=[]
        for h in self.head_names:
            for t in self.text_names:
                m=model.interface(h,t)
                q=prototypes[t].float().to(device)
                if q.ndim!=2 or q.shape[-1]!=768 or not torch.isfinite(q).all():
                    raise ValueError('Invalid prototypes')
                self.maps.append((m.mean_x.float().to(device),m.weight.float().to(device),
                                  center_and_normalize(q,m.mean_y.float().to(device))))

    @torch.inference_mode()
    def score(self, patches):
        b,p,d=patches.shape
        x=patches.reshape(-1,d).float()
        total=None
        for mx,w,q in self.maps:
            s=F.normalize(center_and_normalize(x,mx) @ w,dim=-1) @ q.T
            total=s if total is None else total+s
        return (total/len(self.maps)).reshape(b,p,-1)


def make_predictor(checkpoint, prototypes, device, pamr=False):
    from consensusalign.core import ConsensusAlign
    from ovss.inference import OVSSPredictor
    from ovss.dino_backend import DINOv2Reg
    class Predictor(OVSSPredictor):
        def __init__(self):
            self.device=torch.device(device)
            self.consensus=ConsensusAlign.load(checkpoint)
            self.scorer=DenseScorer(self.consensus,prototypes,self.device)
            self.num_classes=next(iter(prototypes.values())).shape[0]
            self.encoder=DINOv2Reg(self.device,model_name='dinov2_vitb14_reg')
            self.refiner = None
            if pamr:
                from ..e2_t3.refine import CropPAMR
                self.refiner = CropPAMR(self.device)

        @torch.inference_mode()
        def score_crops(self,crop_batch,attention_weight):
            if attention_weight != 0:
                raise ValueError('E2-T3 dense fusion does not use attention postprocessing')
            patches,_=self.encoder.encode(crop_batch,need_attention=False)
            s=self.scorer.score(patches)
            grid=math.isqrt(s.shape[1])
            if grid*grid!=s.shape[1]:
                raise ValueError('Non-square patch grid')
            s=s.transpose(1,2).reshape(-1,self.num_classes,grid,grid)
            s = F.interpolate(s,size=(448,448),mode='bilinear',align_corners=False).float()
            if self.refiner is not None:
                s = self.refiner(crop_batch, s)
            return s
    return Predictor()
