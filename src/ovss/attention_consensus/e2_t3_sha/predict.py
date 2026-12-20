"""Equal-weight native score fusion; no head softmax or attention postprocessing."""
import math
import torch
import torch.nn.functional as F
from consensusalign._wp.linalg import center_and_normalize


from ..e2_t3.dense_mapping import DenseScorer
from ovss.dino_backend import get_last_attention_module
from .views import encode_views
from .sha import dense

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
            model = self.encoder.model
            patches, keys = encode_views(model, get_last_attention_module(model),
                                         crop_batch, self.device, dense=True)
            s = dense(self.scorer, patches, keys, center_and_normalize)
            grid=math.isqrt(s.shape[1])
            if grid*grid!=s.shape[1]:
                raise ValueError('Non-square patch grid')
            s=s.transpose(1,2).reshape(-1,self.num_classes,grid,grid)
            s = F.interpolate(s,size=(448,448),mode='bilinear',align_corners=False).float()
            if self.refiner is not None:
                s = self.refiner(crop_batch, s)
            return s
    return Predictor()
