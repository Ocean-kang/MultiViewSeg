"""Apply original Talk2DINO PAMR on fused E2-T3 crop scores."""
import torch
from .pamr import PAMR


class CropPAMR:
    def __init__(self, device):
        self.pamr = PAMR(10, [1, 2, 4, 8, 12, 24]).to(device).eval()

    @torch.inference_mode()
    def __call__(self, normalized_crops, scores):
        # Undo OVSSPredictor's ImageNet normalization; guide with RGB in [0,1].
        # Zero-padded normalized pixels become ImageNet mean (same padding as baseline).
        x = normalized_crops.float()
        mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
        rgb = (x * std + mean).clamp_(0, 1)
        if scores.shape[0] != rgb.shape[0] or scores.shape[-2:] != rgb.shape[-2:]:
            raise ValueError('PAMR crop shape mismatch')
        # Original implementation uses 30-class chunks. Also split the batch
        # to avoid allocating B x C x 48 x 448 x 448 intermediates.
        for b in range(scores.shape[0]):
            for c in range(0, scores.shape[1], 30):
                part = scores[b:b+1, c:c+30].contiguous()
                scores[b:b+1, c:c+30] = self.pamr(rgb[b:b+1].contiguous(), part)
        return scores
