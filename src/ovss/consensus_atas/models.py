"""Small differentiable wrapper around the existing native CA deployment map."""
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class NativeProjection(nn.Module):
    def __init__(self, interface, preprocessing='normalized'):
        super().__init__()
        if preprocessing not in ('normalized', 'legacy'):
            raise ValueError(preprocessing)
        self.preprocessing = preprocessing
        for name in ('mean_x', 'mean_y', 'weight'):
            self.register_buffer(name, getattr(interface, name).detach().float().clone())
        if self.weight.shape != (self.mean_x.numel(), self.mean_y.numel()):
            raise ValueError('Native mapping dimensions disagree')

    def visual(self, x):
        from consensusalign._wp.linalg import center_and_normalize
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            if self.preprocessing == 'normalized':
                x = F.normalize(x, dim=-1)
            return F.normalize(center_and_normalize(x, self.mean_x) @ self.weight, dim=-1)

    def text(self, x):
        from consensusalign._wp.linalg import center_and_normalize
        x = x.float()
        if self.preprocessing == 'normalized':
            x = F.normalize(x, dim=-1)
        return center_and_normalize(x, self.mean_y)

    def similarity(self, images, texts):
        return self.visual(images) @ self.text(texts).T

    @classmethod
    def load(cls, path, vision, text, preprocessing):
        from consensusalign import ConsensusAlign
        state = ConsensusAlign.load(path)
        meta = state.state.get('experiment_meta', {}) or {}
        if meta.get('num_pairs', 0) != 0 or meta.get('strict_unpaired') is False:
            raise ValueError('Checkpoint explicitly records paired fitting')
        rows = state.state.get('rows', {}) or {}
        if rows.get('vision') is not None and rows.get('text') is not None:
            if set(torch.as_tensor(rows['vision']).tolist()) & set(torch.as_tensor(rows['text']).tolist()):
                raise ValueError('Checkpoint vision/text fitting rows overlap')
        return cls(state.interface(vision, text), preprocessing)


class Adapter(nn.Module):
    def __init__(self, dim, hidden=256, enabled=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) if enabled else None
        if self.net is not None:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x if self.net is None else x + self.net(x)


def load_backbone(device, hub_repo, model_name):
    from ovss.dino_backend import DINOv2Reg
    if Path(hub_repo).is_dir():
        return torch.hub.load(hub_repo, model_name, source='local', pretrained=True).eval().to(device)
    return DINOv2Reg(str(device), hub_repo=hub_repo, model_name=model_name).model


def features(backbone, images):
    out = backbone.forward_features(images)
    cls, patches = out['x_norm_clstoken'].float(), out['x_norm_patchtokens'].float()
    if patches.ndim != 3 or cls.shape != (patches.shape[0], patches.shape[2]):
        raise ValueError('Unexpected DINOv2 token shapes')
    return cls, patches


def global_feature(cls, patches, pooling):
    return cls if pooling == 'cls' else patches.mean(1)


def make_student(teacher, last_blocks):
    teacher.eval().requires_grad_(False)
    if not last_blocks:
        return teacher
    student = copy.deepcopy(teacher).eval()
    # DINOv2 default hub uses unchunked blocks; handle BlockChunk/list chunks as well.
    blocks = []
    for block in student.blocks:
        if hasattr(block, 'attn'):
            blocks.append(block)
        else:
            blocks.extend(b for b in block if hasattr(b, 'attn'))
    if len(blocks) < last_blocks:
        raise ValueError('Not enough identifiable transformer blocks')
    for block in blocks[-last_blocks:]:
        block.requires_grad_(True)
    return student


def trainable_state(module):
    return {n: p.detach().cpu() for n, p in module.named_parameters() if p.requires_grad}


def restore_backbone(module, state):
    params = dict(module.named_parameters())
    if set(state) - set(params):
        raise ValueError('Unknown backbone parameter keys')
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v)
