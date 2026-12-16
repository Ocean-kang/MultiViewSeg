"""Official DINOv3 ViT-B/16 adapter, including the actual last-block RoPE."""
import os
import subprocess
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

MODEL = 'dinov3_vitb16'
HEADS = 12
DIM = 768
GRID = 28
FEATURE_TYPE = 'L2-normalized CLS-to-patch-attention weighted sum of x_norm_patchtokens (official RoPE)'


def source_identity():
    from ..common import sha256_file
    repo = Path(os.environ.get('DINOV3_REPO', '')).expanduser().resolve()
    raw = os.environ.get('DINOV3_WEIGHTS')
    if not os.environ.get('DINOV3_REPO') or not (repo/'dinov3/hub/backbones.py').is_file():
        raise ValueError('Set DINOV3_REPO to the official facebookresearch/dinov3 checkout')
    if not raw or not Path(raw).expanduser().is_file():
        raise ValueError('Set DINOV3_WEIGHTS to the official ViT-B/16 LVD1689M .pth file')
    weights = Path(raw).expanduser().resolve()
    commit = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'], text=True).strip()
    if dirty:
        raise ValueError('DINOv3 source checkout has tracked changes; use a clean checkout for reproducibility')
    return repo, weights, {'model_name': MODEL, 'source_commit': commit, 'checkpoint_sha256': sha256_file(weights),
                          'image_size':448, 'feature_type':FEATURE_TYPE, 'num_heads':HEADS, 'patch_grid':[GRID, GRID],
                          'autocast':'float16_cuda_float32_cpu'}


def cls_patch_attention(attn, x, rope, patch_count):
    """Compute only CLS-to-patch logits using the same QKV and RoPE as forward."""
    b,n,d = x.shape
    h = int(attn.num_heads)
    if (d,h)!=(DIM,HEADS) or n-patch_count!=5 or rope is None:
        raise ValueError(f'Unexpected ViT-B/16 inputs: {x.shape}, heads={h}, patches={patch_count}, rope={rope is not None}')
    # Called inside the same autocast context as the forward pass.
    qkv = attn.qkv(x).reshape(b,n,3,h,d//h)
    q,k,_ = (t.transpose(1,2) for t in qkv.unbind(2))
    q,k = attn.apply_rope(q,k,rope)
    with torch.autocast(device_type=x.device.type, enabled=False):
        logits = (q[:,:,:1,:].float() @ k[:,:,n-patch_count:,:].float().transpose(-2,-1)).squeeze(2)
        return (logits * float(attn.scale)).softmax(dim=-1)


class DINOv3:
    def __init__(self, device, source=None):
        self.device = torch.device(device)
        repo,weights,self.identity = source or source_identity()
        sys.path.insert(0,str(repo))
        from dinov3.hub import backbones
        if not Path(backbones.__file__).resolve().is_relative_to(repo):
            raise RuntimeError('Imported DINOv3 from a different checkout')
        # Explicit local file; no remote download, random-weight fallback or hub-cache ambiguity.
        model = backbones.dinov3_vitb16(pretrained=False)
        model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.attn = self.model.blocks[-1].attn
        if (self.model.embed_dim,self.model.patch_size,self.attn.num_heads,self.model.n_storage_tokens)!=(768,16,12,4):
            raise RuntimeError('Unexpected DINOv3 backbone architecture')

    @torch.inference_mode()
    def encode(self, images, need_attention=False):
        if tuple(images.shape[-2:]) != (448,448):
            raise ValueError('E2 protocol requires 448x448 crops')
        captured=[]
        def capture(module,args,kwargs):
            # Official eval block calls self.attn(norm1(x), rope=rope).
            rope=kwargs.get('rope', args[2] if len(args)>2 else None)
            captured.append(cls_patch_attention(module,args[0],rope,GRID*GRID))
        hook=self.attn.register_forward_pre_hook(capture,with_kwargs=True) if need_attention else None
        try:
            with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
                output=self.model.forward_features(images.to(self.device,non_blocking=True))
        finally:
            if hook is not None: hook.remove()
        patches=output['x_norm_patchtokens'].float()
        if tuple(patches.shape)!=(len(images),GRID*GRID,DIM) or not torch.isfinite(patches).all():
            raise RuntimeError('Invalid DINOv3 patch features')
        if need_attention and (len(captured)!=1 or not torch.isfinite(captured[0]).all()):
            raise RuntimeError('Final attention hook failed or returned non-finite values')
        return patches, captured[0] if need_attention else None

    @torch.inference_mode()
    def heads(self,images):
        p,a=self.encode(images,True)
        return F.normalize(torch.einsum('bhp,bpd->bhd',a,p),dim=-1)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda:0'); a=p.parse_args()
    m=DINOv3(a.device); x=torch.randn(1,3,448,448)
    patches,attn=m.encode(x,True)
    torch.testing.assert_close(attn.sum(-1),torch.ones_like(attn.sum(-1)))
    torch.testing.assert_close(patches,m.encode(x,False)[0],rtol=1e-4,atol=1e-4)
    print(m.identity, 'patches',patches.shape,'attention',attn.shape,'head features',m.heads(x).shape)
