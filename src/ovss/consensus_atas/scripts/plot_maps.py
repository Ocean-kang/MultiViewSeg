"""Render saved diagnostic tensors; matplotlib is optional."""
import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(); p.add_argument('--maps',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--class-index',type=int,default=0); a=p.parse_args()
d=torch.load(a.maps,map_location='cpu',weights_only=True); a.out.mkdir(parents=True,exist_ok=True)
for key in ('weights','teacher_global_similarity','teacher_affinity','student_affinity','affinity_difference','patch_text_similarity'):
    if key not in d: continue
    x=d[key]
    if key=='patch_text_similarity': x=x[:,a.class_index]
    if x.ndim==1: x=x.reshape(d['grid'],d['grid'])
    fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(x,cmap='coolwarm' if key=='affinity_difference' else 'viridis'); ax.set_title(key); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(a.out/f'{key}.png',dpi=140); plt.close(fig)
