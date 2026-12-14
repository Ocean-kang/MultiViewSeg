"""Keep the original class prompts; use each encoder in its own text space."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from ovss.common import read_json, resolve_classes
from ovss.encode_text import PROMPT_TEMPLATES, main as encode_sentence_classes
from ..common import atomic_torch_save, write_json
from .encoders import CLIPText, MODELS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-config',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=64)
    a=p.parse_args()
    classes=resolve_classes(read_json(a.dataset_config),a.dataset_config)
    for name in ('mpnet','distilroberta'):
        encode_sentence_classes(['--dataset-config',str(a.dataset_config),'--out',str(a.out_dir / f'{name}.pt'),
                                '--model-name',MODELS[name],'--device',a.device,'--batch-size',str(a.batch_size),'--max-length','128'])
    texts=[template.format(c) for c in classes for template in PROMPT_TEMPLATES]
    enc=CLIPText(a.device)
    x=torch.cat([enc.encode(texts[i:i+a.batch_size]) for i in range(0,len(texts),a.batch_size)])
    x=F.normalize(x.reshape(len(classes),len(PROMPT_TEMPLATES),768).mean(1),dim=-1)
    out=a.out_dir/'clip_vitl14.pt'
    atomic_torch_save(x,out)
    write_json(str(out)+'.meta.json',dict(model_name=MODELS['clip_vitl14'],classes=classes,prompt_templates=PROMPT_TEMPLATES,
                                        pooling='CLIP EOS + learned projection',feature_shape=list(x.shape),dimension=768))
    print('Saved three prototype sets:',a.out_dir)

if __name__=='__main__': main()
