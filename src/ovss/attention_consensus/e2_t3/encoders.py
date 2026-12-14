"""The only new encoder backend: projected OpenAI CLIP-L/14 text features."""
import torch
import torch.nn.functional as F

MODELS = {
    'mpnet': 'sentence-transformers/all-mpnet-base-v2',
    'clip_vitl14': 'openai/clip-vit-large-patch14',
    'distilroberta': 'sentence-transformers/all-distilroberta-v1',
}

class CLIPText:
    def __init__(self, device):
        from transformers import CLIPTokenizer, CLIPTextModelWithProjection
        self.device = torch.device(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(MODELS['clip_vitl14'])
        self.model = CLIPTextModelWithProjection.from_pretrained(MODELS['clip_vitl14']).eval().to(self.device)
        if self.model.config.projection_dim != 768:
            raise ValueError('CLIP projection must be 768-D')

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
        x = self.model(**tokens).text_embeds.float()
        if x.ndim != 2 or x.shape[-1] != 768 or not torch.isfinite(x).all():
            raise RuntimeError('Invalid projected CLIP text features')
        return F.normalize(x, dim=-1).cpu()
