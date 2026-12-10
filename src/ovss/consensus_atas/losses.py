"""ATAS-inspired losses: only image-image teacher/student correspondence."""
import math
import torch
import torch.nn.functional as F


def contrastive(query, target, tau):
    if len(query) < 2 or tau <= 0:
        raise ValueError('Contrastive distillation needs batch >= 2 and positive temperature')
    return F.cross_entropy(query.float() @ target.float().T / tau,
                           torch.arange(len(query), device=query.device))


def selective_pool(q, z, tau=1., uniform=False):
    if tau <= 0:
        raise ValueError('tau_pool must be positive')
    scores = (q.float() * z[:, None].float()).sum(-1)
    w = torch.full_like(scores, 1. / scores.shape[1]) if uniform else (scores / tau).softmax(1)
    pooled = F.normalize((q.float() * w[..., None]).sum(1), dim=-1)
    return pooled, w


def affinity_loss(student, teacher, sample=0):
    if student.shape[:2] != teacher.shape[:2]:
        raise ValueError('LLD requires identical patch coordinates')
    if sample and sample < student.shape[1]:
        idx = torch.randperm(student.shape[1], device=student.device)[:sample]
        student, teacher = student[:, idx], teacher[:, idx]
    s, t = F.normalize(student.float(), dim=-1), F.normalize(teacher.float(), dim=-1)
    with torch.autocast(device_type=s.device.type, enabled=False):
        return F.mse_loss(s @ s.transpose(1, 2), t @ t.transpose(1, 2))


def pooling_stats(w, q):
    with torch.no_grad():
        entropy = -(w * w.clamp_min(1e-12).log()).sum(1)
        return {'entropy': entropy.mean().item(),
                'entropy_normalized': (entropy / max(math.log(w.shape[1]), 1e-12)).mean().item(),
                'effective_patches': entropy.exp().mean().item(),
                'effective_fraction': (entropy.exp() / w.shape[1]).mean().item(),
                'patch_diversity': (1 - q.mean(1).square().sum(-1)).mean().item()}
