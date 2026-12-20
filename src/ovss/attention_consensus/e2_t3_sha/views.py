import contextlib
import torch
from .sha import pool

@torch.inference_mode()
def encode_views(model, attention_module, images: torch.Tensor, device: torch.device, dense=False):
    """Return [B, 2+H, D]: mean-patch, CLS-only, then CLS-attention pooled heads."""
    captured = []

    def capture_input(module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("Could not capture final DINOv2 attention input")
        captured.append(inputs[0].detach())

    hook = attention_module.register_forward_pre_hook(capture_input)
    try:
        amp = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp:
            output = model.forward_features(images.to(device, non_blocking=True))
    finally:
        hook.remove()

    if not isinstance(output, dict):
        raise RuntimeError("DINOv2 forward_features must return a dictionary")
    if "x_norm_patchtokens" not in output or "x_norm_clstoken" not in output:
        raise RuntimeError(
            "Expected x_norm_patchtokens and x_norm_clstoken from DINOv2 forward_features"
        )
    patches = output["x_norm_patchtokens"].float()
    cls = output["x_norm_clstoken"].float()
    if patches.ndim != 3 or patches.shape[-1] != 768 or cls.shape != (len(images), 768):
        raise RuntimeError(
            f"Unexpected DINOv2 feature shapes: cls={tuple(cls.shape)}, patches={tuple(patches.shape)}"
        )
    if not captured:
        raise RuntimeError("Final attention pre-hook did not fire")

    x = captured[-1]
    batch, token_count, hidden_dim = x.shape
    num_heads = int(attention_module.num_heads)
    if hidden_dim != 768 or hidden_dim % num_heads:
        raise RuntimeError(f"Invalid attention dimensions: hidden={hidden_dim}, heads={num_heads}")
    head_dim = hidden_dim // num_heads

    qkv_layer = attention_module.qkv

    # Frozen feature extraction: disable autograd for QKV projection.
    with torch.no_grad():
        qkv = qkv_layer(x.to(dtype=qkv_layer.weight.dtype))
    qkv = qkv.reshape(batch, token_count, 3, num_heads, head_dim)
    q, k, _ = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)

    prefix_tokens = token_count - patches.shape[1]
    if prefix_tokens < 1:
        raise RuntimeError(
            f"Invalid DINOv2 prefix-token count {prefix_tokens}; patch count={patches.shape[1]}"
        )
    keys = k[:, :, prefix_tokens:].float()
    if num_heads != 12 or head_dim != 64:
        raise ValueError("Expected DINOv2-B")
    if dense:
        return patches, keys
    scale = float(getattr(attention_module, "scale", head_dim ** -0.5))
    cls_query = q[:, :, 0:1, :].float()
    logits = torch.matmul(cls_query, k.float().transpose(-2, -1)).squeeze(2) * scale

    # Softmax is explicitly restricted to real patch keys. CLS and register tokens are excluded.
    patch_attention = torch.softmax(logits[:, :, prefix_tokens:], dim=-1)
    if patch_attention.shape[-1] != patches.shape[1]:
        raise RuntimeError("CLS-to-patch attention and patch-token counts do not match")

    head_features = pool(patch_attention, keys, patches)

    # Match the existing ovss.extract_dino448.py pooling for the primary E0:
    # mean(x_norm_patchtokens), stored before row-wise L2 normalization.
    global_mean_patch = patches.mean(dim=1)
    # Keep CLS-only as a separate, explicitly named auxiliary control.
    global_cls = cls
    return torch.cat(
        [global_mean_patch.unsqueeze(1), global_cls.unsqueeze(1), head_features], dim=1
    ).to(dtype=torch.float16).cpu()


