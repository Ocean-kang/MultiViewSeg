from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign
from consensusalign._wp.linalg import center_and_normalize
from ovss.dino_backend import DINOv2Reg
from ovss.inference import OVSSPredictor


class MultiViewDenseScorer:
    """Uniform score-level fusion over selected NativeMap interfaces.

    For each visual view h, all selected W_hj matrices are concatenated along
    their output dimension and applied in one GEMM. This is algebraically
    identical to applying every native map separately, while avoiding 60
    separate patch-to-768 GEMMs per crop.
    """

    def __init__(
        self,
        model: ConsensusAlign,
        text_features: torch.Tensor,
        device: str,
        fusion_mode: str = "fused",
        vision_view: str | None = None,
        text_view: str | None = None,
    ):
        self.device = torch.device(device)
        self.model = model
        self.vision_names = list(model.state["vision"]["order"])
        self.text_names = list(model.state["text"]["order"])
        if len(self.vision_names) != 12:
            raise ValueError(f"E2-Cx expects 12 visual views, found {len(self.vision_names)}")
        if len(self.text_names) not in (1, 2, 3, 5):
            raise ValueError(f"Expected the E2 mean-caption baseline (1 text view) or E2-C2/C3/C5 (2/3/5 views); found {len(self.text_names)}")
        if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2 or text_features.shape[1] != 768:
            raise ValueError("MPNet class prototypes must have shape [num_classes,768]")
        self.text_features = text_features.to(self.device).float()
        self.fusion_mode = fusion_mode

        if fusion_mode == "fused":
            self.selected_vision = self.vision_names
            self.selected_text = self.text_names
        elif fusion_mode == "head":
            if vision_view not in self.vision_names:
                raise ValueError(f"--vision-view must be one of {self.vision_names}")
            self.selected_vision = [vision_view]
            self.selected_text = self.text_names
        elif fusion_mode == "caption":
            if text_view not in self.text_names:
                raise ValueError(f"--text-view must be one of {self.text_names}")
            self.selected_vision = self.vision_names
            self.selected_text = [text_view]
        elif fusion_mode == "mapping":
            if vision_view not in self.vision_names or text_view not in self.text_names:
                raise ValueError("mapping mode requires valid --vision-view and --text-view")
            self.selected_vision = [vision_view]
            self.selected_text = [text_view]
        else:
            raise ValueError("fusion_mode must be fused, head, caption or mapping")

        self.text_centered = {}
        for name in self.text_names:
            mean_y = model.state["text"]["means"][name].to(self.device).float()
            self.text_centered[name] = center_and_normalize(self.text_features, mean_y)

        # Native matrices are constant for the entire evaluation. Precompute
        # one concatenated W_hj bank per selected head instead of rebuilding
        # A_h @ W_bridge @ B_j.T for every image crop/batch.
        self.native_by_vision = {}
        for vision_name in self.selected_vision:
            interfaces = [model.interface(vision_name, text_name) for text_name in self.selected_text]
            self.native_by_vision[vision_name] = {
                "mean_x": interfaces[0].mean_x.to(self.device).float(),
                "weights_cat": torch.cat(
                    [item.weight.to(self.device).float() for item in interfaces], dim=1
                ),
            }
        self.mapping_count = len(self.selected_vision) * len(self.selected_text)

    @torch.inference_mode()
    def score(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.ndim != 3 or patches.shape[-1] != 768:
            raise ValueError(f"Expected raw patch features [B,P,768], got {tuple(patches.shape)}")
        batch, patch_count, dim = patches.shape
        flat = patches.reshape(-1, dim).float()
        score_sum = torch.zeros(
            (flat.shape[0], self.text_features.shape[0]), device=self.device, dtype=torch.float32
        )
        mapping_count = 0

        for vision_name in self.selected_vision:
            native = self.native_by_vision[vision_name]
            # Each W_hj remains its own native mapping. Concatenation is only a
            # batched application optimization; scores are still fused after
            # each mapped feature is independently normalized and compared.
            centered_patches = center_and_normalize(flat, native["mean_x"])
            mapped = (centered_patches @ native["weights_cat"]).reshape(
                flat.shape[0], len(self.selected_text), dim
            )
            for view_index, text_name in enumerate(self.selected_text):
                mapped_view = F.normalize(mapped[:, view_index, :], dim=-1)
                score_sum += mapped_view @ self.text_centered[text_name].T
                mapping_count += 1

        if mapping_count != self.mapping_count:
            raise RuntimeError(f"Expected {self.mapping_count} native mappings, applied {mapping_count}")
        return (score_sum / float(mapping_count)).reshape(batch, patch_count, -1)


class MultiViewOVSSPredictor(OVSSPredictor):
    """Reuse OVSSPredictor's sliding-window geometry with a 12xK dense scorer."""

    def __init__(
        self,
        consensus_checkpoint: str | Path,
        text_features_path: str | Path,
        device: str = "cuda:0",
        hub_repo: str = "facebookresearch/dinov2",
        model_name: str = "dinov2_vitb14_reg",
        fusion_mode: str = "fused",
        vision_view: str | None = None,
        text_view: str | None = None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.consensus = ConsensusAlign.load(consensus_checkpoint)
        text_features = torch.load(text_features_path, map_location="cpu", weights_only=True)
        self.encoder = DINOv2Reg(self.device, hub_repo=hub_repo, model_name=model_name)
        self.scorer = MultiViewDenseScorer(
            self.consensus,
            text_features,
            str(self.device),
            fusion_mode=fusion_mode,
            vision_view=vision_view,
            text_view=text_view,
        )
        self.num_classes = int(text_features.shape[0])

    @torch.inference_mode()
    def score_crops(self, crop_batch: torch.Tensor, attention_weight: float = 0.0):
        # E2-C5 v1 deliberately uses only raw patch transfer. No attention
        # localization, class-conditioned head selection or PAMR is applied.
        patches, _ = self.encoder.encode(crop_batch, need_attention=False)
        scores = self.scorer.score(patches)
        grid = int(math.sqrt(scores.shape[1]))
        if grid * grid != scores.shape[1]:
            raise RuntimeError(f"Expected square patch grid, got {scores.shape[1]} tokens")
        scores = scores.transpose(1, 2).reshape(-1, self.num_classes, grid, grid)
        return F.interpolate(scores, size=(448, 448), mode="bilinear", align_corners=False).float()
