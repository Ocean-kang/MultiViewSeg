"""Independent class-level alignment metrics and reusable mask prototypes."""
from .foscttm import prototype_foscttm
from .retrieval import prototype_retrieval
from .mnn import mnn_accuracy
from .evaluate import evaluate_similarity, evaluate_prototypes, FastMapping


def __getattr__(name):
    if name in {"prepare_visual_prototypes", "prepare_text_prototypes", "load_prototypes", "MaskPrototypes"}:
        from . import prototypes
        return getattr(prototypes, name)
    raise AttributeError(name)
