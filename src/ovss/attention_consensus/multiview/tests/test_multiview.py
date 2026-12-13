import torch

from consensusalign.core import ConsensusAlign
from ovss.attention_consensus.multiview.dense_mapping import MultiViewDenseScorer
from ovss.attention_consensus.multiview.prepare_caption_views import (
    make_caption_permutation,
    split_caption_views,
)


def test_caption_views_are_permuted_not_averaged():
    n, dim = 7, 768
    raw = torch.randn(n, 5, dim)
    perm = make_caption_permutation(n, seed=1234)
    views = split_caption_views(raw, perm)
    assert len(views) == 5
    assert all(view.shape == (n, dim) for view in views)
    assert torch.equal(perm, make_caption_permutation(n, seed=1234))
    for row in range(n):
        selected = torch.stack([views[j][row] for j in range(5)]).float()
        expected = torch.nn.functional.normalize(raw[row].float(), dim=-1)[perm[row]]
        assert torch.allclose(selected, expected, atol=2e-4, rtol=2e-4)


def _dummy_consensus(num_text=3):
    dim = 768
    vision_names = [f"dinov2_b_head{i:02d}" for i in range(12)]
    text_names = [f"mpnet_caption{i:02d}" for i in range(num_text)]
    eye = torch.eye(dim)
    vision = {
        "order": vision_names,
        "means": {name: torch.zeros(1, dim) for name in vision_names},
        "factors": {name: eye.clone() for name in vision_names},
    }
    text = {
        "order": text_names,
        "means": {name: torch.zeros(1, dim) for name in text_names},
        "factors": {name: eye.clone() for name in text_names},
    }
    return ConsensusAlign({"vision": vision, "text": text, "bridge": eye.clone(), "seed": 0})


def test_uniform_score_fusion_matches_mean_of_native_maps():
    torch.manual_seed(7)
    model = _dummy_consensus(num_text=2)
    class_features = torch.randn(6, 768)
    patches = torch.randn(2, 5, 768)
    scorer = MultiViewDenseScorer(model, class_features, "cpu", fusion_mode="fused")
    actual = scorer.score(patches)

    flat = patches.reshape(-1, 768)
    manual = []
    for vision_name in model.state["vision"]["order"]:
        for text_name in model.state["text"]["order"]:
            manual.append(model.interface(vision_name, text_name).similarity(flat, class_features))
    expected = torch.stack(manual).mean(0).reshape(2, 5, 6)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_head_and_caption_diagnostic_modes_select_correct_mapping_groups():
    torch.manual_seed(9)
    model = _dummy_consensus(num_text=3)
    class_features = torch.randn(4, 768)
    patches = torch.randn(1, 3, 768)
    head = "dinov2_b_head04"
    caption = "mpnet_caption02"

    head_scorer = MultiViewDenseScorer(
        model, class_features, "cpu", fusion_mode="head", vision_view=head
    )
    assert head_scorer.mapping_count == 3
    caption_scorer = MultiViewDenseScorer(
        model, class_features, "cpu", fusion_mode="caption", text_view=caption
    )
    assert caption_scorer.mapping_count == 12
    mapping_scorer = MultiViewDenseScorer(
        model, class_features, "cpu", fusion_mode="mapping", vision_view=head, text_view=caption
    )
    assert mapping_scorer.mapping_count == 1
    assert head_scorer.score(patches).shape == (1, 3, 4)
    assert caption_scorer.score(patches).shape == (1, 3, 4)
    assert mapping_scorer.score(patches).shape == (1, 3, 4)


def test_e2_mean_caption_baseline_uses_same_equal_fusion_path():
    torch.manual_seed(12)
    model = _dummy_consensus(num_text=1)
    class_features = torch.randn(5, 768)
    patches = torch.randn(1, 4, 768)
    scorer = MultiViewDenseScorer(model, class_features, "cpu", fusion_mode="fused")
    assert scorer.mapping_count == 12
    assert scorer.score(patches).shape == (1, 4, 5)
