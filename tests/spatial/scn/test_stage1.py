"""Stage 1 모델의 구조적 조건 제거와 손실 경계를 검사합니다. 숫자 Tensor는 Shape 확인에만 씁니다."""

import pytest
import torch

from hcgan.spatial.scn.stage1 import (
    ContrastiveQueue,
    Stage1MVSCN,
    contrastive_loss,
    masked_patches,
    stage1_losses,
)


def views(roi=True):
    for _ in range(5):
        view = {"image": torch.rand(1, 3, 448, 448)}
        if roi:
            view["roi"] = torch.ones(1, 1, 448, 448)
        yield view


def labels():
    out = []
    for _ in range(5):
        mask = torch.zeros(1, 1, 448, 448)
        mask[:, :, 100:120, 110:130] = 1
        out.append(
            {
                "mask": mask,
                "mask_valid": True,
                "roi": torch.ones(1, 1, 448, 448),
                "roi_known": True,
            }
        )
    return out


def test_stage1_has_no_condition_modules():
    """Heatmap/조건 모듈이 구조적으로 없고, heat 입력 자체를 거부합니다."""
    model = Stage1MVSCN(base=8, max_channels=32)
    forbidden = [
        "heatmap_encoder",
        "heat_input_concat",
        "canonical_encoder",
        "morphology_encoder",
        "category_embedding",
        "defect_type",
    ]
    names = [n for n, _ in model.named_modules()] + [n for n, _ in model.named_parameters()]
    for module in forbidden:
        assert not any(module in n for n in names), module
    result = model(views())
    assert len(result["views"]) == 5
    assert result["views"][0]["mask_logits"].shape == (1, 1, 448, 448)
    with pytest.raises(ValueError, match="image/roi"):
        model(iter([{"image": torch.rand(1, 3, 448, 448), "heat": torch.rand(1, 5, 64, 64)}] * 5))


def test_stage1_gradient_flows_only_through_rgb_path():
    model = Stage1MVSCN(base=8, max_channels=32)
    result = model(views())
    total, terms = stage1_losses(result, labels(), {"mask": 1.0})
    total.backward()
    assert torch.isfinite(total) and float(terms["mask"].detach()) > 0
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize(
    "options",
    [
        {"view_embedding": True},
        {"fusion": "gated"},
        {"highres_skip": True},
        {"view_embedding": True, "fusion": "mean", "highres_skip": True},
    ],
)
def test_stage1_p1_p3_options(options):
    model = Stage1MVSCN(base=8, max_channels=32, **options)
    result = model(views())
    assert result["views"][0]["mask_logits"].shape == (1, 1, 448, 448)


def test_stage1_roi_head_requires_no_roi_input():
    with pytest.raises(ValueError, match="roi_input"):
        Stage1MVSCN(roi_head=True, roi_input=True)
    model = Stage1MVSCN(base=8, max_channels=32, roi_input=False, roi_head=True)
    result = model(views(roi=False))
    assert result["views"][0]["roi_logits"].shape == (1, 1, 448, 448)


def test_stage1_recon_and_contrastive_heads():
    model = Stage1MVSCN(base=8, max_channels=32, recon_head=True, contrastive=True)
    result = model(views())
    assert result["views"][0]["recon"].shape == (1, 3, 448, 448)
    assert len(result["view_projections"]) == 5
    queue = ContrastiveQueue(size=4)
    loss0 = contrastive_loss(result["view_projections"], queue)
    assert float(loss0.detach()) == 0  # 큐가 비어 있으면 0
    queue.push(torch.rand(16))
    loss = contrastive_loss(result["view_projections"], queue)
    assert torch.isfinite(loss) and float(loss.detach()) > 0


def test_masked_patches_hides_and_marks():
    image = torch.rand(1, 3, 448, 448)
    masked, hidden = masked_patches(image, patch=32, ratio=0.25)
    assert masked.shape == image.shape and hidden.shape == (1, 1, 448, 448)
    assert 0 < float(hidden.mean()) < 1
    assert torch.all(masked[hidden.expand_as(masked).bool()] == 0)


def test_stage1_losses_reject_missing_recon_target():
    model = Stage1MVSCN(base=8, max_channels=32, recon_head=True)
    result = model(views())
    with pytest.raises(ValueError, match="recon"):
        stage1_losses(result, labels(), {"mask": 1.0, "recon": 1.0})
