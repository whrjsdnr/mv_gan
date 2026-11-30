"""448 모델의 Shape/Gradient만 검증하는 수치 Tensor 시험입니다. 가짜 데이터셋을 만들지 않습니다."""

import copy

import pytest
import torch

from hcgan.spatial.scn.losses import spatial_losses
from hcgan.spatial.scn.model import MVSCN, HeatmapEncoder, ImageSpatialEncoder, MorphologyEncoder


def views():
    """5개 독립 수치 Tensor를 필요할 때 읽는 iterator를 반환합니다."""
    for j in range(5):
        yield {
            "image": torch.full((1, 3, 448, 448), 0.2 + j * 0.1),
            "roi": torch.ones(1, 1, 448, 448),
            "heat": torch.zeros(1, 5, 64, 64),
        }


def labels():
    result = []
    for _ in range(5):
        mask = torch.zeros(1, 1, 448, 448)
        mask[:, :, 200:220, 210:230] = 1
        target = torch.zeros(1, 1, 64, 64)
        target[:, :, 28:32, 30:34] = 1
        roi = torch.zeros_like(mask)
        roi[:, :, 20:428, 20:428] = 1
        result.append(
            {
                "mask": mask,
                "roi": roi,
                "mask_valid": True,
                "spatial_target": target,
                "spatial_valid": True,
                "visibility": 1.0,
                "visibility_valid": True,
                "coordinates": torch.tensor([[0.5, 0.5, 0.05, 0.05]]),
                "coordinate_valid": True,
                "morphology": torch.ones(1, 10) * 0.1,
                "morphology_valid": True,
                "roi_valid": True,
            }
        )
    return result


def test_448_five_view_shapes_and_skip_detail():
    model = MVSCN(base=8, max_channels=32, gradient_checkpointing=True)
    result = model(views(), torch.tensor([1]))
    assert [v["mask_logits"].shape for v in result["views"]] == [(1, 1, 448, 448)] * 5
    assert result["tokens"].shape == (1, 5, 32) and result["common"].shape == (1, 32)
    assert result["views"][0]["coordinates"].shape == (1, 4)
    encoder = ImageSpatialEncoder(8, 32)
    rgb = torch.zeros(1, 3, 448, 448)
    roi = torch.ones(1, 1, 448, 448)
    baseline = encoder(rgb, roi)[0]
    rgb[:, :, 201, 203] = 1
    detail = encoder(rgb, roi)[0]
    assert (detail - baseline)[:, :, 201, 203].abs().sum() > 0
    assert [x.shape[-1] for x in encoder(rgb, roi)] == [448, 224, 112, 56, 28, 14]


@pytest.mark.parametrize("mode", ["none", "mean", "max", "concat", "gated"])
def test_fusion_modes_are_configurable(mode):
    model = MVSCN(
        base=8, max_channels=32, fusion=mode, decoder_mode="probe", attention=mode == "gated"
    )
    with torch.no_grad():
        out = model(views(), torch.tensor([0]))
    assert out["common"].shape == (1, 32) and out["views"][4]["spatial_logits"].shape == (
        1,
        1,
        448,
        448,
    )


def test_sequential_dense_gradients_match_but_detach_does_not():
    """별도 forward를 순차 실행해도 graph를 유지해야 공동 손실과 같은 Gradient를 얻습니다."""
    model = MVSCN(base=8, max_channels=32, decoder_mode="probe", fusion="mean")
    cloned = copy.deepcopy(model)
    a = model(views(), torch.tensor([1]), execution="sequential")
    a["views"][0]["mask_logits"].mean().backward()
    b = cloned(views(), torch.tensor([1]), execution="dense")
    b["views"][0]["mask_logits"].mean().backward()
    torch.testing.assert_close(
        a["views"][0]["mask_logits"], b["views"][0]["mask_logits"], rtol=2e-4, atol=1e-5
    )
    torch.testing.assert_close(
        model.image_encoder.stem[0].weight.grad,
        cloned.image_encoder.stem[0].weight.grad,
        rtol=3e-4,
        atol=2e-5,
    )
    detached = copy.deepcopy(cloned)
    detached.zero_grad(set_to_none=True)
    d = detached(views(), torch.tensor([1]), detach_common=True)
    d["views"][0]["mask_logits"].mean().backward()
    assert not torch.allclose(
        model.image_encoder.stem[0].weight.grad,
        detached.image_encoder.stem[0].weight.grad,
        rtol=1e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "key",
    ["mask", "dice", "spatial", "visibility", "coordinate", "morphology", "roi", "consistency"],
)
def test_each_loss_has_finite_nonzero_gradient(key):
    model = MVSCN(base=8, max_channels=32, decoder_mode="probe")
    result = model(views(), torch.tensor([0]))
    loss, _ = spatial_losses(
        result,
        labels(),
        {key: 1.0},
        coordinate_supervision="verified",
        approximate_consistency=True,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )


def test_unknown_labels_have_no_supervised_gradient():
    model = MVSCN(base=8, max_channels=32, decoder_mode="probe")
    result = model(views(), torch.tensor([0]))
    target = labels()
    for frame in target:
        for key in [
            "mask_valid",
            "spatial_valid",
            "visibility_valid",
            "coordinate_valid",
            "morphology_valid",
            "roi_valid",
        ]:
            frame[key] = False
    loss, _ = spatial_losses(result, target)
    assert float(loss.detach()) == 0
    loss.backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.parameters())
    with pytest.raises(ValueError, match="좌표"):
        spatial_losses(result, target, {"coordinate": 1})
    with pytest.raises(ValueError, match="approximate"):
        spatial_losses(result, target, {"consistency": 1})


@pytest.mark.parametrize("mode", ["concat", "cnn", "multiscale"])
def test_heatmap_and_morphology_encoders(mode):
    h = HeatmapEncoder(32, mode)
    assert h(torch.zeros(1, 5, 64, 64), (14, 14)).shape == (1, 32, 14, 14)
    for morph in ["none", "mlp", "mask"]:
        encoder = MorphologyEncoder(32, morph)
        assert encoder(torch.zeros(1, 10), torch.ones(1, 1, 64, 64), torch.tensor([4])).shape == (
            1,
            32,
        )
    with pytest.raises(ValueError, match="불량 ID"):
        encoder(torch.zeros(1, 10), torch.ones(1, 1, 64, 64), torch.tensor([111]))


@pytest.mark.parametrize(
    "options",
    [
        {"highres_skip": True},
        {"defect_branch": True},
        {"deep_supervision": True},
        {"highres_skip": True, "defect_branch": True, "deep_supervision": True},
    ],
)
def test_decoder_ablation_options_keep_448_contract(options):
    """ablation 옵션은448 출력 계약을 바꾸지 않고 보조 logit만 추가합니다."""
    model = MVSCN(base=8, max_channels=32, **options)
    result = model(views(), torch.tensor([2]))
    view = result["views"][0]
    assert view["mask_logits"].shape == (1, 1, 448, 448)
    if options.get("deep_supervision"):
        assert [a.shape[-2:] for a in view["aux_mask_logits"]] == [(56, 56), (112, 112)]
        loss, terms = spatial_losses(
            result, labels(), {"mask": 1.0}, options={"deep_supervision_weight": 0.5}
        )
        assert float(terms["deep_supervision"].detach()) > 0
        loss.backward()
    else:
        assert view["aux_mask_logits"] == []


@pytest.mark.parametrize(
    "options",
    [
        {"mask": {"type": "bce", "pos_weight": 118.358}},
        {"mask": {"type": "focal", "gamma": 2.0, "alpha": 0.25}},
        {"mask": {"type": "bce", "pos_weight": 118.358}, "region": {"type": "tversky"}},
        {"region": {"type": "tversky", "alpha": 0.3, "beta": 0.7}},
    ],
)
def test_loss_variants_have_finite_gradients(options):
    """Weighted BCE/Focal/Tversky 변형도 실제 그래프에서 유한한 Gradient를 가집니다."""
    model = MVSCN(base=8, max_channels=32, decoder_mode="probe")
    result = model(views(), torch.tensor([0]))
    loss, terms = spatial_losses(result, labels(), {"mask": 1.0, "dice": 1.0}, options=options)
    assert torch.isfinite(loss) and float(terms["mask"].detach()) > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_loss_options_reject_extreme_or_invalid_values():
    model = MVSCN(base=8, max_channels=32, decoder_mode="probe")
    result = model(views(), torch.tensor([0]))
    with pytest.raises(ValueError, match="pos_weight"):
        spatial_losses(result, labels(), {"mask": 1.0}, options={"mask": {"pos_weight": 0}})
    with pytest.raises(ValueError, match="pos_weight"):
        spatial_losses(result, labels(), {"mask": 1.0}, options={"mask": {"pos_weight": 10001}})
    with pytest.raises(ValueError, match="mask loss"):
        spatial_losses(result, labels(), {"mask": 1.0}, options={"mask": {"type": "unknown"}})
    with pytest.raises(ValueError, match="region loss"):
        spatial_losses(result, labels(), {"dice": 1.0}, options={"region": {"type": "unknown"}})


def test_empty_mask_dice_and_tversky_push_probability_down():
    """빈 정답 마스크는 영역 손실이 예측 확률을0으로 누르는 항이 됨을 수치로 확인합니다."""
    from hcgan.spatial.scn.losses import region_overlap_loss

    prob = torch.full((1, 1, 8, 8), 0.5, requires_grad=True)
    empty = torch.zeros(1, 1, 8, 8)
    for options in [{"type": "dice"}, {"type": "tversky", "alpha": 0.3, "beta": 0.7}]:
        loss = region_overlap_loss(prob, empty, options).mean()
        assert float(loss.detach()) > 0
        loss.backward()
        assert (prob.grad > 0).all()
        prob.grad = None
