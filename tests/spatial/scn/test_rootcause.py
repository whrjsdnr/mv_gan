"""진단 손실의 Gradient/UNKNOWN과 동점 확률의 PR 계산을 검증합니다."""

import numpy as np
import pytest
import torch

from hcgan.spatial.scn.debug_losses import PRESETS, segmentation_loss
from hcgan.spatial.scn.rootcause import pr_curve


@pytest.mark.parametrize("kind", PRESETS)
def test_loss_gradients_and_unknown(kind):
    """숫자 Tensor는 경계/미분 단위검사에만 사용하며 학습 표본으로 쓰지 않습니다."""
    z = torch.tensor([[-80.0, 0.0, 80.0, -2.0]], requires_grad=True)
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, True, False]])
    value = segmentation_loss(z, y, valid, kind=kind, pos_weight=3.0)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(z.grad).all()
    assert z.grad[0, 1] < 0
    assert z.grad[0, 3] == 0
    z.grad.zero_()
    segmentation_loss(z, y, torch.zeros_like(valid), kind=kind, pos_weight=3.0).backward()
    assert not z.grad.any()


def test_empty_is_not_unknown():
    """관측된 빈 정답에는 거짓 양성 억제 gradient가 있고 UNKNOWN에는 없습니다."""
    z = torch.zeros(1, 4, requires_grad=True)
    segmentation_loss(z, torch.zeros_like(z), kind="bce").backward()
    assert (z.grad > 0).all()


def test_ap_ties_are_order_invariant():
    """동점 픽셀의 순서가 AP를 부풀리지 않아야 합니다."""
    s = np.array([0.5, 0.5, 0.5, 0.5])
    for y in [np.array([1, 0, 0, 0]), np.array([0, 0, 0, 1])]:
        assert pr_curve(s, y)["average_precision"] == 0.25
    assert pr_curve(np.array([0.9, 0.1]), np.array([1, 0]))["average_precision"] == 1


def test_unknown_nonfinite_is_excluded():
    """UNKNOWN 값은 정답이 아니므로 그 영역의 NaN이 유효 손실을 오염시키지 않습니다."""
    z = torch.tensor([float("nan")], requires_grad=True)
    value = segmentation_loss(z, torch.zeros_like(z), torch.tensor([False]), kind="dice")
    assert value.item() == 0
    value.backward()
    assert z.grad.item() == 0


def test_invalid_hyperparameters_rejected():
    """설정 실수로 음수 지수나 음수 FP/FN 가중치를 넣으면 명시적으로 실패합니다."""
    with pytest.raises(ValueError):
        segmentation_loss(torch.zeros(1), torch.zeros(1), kind="focal", gamma=-1)


def test_existing_trainer_preset_selectable():
    """기존5시점 손실 진입점에서도 설정으로 새 조합을 선택하고 중복 Dice를 막습니다."""
    from hcgan.spatial.scn.losses import spatial_losses

    z = torch.zeros(1, 1, 4, 4, requires_grad=True)
    # 단위 검사 목적의 숫자 Shape이며 실제 데이터 학습에는 사용하지 않습니다.
    pred = {
        "mask_logits": z,
        "spatial_logits": z,
        "visibility_logit": z.mean((1, 2, 3)),
        "coordinates": z.new_zeros(1, 4),
        "morphology": z.new_zeros(1, 10),
    }
    label = {
        "mask": z.detach().clone(),
        "mask_valid": True,
        "spatial_target": z.new_zeros(1, 1, 64, 64),
        "spatial_valid": False,
        "visibility": 0.0,
        "visibility_valid": False,
        "coordinates": z.new_zeros(1, 4),
        "coordinate_valid": False,
        "morphology": z.new_zeros(1, 10),
        "morphology_valid": False,
        "roi": z.new_ones(1, 1, 4, 4),
        "roi_valid": False,
    }
    result = {"views": [pred] * 5, "tokens": z.mean().expand(1, 5, 8)}
    value, _ = spatial_losses(
        result,
        [label] * 5,
        weights={"mask": 1, "dice": 0},
        options={"preset": "weighted_bce_dice", "pos_weight": 3.0},
    )
    value.backward()
    assert torch.isfinite(z.grad).all()
    with pytest.raises(ValueError, match="중복"):
        spatial_losses(
            result,
            [label] * 5,
            weights={"mask": 1, "dice": 1},
            options={"preset": "weighted_bce_dice", "pos_weight": 3.0},
        )


def test_evaluate_forwards_loss_config(monkeypatch):
    """Validation도 학습에서 선택한 손실 설정을 받아야 합니다. 픽셀 성능 수치는 별개입니다."""
    from hcgan.spatial.scn import training

    calls = []

    class Model:
        training = True

        def eval(self):
            self.training = False

        def train(self, value):
            self.training = value

    class Dataset:
        def __init__(self):
            self.products = [{"product_id": "unit-shape-only"}]
            self.split = "internal_validation"

    pred = {"mask_logits": torch.zeros(1, 1, 2, 2), "visibility_probability": torch.tensor([0.1])}
    label = {
        "mask_valid": True,
        "mask": torch.zeros(1, 1, 2, 2),
        "visibility_valid": True,
        "visibility": 0.0,
    }
    monkeypatch.setattr(training, "forward_product", lambda *a: ({"views": [pred]}, [label]))

    def configured_loss(result, labels, weights=None, options=None):
        calls.append((weights, options))
        return torch.tensor(3.0), {}

    monkeypatch.setattr(training, "spatial_losses", configured_loss)
    weights = {"mask": 1.0, "dice": 0.0}
    options = {"preset": "focal"}
    r = training.evaluate(Model(), Dataset(), weights=weights, options=options)
    assert calls == [(weights, options)]
    assert r["loss"] == 3.0


def test_spatial_target_policy_respects_mask_validity():
    """원본 support와448 mask 격자를 명시적으로 구분하고 소실 시점은 UNKNOWN으로 제외합니다."""
    from hcgan.spatial.scn.losses import spatial_losses

    z = torch.ones(1, 1, 4, 4, requires_grad=True)
    mask = torch.zeros_like(z)
    mask[..., 3, 3] = 1
    pred = {
        "mask_logits": z,
        "spatial_logits": z,
        "visibility_logit": z.mean((1, 2, 3)),
        "coordinates": z.new_zeros(1, 4),
        "morphology": z.new_zeros(1, 10),
    }
    label = {
        "mask": mask,
        "mask_valid": True,
        "spatial_target": z.new_zeros(1, 1, 64, 64),
        "spatial_valid": True,
        "visibility": 0.0,
        "visibility_valid": False,
        "coordinates": z.new_zeros(1, 4),
        "coordinate_valid": False,
        "morphology": z.new_zeros(1, 10),
        "morphology_valid": False,
        "roi": z.new_ones(1, 1, 4, 4),
        "roi_valid": False,
    }
    result = {"views": [pred] * 5, "tokens": z.mean().expand(1, 5, 8)}
    a, _ = spatial_losses(
        result,
        [label] * 5,
        weights={"spatial": 1},
        options={"spatial_target_policy": "native_presence"},
    )
    b, _ = spatial_losses(
        result,
        [label] * 5,
        weights={"spatial": 1},
        options={"spatial_target_policy": "mask448_pool"},
    )
    assert b < a
    label["mask_valid"] = False
    c, _ = spatial_losses(
        result,
        [label] * 5,
        weights={"spatial": 1},
        options={"spatial_target_policy": "mask448_pool"},
    )
    assert c.item() == 0
    c.backward()
    assert not z.grad.any()


def test_data_version_guard(tmp_path):
    """작은 메타데이터만으로 prior 버전 변경 차단을 검사합니다. 학습 데이터를 생성하지 않습니다."""
    import json

    from hcgan.common import sha
    from hcgan.spatial.scn.rootcause import verify_data

    (tmp_path / "heatmaps").mkdir()
    (tmp_path / "state.json").write_text(
        json.dumps({"manifest_hash": "m", "taxonomy_sha256": "t", "crop_sha256": "c"})
    )
    (tmp_path / "data.sqlite").write_bytes(b"unit-metadata-only")
    prior = tmp_path / "heatmaps/manifest.json"
    prior.write_text("{}")
    ck = {
        "provenance": {
            "manifest_hash": "m",
            "taxonomy_hash": "t",
            "crop_hash": "c",
            "database_hash": sha(tmp_path / "data.sqlite"),
            "prior_hash": sha(prior),
        }
    }
    verify_data(ck, tmp_path)
    prior.write_text('{"version":2}')
    with pytest.raises(ValueError, match="prior_hash"):
        verify_data(ck, tmp_path)


def test_incremental_gate_stops_before_data_loading(tmp_path):
    """D0 미통과는 다음 모델/데이터 로딩 전에 즉시 중단해야 합니다."""
    from hcgan.spatial.scn.incremental import run

    report = tmp_path / "failed.json"
    report.write_text('{"passed":false}')
    with pytest.raises(ValueError, match="D0 실패"):
        run(tmp_path / "no-data", tmp_path, report, steps=1, seconds=1)
