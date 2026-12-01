"""숫자 벡터는 손실·검색의 경계만 검사합니다. 가상 이미지 학습은 하지 않습니다."""

import math

import torch

from hcgan.spatial.scn.anti_collapse import Improved, feature_metrics, pair_loss, variance_loss
from hcgan.spatial.scn.stage1 import ContrastiveQueue, Stage1MVSCN


def test_same_id_exclusion():
    q = ContrastiveQueue()
    q.push(torch.ones(3), "same")
    q.push(torch.zeros(3), "other")
    assert q.negatives("cpu", "same").shape[0] == 1
    z = torch.ones(4, 3, requires_grad=True)
    loss, info = pair_loss(z, ["a", "a", "b", "b"], [0, 1, 0, 1])
    assert abs(float(loss.detach()) - math.log(3)) < 1e-6
    assert info["negative_count"] == 2
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_no_negative_or_self_positive():
    z = torch.randn(2, 3, requires_grad=True)
    loss, _ = pair_loss(z, ["a", "a"], [0, 0])
    assert loss == 0
    loss, _ = pair_loss(z, ["a", "a"], [0, 1])
    assert loss == 0


def test_collapse_and_separation():
    ids = ["a", "a", "b", "b"]
    views = [0, 1, 0, 1]
    m = feature_metrics(torch.ones(4, 2), ids, ["x"] * 4, views)
    assert m["normalized_std"] == 0 and m["effective_rank"] == 0
    m = feature_metrics(
        torch.tensor([[1.0, 0], [1.0, 0], [0, 1.0], [0, 1.0]]), ids, ["x"] * 4, views
    )
    assert m["gap"] > 0.9 and m["all_top1"] == 1


def test_variance_products_and_scale():
    z = torch.tensor([[1.0, 0], [1.0, 0], [1.0, 0.1], [1.0, 0.1]], requires_grad=True)
    assert variance_loss(z, ["a"] * 4) == 0
    a = variance_loss(z, ["a", "a", "b", "b"])
    b = variance_loss(z * 10, ["a", "a", "b", "b"])
    assert torch.allclose(a, b)
    a.backward()
    assert z.grad.abs().sum() > 0


def test_new_projection_roundtrip():
    c = {"contrastive": True, "roi_input": False, "coordinate_input": False}
    model = Improved(c, "a2")
    copy = Improved(c, "a2")
    copy.load_state_dict(model.state_dict(), strict=True)
    old = Stage1MVSCN(**c)
    old.load_state_dict(old.state_dict(), strict=True)


def test_pooling_actual_rgb():
    """grid/avgmax 차원은 실제 5시점 RGB에서 확인합니다. 임의 RGB를 만들지 않습니다."""
    from pathlib import Path

    import pytest

    from hcgan.spatial.scn.data import SpatialDataset
    from hcgan.spatial.scn.stage1 import forward_stage1

    if not Path("artifacts/spatial/scn/fixture_448_v2/state.json").exists():
        pytest.skip("real fixture not connected")
    data = SpatialDataset("artifacts/spatial/scn/fixture_448_v2", "train", roi_policy="none")
    for pooling in ("avgmax", "grid"):
        model = Improved(
            {"contrastive": True, "roi_input": False, "coordinate_input": False}, "a2", pooling
        ).eval()
        with torch.no_grad():
            result, _, _, _ = forward_stage1(model, data, 0, "cpu")
        assert torch.stack(result["view_projections"]).shape == (5, 64)


def test_queue_rng_serialization(tmp_path):
    """전체 학습 재개와 별도로 저장된 queue/torch RNG가 손실 없이 읽히는지 확인합니다."""
    q = ContrastiveQueue()
    q.push(torch.tensor([1.0, 2.0]), "a")
    q.push(torch.tensor([3.0, 4.0]), "b")
    with torch.random.fork_rng():
        state = torch.get_rng_state()
        expected = torch.rand(3)
        path = tmp_path / "state.pt"
        torch.save({"queue": q.bank, "rng": state}, path)
        restored = torch.load(path, weights_only=False)
        new = ContrastiveQueue()
        new.bank = restored["queue"]
        assert torch.equal(q.negatives("cpu", "a"), new.negatives("cpu", "a"))
        torch.set_rng_state(restored["rng"])
        assert torch.equal(torch.rand(3), expected)


def test_late_representation_gate():
    """초기 Mask AP 최대화가 아닌 재붕괴 방지 조건을 확인합니다."""
    from hcgan.spatial.scn.anti_collapse import representation_gate

    value = {
        "auprc": 0.001,
        "representation": {
            "normalized_std": 0.05,
            "gap": 0.2,
            "same_category_gap": 0.01,
            "all_top1": 0.3,
            "all_random_top1": 0.02,
        },
    }
    assert representation_gate(value, 0.01)
    value["representation"]["normalized_std"] = 0.0001
    assert not representation_gate(value, 0.01)
