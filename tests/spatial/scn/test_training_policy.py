"""Checkpoint 정책·단계 가중치·Conditional 확장의 경계 조건을 검사합니다."""

import torch

from hcgan.spatial.scn.conditional import ConditionalSpatialHead, prior_proposal
from hcgan.spatial.scn.training import (
    disk_precheck,
    effective_weights,
    prune_interval_checkpoints,
)


def test_effective_weights_staged_schedule():
    base = {"mask": 1.0, "dice": 1.0, "spatial": 0.2, "visibility": 0.2}
    schedule = [{"until": 150, "override": {"spatial": 0.0, "visibility": 0.0}}]
    early = effective_weights(base, schedule, 0)
    assert early["spatial"] == 0.0 and early["visibility"] == 0.0 and early["mask"] == 1.0
    late = effective_weights(base, schedule, 150)
    assert late == base
    assert effective_weights(base, None, 0) == base


def test_prune_interval_checkpoints_keeps_last_n(tmp_path):
    for step in range(2, 12, 2):
        (tmp_path / f"checkpoint_{step:06}.pt").write_bytes(b"x")
    (tmp_path / "checkpoint.pt").write_bytes(b"latest")
    (tmp_path / "checkpoint_best.pt").write_bytes(b"best")
    removed = prune_interval_checkpoints(tmp_path, 3)
    assert len(removed) == 2
    remaining = sorted(p.name for p in tmp_path.glob("checkpoint_*.pt"))
    assert remaining == [
        "checkpoint_000006.pt",
        "checkpoint_000008.pt",
        "checkpoint_000010.pt",
        "checkpoint_best.pt",
    ]
    assert (tmp_path / "checkpoint.pt").exists()


def test_disk_precheck_blocks_when_full(tmp_path):
    assert disk_precheck(tmp_path, 1) > 0
    import pytest

    with pytest.raises(ValueError, match="공간"):
        disk_precheck(tmp_path, 10**12)


def test_conditional_head_shapes_and_guards():
    """숫자 Tensor로 Shape/경계만 확인합니다. 생성 품질이나 물리 대응을 검증하지 않습니다."""
    head = ConditionalSpatialHead(channels=8, latent_dim=4)
    features = torch.rand(1, 5, 8, 14, 14)
    prior = torch.rand(1, 5, 5, 64, 64)
    out = head(features, prior, defect_class_ids=torch.tensor([7]), z=torch.rand(1, 4))
    assert len(out["views"]) == 5
    assert out["views"][0]["mask_logits"].shape == (1, 1, 448, 448)
    assert out["views"][0]["spatial_logits"].shape == (1, 1, 64, 64)
    assert out["supervision"] == "NONE_NORMAL_PLACEMENT_GT_UNAVAILABLE"
    import pytest

    with pytest.raises(ValueError, match="불량 ID"):
        head(features, prior, defect_class_ids=torch.tensor([112]))
    with pytest.raises(ValueError, match="prior"):
        head(features, torch.rand(1, 5, 64, 64))


def test_prior_proposal_marks_unverified():
    heat = torch.zeros(5, 64, 64)
    heat[0] = 0.9
    heat[1] = 1.0
    out = prior_proposal(heat)
    assert out["proposal"].shape == (64, 64) and out["proposal"].any()
    assert out["physical_correspondence"] == "UNVERIFIED"
