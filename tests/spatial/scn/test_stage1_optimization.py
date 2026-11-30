"""Stage1 재평가의 임계값/평가 영역/시점 결합과 새 residual 경계를 검사합니다."""

import json

import numpy as np
import pytest
import torch

from hcgan.common import ROOT
from hcgan.spatial.scn.data import SpatialDataset
from hcgan.spatial.scn.stage1 import Stage1MVSCN
from hcgan.spatial.scn.stage1_review import Sweep


def test_sweep_counts_match_direct_float64_thresholds():
    """숫자 확률은 지표 경계 검사이며 학습 데이터가 아닙니다."""
    p = np.array([0.02, 0.2, 0.500001, 0.92], np.float32)
    gt = np.array([0, 1, 1, 0], bool)
    stat = Sweep()
    stat.update(p, gt, np.log(p / (1 - p)))
    result = stat.result()
    assert len(result["sweep"]) == 99
    for row in result["sweep"]:
        pred = p.astype(np.float64) > row["threshold"]
        assert row["tp"] == int((pred & gt).sum())
        assert row["fp"] == int((pred & ~gt).sum())
        assert row["fn"] == int((~pred & gt).sum())
    assert result["valid_pixels"] == 4
    assert result["predicted_positive_fraction"] == 0.5


def test_real_single_image_protocol_is_not_full_product():
    folder = (
        ROOT
        / "artifacts/spatial/stage1_optimization_v1/checkpoints/stage1_gate_single_image/checkpoint"
    )
    if not (folder / "review_private.json").exists():
        pytest.skip("기존checkpoint 실제 재평가 먼저 실행")
    r = json.loads((folder / "review_private.json").read_text())
    assert r["selected_view"] == "C1"
    assert r["supervised_task"]["valid_pixels"] == 448 * 448
    assert r["original_all_views"]["valid_pixels"] == 5 * 448 * 448
    assert r["supervised_task"]["positive_pixels"] == 924
    assert r["original_all_views"]["positive_pixels"] == 5442
    assert r["supervised_task"]["best_iou"]["iou"] > 0.9
    assert r["test_used"] is False


def test_real_fusion_has_cross_view_gradient():
    p = ROOT / "artifacts/spatial/stage1_optimization_v1/coupling/coupling_private.json"
    if not p.exists():
        pytest.skip("실제gradient진단 먼저 실행")
    fused, independent = json.loads(p.read_text())
    assert all(x > 0 for x in fused["rgb_gradient_l1"])
    assert independent["rgb_gradient_l1"][0] > 0
    assert independent["rgb_gradient_l1"][1:] == [0, 0, 0, 0]
    assert fused["optimizer_step"] is False


def test_residual_initial_gate_preserves_independent_path():
    """실제RGB의0 gate 출력이 융합을 끈 같은 모델과 동일해야 합니다. 가상 이미지는 생성하지 않습니다."""
    folder = ROOT / "artifacts/spatial/scn/fixture_448_v2"
    if not (folder / "state.json").exists():
        pytest.skip("실제Fixture준비 필요")
    data = SpatialDataset(folder, "train", roi_policy="none")
    if not __import__("pathlib").Path(data.state["data_root"]).exists():
        pytest.skip("실제RGB경로 필요")
    frames = list(data.iter_views(0, with_prior=False))
    inputs = [{"image": f["image"]} for f in frames]
    model = Stage1MVSCN(
        base=8,
        max_channels=32,
        roi_input=False,
        coordinate_input=False,
        view_embedding=True,
        fusion="gated",
        residual_fusion=True,
    ).eval()
    assert model.residual_gate.item() == 0
    with torch.no_grad():
        a = model(iter(inputs))
    model.fusion = None
    with torch.no_grad():
        b = model(iter(inputs))
    for x, y in zip(a["views"], b["views"]):
        assert torch.equal(x["mask_logits"], y["mask_logits"])
