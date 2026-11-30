"""새 RGB 전용 경로·라벨 유효성·Stage2 생성 차단을 검증합니다. 가상 이미지 학습은 하지 않습니다."""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hcgan.common import ROOT
from hcgan.spatial.scn.data import SpatialDataset
from hcgan.spatial.scn.debug_losses import segmentation_loss
from hcgan.spatial.scn.region_audit import stage2_channels
from hcgan.spatial.scn.regions import product_regions, valid_learning_region
from hcgan.spatial.scn.rgb_metrics import PixelMetrics
from hcgan.spatial.scn.rgb_scaling import approval_status, require_approval
from hcgan.spatial.scn.stage1 import Stage1MVSCN, forward_stage1


@pytest.fixture
def real_frames():
    """공유된 실제 Fixture만 읽습니다. 데이터가 없을 때 가상 RGB를 만들지 않습니다."""
    folder = ROOT / "artifacts/spatial/scn/fixture_448_v2"
    if not (folder / "state.json").exists():
        pytest.skip("실제 DEV_ONLY Fixture 준비 필요")
    data = SpatialDataset(folder, "train", roi_policy="none")
    if not Path(data.state["data_root"]).exists():
        pytest.skip("실제 데이터 경로 설정 필요")
    return list(data.iter_views(0, with_prior=False))


def test_regions_do_not_receive_gt():
    """제품 ROI 함수는 RGB 인자만 받아 GT 합집합을 만들 수 없습니다."""
    assert list(inspect.signature(product_regions).parameters) == ["rgb"]


def test_learning_region_is_not_product_roi():
    """숫자 배열은 유효성/UNKNOWN 경계 검사만 수행합니다."""
    mask = np.array([[1, 0], [0, 0]], bool)
    assert valid_learning_region(mask, True).all()
    assert not valid_learning_region(mask, False).any()
    z = torch.zeros(1, 1, 2, 2, requires_grad=True)
    y = torch.tensor(mask, dtype=torch.float32)[None, None]
    valid = torch.tensor(valid_learning_region(mask, True))[None, None]
    segmentation_loss(z, y, valid, kind="bce").backward()
    assert z.grad[0, 0, 0, 0] < 0  # ROI 값과 무관하게 실제 양성 gradient가 살아 있습니다.


def test_strict_rgb_three_channels_and_heat_invariance(real_frames):
    """같은 실제 RGB에서 heat/ROI 메타데이터를 바꿔도 RGB 전용 결과는 동일해야 합니다."""
    model = Stage1MVSCN(base=8, max_channels=32, roi_input=False, coordinate_input=False).eval()
    assert model.image_encoder.high[0].in_channels == 3
    assert model.image_encoder.stem[0].in_channels == 3
    names = [name for name, _ in model.named_modules()]
    for banned in (
        "heatmap",
        "canonical",
        "category_embedding",
        "morphology",
        "latent",
        "defect_type",
    ):
        assert not any(banned in name for name in names)

    class Frames:
        def __init__(self, shift):
            self.shift = shift

        def iter_views(self, index, with_prior=True, view_ids=None):
            assert with_prior is False
            for f in real_frames:
                if view_ids and f["row"]["view"] not in view_ids:
                    continue
                yield {
                    **f,
                    "heat": f["heat"] + self.shift,
                    "roi": 1 - f["roi"] if self.shift else f["roi"],
                }

    with torch.no_grad():
        a, *_ = forward_stage1(model, Frames(0), 0, "cpu")
        b, *_ = forward_stage1(model, Frames(100), 0, "cpu")
    assert len(a["views"]) == 5
    for x, y in zip(a["views"], b["views"]):
        assert x["mask_logits"].shape == (1, 1, 448, 448)
        assert torch.equal(x["mask_logits"], y["mask_logits"])
    with pytest.raises(ValueError, match="image/roi"):
        model(iter([{"image": real_frames[0]["image"], "heat": real_frames[0]["heat"]}] * 5))


def test_actual_known_gt_is_never_removed_by_roi(real_frames):
    """관측된 GT 전체와 배경을 보존하고 NG 마스크 누락은 정상으로 만들지 않습니다."""
    for f in real_frames:
        valid = f["valid_learning_mask"]
        assert bool(valid.all()) == bool(f["mask_valid"])
        if f["mask_valid"]:
            assert not (f["mask"].bool() & ~valid).any()


def test_streaming_metrics_and_probability_ties():
    """숫자 확률은 지표 계산 단위검사이며 모델 학습에 사용하지 않습니다."""
    a = PixelMetrics()
    a.update(np.array([0.9, 0.1]), np.array([1, 0]))
    r = a.result()
    assert r["iou"] == 1 and r["dice"] == 1 and r["auprc"] == 1
    b = PixelMetrics()
    b.update(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1, 0, 0, 0]))
    assert b.result()["auprc"] == 0.25
    b.update(np.array([0.1]), np.array([0]))
    assert b.positive.size == 65536
    c = PixelMetrics()
    c.update(np.array([0.1]), np.array([0]))
    assert c.result()["auprc"] is None


def test_unapproved_candidate_is_blocked():
    master = ROOT / "manifests/common30k_v1/master_manifest.csv"
    if not master.exists():
        pytest.skip("로컬 후보 매니페스트 없음")
    assert approval_status(master)["status"] == "UNAPPROVED_LOCAL_CANDIDATE"
    with pytest.raises(ValueError, match="승인"):
        require_approval(master, ROOT / ".cache/nonexistent-approval.json")


def test_real_prior_rebuild_retains_evidence_and_blocks_generation():
    folder = ROOT / "artifacts/spatial/rgb_roi_v1/conditional_prior"
    if not (folder / "prior_manifest.json").exists():
        pytest.skip("실제 Train prior 재구축 먼저 실행")
    r = json.loads((folder / "prior_manifest.json").read_text())
    assert r["stage"] == "STAGE2_ONLY" and len(r["product_ids"]) == 18
    assert r["old_false_unseen_cells"] == 23 and r["remaining_old_false_unseen_cells"] == 0
    assert len(r["groups"]) == 15
    for group in r["groups"]:
        path = folder / group["path"]
        with np.load(path) as z:
            assert (z["occupancy_positive"] <= z["occupancy_known"]).all()
            assert not z["unseen_region_map"].any()
            assert not z["generation_allowed_mask"].any()
            assert np.isnan(z["defect_probability"][z["occupancy_known"] == 0]).all()
        with pytest.raises(ValueError, match="Generation ROI"):
            stage2_channels(path)
        assert stage2_channels(path, require_generation=False).shape == (5, 64, 64)


def test_fixed_validation_and_4200_plan_guard():
    p = ROOT / "artifacts/spatial/rgb_roi_v1/scaling/scaling_plan_private.json"
    if not p.exists():
        pytest.skip("실제 규모 확장 계획 먼저 실행")
    r = json.loads(p.read_text())
    cohorts = r["cohorts"]
    fixed = {x["validation_hash"] for x in cohorts if "validation_hash" in x}
    assert len(fixed) == 1
    assert (
        next(x for x in cohorts if x["requested_products"] == 4200)["status"]
        == "BLOCKED_BY_FIXED_INTERNAL_HOLDOUT"
    )
    assert not r["structural_audit"]["errors"]


def test_4200_training_guard_runs_before_data_loading(tmp_path):
    """작은 설정 파일만 사용합니다.4200 실제 데이터 학습은 시작하지 않습니다."""
    from hcgan.spatial.scn.stage1 import train_stage1

    config = tmp_path / "blocked.yaml"
    config.write_text("blocked_by_fixed_holdout: true\n")
    with pytest.raises(ValueError, match="독립 평가"):
        train_stage1(config, tmp_path / "no-dataset")
