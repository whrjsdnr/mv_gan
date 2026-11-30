"""개발자 A는 GAN 모델 없이 이 테스트만으로 작업을 시작할 수 있습니다."""

import numpy as np
import pytest

from hcgan.adapters.spatial_provider import spatial_provider
from hcgan.spatial.cooccurrence import observed_cooccurrence
from hcgan.spatial.multiview_dataset import load_products, validate_fixture
from hcgan.spatial.sampling import sample
from hcgan.spatial.visibility import observed_visibility


def test_actual_fixture_grouping_and_relative_paths():
    products = load_products()
    assert len(products) == 24 and len({p.product_id for p in products}) == 24
    assert len({p.category_name for p in products}) == 3
    for p in products:
        p.validate()
        assert p.split == "train" and p.scope == "DEV_ONLY"
        assert all(not path.startswith("/") for path in p.image_paths)
    assert validate_fixture()["views"] == 120


def test_unknown_is_not_negative_cooccurrence():
    result = observed_cooccurrence([["VISIBLE", "UNKNOWN", "NOT_VISIBLE", "VISIBLE", "UNKNOWN"]])
    assert result["known"][0, 1] == 0 and np.isnan(result["probability"][0, 1])
    assert result["positive"][0, 3] == 1
    assert observed_visibility("MISSING_MASK") == "UNKNOWN"


def test_no_automatic_mock_fallback():
    for mode in ["real"]:
        with pytest.raises(NotImplementedError, match="NOT_IMPLEMENTED"):
            spatial_provider(mode)
    spatial_provider("mock", tensor_test_only=True).build().validate()


def test_reused_sampling_entrypoint():
    # 새 구현으로 복제하지 않고 기존 전체 마스크 샘플러를 그대로 호출합니다.
    maps = {
        "roi_mask": np.ones((64, 64), bool),
        "occupancy_known": np.ones((64, 64)) * 5,
        "occupancy_positive": np.zeros((64, 64)),
        "defect_probability": np.zeros((64, 64)),
        "confidence_map": np.ones((64, 64)),
    }
    assert sample(maps, "unseen", footprint=np.ones((3, 3)), count=2).shape == (2, 2)
