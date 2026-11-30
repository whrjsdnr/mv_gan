"""공통 계약 변경 시 두 개발자가 함께 실행하는 회귀 테스트입니다."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from hcgan.adapters.generator import MockGenerator
from hcgan.adapters.spatial_provider import MockSpatialProvider
from hcgan.contracts import ContractError


def test_valid_lazy_input_and_shared_latent():
    """RGB 다섯 장을 동시에 저장하지 않아도 계약이 성립해야 합니다."""
    x = MockSpatialProvider(tensor_test_only=True).build()
    assert x.images is None and x.shared_latent.shape == (1, 8)
    before = x.shared_latent.clone()
    assert [j for j, _, _ in x.iter_views()] == list(range(5))
    torch.testing.assert_close(x.shared_latent, before)


@pytest.mark.parametrize(
    "kind",
    [
        "view_order",
        "product_id",
        "split",
        "category",
        "class",
        "heatmap",
        "roi",
        "visibility",
        "unknown",
        "latent",
    ],
)
def test_bad_input_is_rejected(kind):
    """오류 입력을 조용히 보정하거나 UNKNOWN을 정상으로 바꾸면 안 됩니다."""
    x = MockSpatialProvider(tensor_test_only=True).build()
    views = list(x.view_conditions[0])
    if kind == "view_order":
        x.view_ids = x.view_ids.flip(1)
    if kind == "product_id":
        x.products = (replace(x.products[0], product_id="other/product"),)
    if kind == "split":
        x.products = (replace(x.products[0], split="test"),)
    if kind == "category":
        x.category_ids[0] = 1
    if kind == "class":
        x.defect_class_ids[0] = 111
    if kind == "heatmap":
        views[0] = replace(views[0], heatmap=np.zeros((5, 32, 32)))
    if kind == "roi":
        views[0] = replace(views[0], roi_mask=np.zeros((64, 64), bool))
    if kind == "visibility":
        views[0] = replace(views[0], visibility_status="NORMAL")
    if kind == "unknown":
        x.visibility_valid[0, 3] = True
    if kind == "latent":
        x.shared_latent = torch.zeros(1, 9)
    x.view_conditions = (tuple(views),)
    with pytest.raises(ContractError):
        x.validate(for_training=True)


def test_existing_id_semantics_and_novel_id():
    x = MockSpatialProvider(tensor_test_only=True).build()
    c = replace(x.shared_conditions[0], defect_class_id=90)
    x.shared_conditions = (c,)
    with pytest.raises(ContractError, match="품목"):
        x.validate()
    x.shared_conditions = (replace(c, defect_class_id=None, novel_defect_id="SYN_NEW"),)
    x.defect_class_ids = torch.tensor([-1])
    x.validate()


def test_output_measured_change_and_invisible_preservation():
    x = MockSpatialProvider(tensor_test_only=True).build()
    y = MockGenerator().generate(x)
    y.validate(x)
    for j in [2, 3]:
        assert torch.equal(y.generated_images[j], x.load_view(j))
    y.effective_change_masks = tuple(torch.ones_like(v) for v in y.effective_change_masks)
    with pytest.raises(ContractError, match="Effective change"):
        y.validate(x)


def test_bad_output_source_and_checkpoint_trace():
    x = MockSpatialProvider(tensor_test_only=True).build()
    y = MockGenerator().generate(x)
    y.source_product_id = "bad"
    with pytest.raises(ContractError, match="source"):
        y.validate(x)
    y.source_product_id = x.products[0].product_id
    y.generator_mode = "existing"
    with pytest.raises(ContractError, match="checkpoint"):
        y.validate(x)


def test_coordinate_transform_and_unknown_heatmap():
    x = MockSpatialProvider(tensor_test_only=True).build()
    v = x.view_conditions[0][0]
    t = dict(v.coordinate_transform)
    t["original_to_patch"] = [[0, 0, 0]] * 3
    with pytest.raises(ContractError, match="transform"):
        replace(v, coordinate_transform=t).validate()
    h = v.heatmap.copy()
    h[0, 0, 0] = np.nan
    with pytest.raises(ContractError, match="UNKNOWN"):
        replace(v, heatmap=h).validate()
    h[1, 0, 0] = 0
    replace(v, heatmap=h).validate()


def test_dense_input_matches_lazy_conditions():
    """dense와 lazy 표현이 함께 있을 때 서로 다른 마스크를 보내면 안 됩니다."""
    x = MockSpatialProvider(tensor_test_only=True).build()
    x.images = torch.stack([image for _, image, _ in x.iter_views()], dim=1)
    x.target_masks = torch.tensor(np.stack([v.target_mask for v in x.view_conditions[0]]))[
        None, :, None
    ]
    x.roi_masks = torch.tensor(np.stack([v.roi_mask for v in x.view_conditions[0]]))[None, :, None]
    x.heatmaps = torch.tensor(np.stack([v.heatmap for v in x.view_conditions[0]]))[None]
    x.validate()
    x.target_masks[0, 0, 0, 0, 0] = True
    with pytest.raises(ContractError, match="Dense values"):
        x.validate()


def test_output_shared_condition_cannot_change_intensity():
    x = MockSpatialProvider(tensor_test_only=True).build()
    y = MockGenerator().generate(x)
    y.shared_condition = replace(y.shared_condition, intensity=0.9)
    with pytest.raises(ContractError, match="Shared condition field"):
        y.validate(x)
