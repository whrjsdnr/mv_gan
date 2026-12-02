"""보존할 Spatial Token/Attention 코드의 Shape·Gradient·기존 기본값을 검증한다.

숫자 Tensor는 단위 테스트의 입력 계약 확인용이며 실제 학습 데이터가 아니다.
"""

import pytest
import torch

from hcgan.spatial.scn.stage1 import Stage1MVSCN


def make_views():
    """RGB-only 5시점 Shape를 만든다. GT·기하·불량 조건을 입력하지 않는다."""
    return iter([{"image": torch.rand(1, 3, 448, 448)} for _ in range(5)])


def test_gap_default_preserves_parameter_initialization():
    """새 옵션을 지정하지 않아도 기존 GAP 초기 파라미터가 바뀌지 않아야 한다."""
    options = {"base": 8, "max_channels": 32, "roi_input": False, "coordinate_input": False}
    torch.manual_seed(42)
    default = Stage1MVSCN(**options)
    torch.manual_seed(42)
    explicit = Stage1MVSCN(**options, token_mode="gap")
    assert default.state_dict().keys() == explicit.state_dict().keys()
    assert all(torch.equal(value, explicit.state_dict()[key]) for key, value in default.state_dict().items())


@pytest.mark.parametrize("mode", ["grid2", "grid4", "alt_attn", "alt_attn8"])
def test_spatial_token_shapes_and_gradient(mode):
    """4가지 Token 경로가 5시점 Mask 계약과 실제 Gradient를 유지하는지 검사한다."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Stage1MVSCN(
        base=8,
        max_channels=32,
        roi_input=False,
        coordinate_input=False,
        fusion="gated",
        token_mode=mode,
    )
    output = model(make_views())
    assert len(output["views"]) == 5
    assert output["product_vector"].shape == (1, 32)
    assert all(view["mask_logits"].shape == (1, 1, 448, 448) for view in output["views"])
    loss = sum(view["mask_logits"].square().mean() for view in output["views"])
    loss.backward()
    assert model.image_encoder.stem[0].weight.grad.norm() > 0
    if mode.startswith("alt_attn"):
        assert model.frame_attention.in_proj_weight.grad.norm() > 0
        assert model.global_attention.in_proj_weight.grad.norm() > 0
    else:
        assert model.fusion.gate[0].weight.grad.norm() > 0


def test_invalid_token_mode_rejected():
    """알 수 없는 Token 방식은 조용히 다른 모드로 대체하지 않는다."""
    with pytest.raises(ValueError, match="token_mode"):
        Stage1MVSCN(token_mode="unknown")


def test_single_view_diagnostic_rejects_spatial_token_mode():
    """5시점 Attention을 단일 시점 진단으로 잘못 실행하는 경로를 차단한다."""
    model = Stage1MVSCN(
        base=8,
        max_channels=32,
        roi_input=False,
        coordinate_input=False,
        token_mode="alt_attn",
    )
    with pytest.raises(ValueError, match="단일 이미지"):
        model(iter([{"image": torch.rand(1, 3, 448, 448)}]), single_view_id=0)
