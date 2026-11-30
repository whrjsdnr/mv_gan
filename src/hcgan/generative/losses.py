"""개발자 B 진입점: 검증된 hcgan.losses 구현을 재사용합니다. 새 멀티뷰 기능은 담당자가 확장합니다."""

from hcgan.losses import (
    adversarial,
    background,
    boundary,
    diversity,
    feature_matching,
    gradient_penalty,
    location,
    texture,
)

__all__ = [
    "adversarial",
    "background",
    "boundary",
    "diversity",
    "feature_matching",
    "gradient_penalty",
    "location",
    "texture",
]
