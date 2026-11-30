"""개발자 B 진입점: 검증된 hcgan.models 구현을 재사용합니다. 새 멀티뷰 기능은 담당자가 확장합니다."""

from hcgan.models import Discriminator, GlobalDiscriminator

__all__ = ["Discriminator", "GlobalDiscriminator"]
