"""개발자 A: 기존 수치 히트맵 구현을 그대로 재사용합니다. PNG를 역변환하지 않습니다."""

from hcgan.spatial import accumulate, build_heatmaps

__all__ = ["accumulate", "build_heatmaps"]
