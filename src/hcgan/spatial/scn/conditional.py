"""정상 제품 조건의 공간 조건 생성 확장입니다. 검증되지 않은 시점 대응을 정답으로 쓰지 않습니다.

현재 MV-SCN은 실제 NG RGB의 관측 불량 위치를 추정합니다. 이 모듈은 정상 제품 특징·heatmap
prior·불량 유형·형태 조건·latent에서 공간 조건을 생성하는 Conditional MV-SCN 확장의 구조입니다.
정상 제품에 대한 불량 배치 지도 정답이 없으므로 학습 손실을 새로 만들지 않고, 구조와 Shape
계약만 제공합니다. prior 빈도를 실제 물리 대응처럼 보고하지 않습니다.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LatentSpatialSampler(nn.Module):
    """latent z를 시점별 공간 잔차로 펼칩니다. 물리 좌표가 아니라 조건 벡터의 확장입니다."""

    def __init__(self, latent_dim, channels, views=5):
        super().__init__()
        self.views = views
        self.latent_dim = latent_dim
        self.expand = nn.Sequential(nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, channels))
        self.to_map = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, z, size):
        """z [B,latent] → 시점별 특징 잔차 [B,views,C,h,w]. 공간 정답이 아닌 조건입니다."""
        b = z.shape[0]
        base = self.expand(z)
        maps = self.to_map(base[:, :, None, None]).expand(b, self.views, -1, *size)
        return maps


class ConditionalSpatialHead(nn.Module):
    """정상 제품 특징과 조건을 결합해 시점별 공간 조건 logit을 만듭니다.

    입력은 (1) 정상 제품의 시점별 encoder 특징 [B,5,C,h,w], (2) 시점별 5통계 heatmap
    prior [B,5,5,64,64], (3) 불량 유형 embedding, (4) 형태 수치, (5) latent입니다. 출력은
    관측 모델과 같은 448 mask logit과 64 spatial logit이지만, 정상 제품의 배치 지도 정답이
    없으므로 학습은 외부 합의 전까지 보류합니다.
    """

    def __init__(self, channels, latent_dim=16, defect_types=111, morph_dim=10):
        super().__init__()
        self.latent = LatentSpatialSampler(latent_dim, channels)
        self.defect_type = nn.Embedding(defect_types + 1, channels)  # 남부 index는 '미지정'
        self.morph = nn.Sequential(nn.Linear(morph_dim, 32), nn.SiLU(), nn.Linear(32, channels))
        self.prior = nn.Conv2d(5, channels, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1), nn.GroupNorm(8, channels), nn.SiLU()
        )
        self.mask_head = nn.Conv2d(channels, 1, 1)
        self.spatial_head = nn.Conv2d(channels, 1, 1)

    def forward(self, view_features, heat_prior, defect_class_ids=None, morph=None, z=None):
        """시점 특징 [B,5,C,h,w]과 시점별 prior [B,5,5,64,64]에서 시점별 조건을 생성합니다."""
        b, views, c, h, w = view_features.shape
        if views != 5:
            raise ValueError("C1~C5 다섯 시점 특징이 필요합니다.")
        if heat_prior.shape != (b, 5, 5, 64, 64):
            raise ValueError("시점별 5통계 prior [B,5,5,64,64]가 필요합니다.")
        if z is None:
            z = view_features.new_zeros(b, self.latent.latent_dim)
        residual = self.latent(z, (h, w))
        condition = self.morph(morph) if morph is not None else view_features.new_zeros(b, c)
        if defect_class_ids is not None:
            if (defect_class_ids < 0).any() or (defect_class_ids > 111).any():
                raise ValueError("불량 ID는 기존0~110 또는 미지정111이어야 합니다.")
            condition = condition + self.defect_type(defect_class_ids)
        prior = self.prior(heat_prior.reshape(b * 5, 5, 64, 64))
        prior = F.interpolate(prior, size=(h, w), mode="bilinear", align_corners=False).reshape(
            b, 5, c, h, w
        )
        outputs = []
        for j in range(views):
            fused = self.fuse(
                torch.cat(
                    [
                        view_features[:, j] + residual[:, j],
                        prior[:, j],
                        condition[:, :, None, None].expand(b, -1, h, w),
                    ],
                    1,
                )
            )
            outputs.append(
                {
                    "mask_logits": F.interpolate(
                        self.mask_head(fused), size=(448, 448), mode="bilinear", align_corners=False
                    ),
                    "spatial_logits": self.spatial_head(F.adaptive_avg_pool2d(fused, (64, 64))),
                }
            )
        return {
            "views": outputs,
            "supervision": "NONE_NORMAL_PLACEMENT_GT_UNAVAILABLE",
            "correspondence": "UNVERIFIED_PRIOR_BASED_NOT_PHYSICAL",
        }


def prior_proposal(heat, threshold=0.5):
    """학습 없이 Train prior 빈도에서 후보 위치를 고릅니다. 생성 품질의 정답이 아닙니다."""
    if heat.shape[-3] != 5:
        raise ValueError("5채널 heatmap prior가 필요합니다.")
    frequency = heat[..., 0, :, :]
    confidence = heat[..., 1, :, :]
    proposal = (frequency > threshold) & (confidence > 0)
    return {
        "proposal": proposal,
        "basis": "TRAIN_FREQUENCY_PRIOR_ONLY",
        "physical_correspondence": "UNVERIFIED",
    }
