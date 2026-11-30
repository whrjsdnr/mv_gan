"""448 제품을 직접 처리하는 MV-SCN. 시점별 특징과 공통 제품 벡터를 함께 유지합니다."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .preprocess import coordinate_channels


def normalization(channels):
    """batch1에서도 동작하고 채널 수로 나누어지는 GroupNorm을 사용합니다."""
    return nn.GroupNorm(math.gcd(channels, 8), channels)


class SeparableBlock(nn.Module):
    """깊이별3×3 + 채널혼합1×1로 CPU 연산량을 제한합니다."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
            nn.Conv2d(cin, cout, 1, bias=False),
            normalization(cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, 1, 1, groups=cout, bias=False),
            nn.Conv2d(cout, cout, 1),
            normalization(cout),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class ImageSpatialEncoder(nn.Module):
    """RGB3+ROI1+정규좌표2를448에서 바로 읽습니다. 작은 위치 정보는 고해상도 skip으로 보존합니다.

    기본값은 기존6채널을 유지합니다. roi_input=False이면5채널, coordinate_input도False이면RGB3채널입니다. ROI를 정답 복사 없이
    RGB에서 예측하게 할 때 사용합니다.
    """

    def __init__(self, base=8, max_channels=128, roi_input=True, coordinate_input=True):
        super().__init__()
        self.roi_input = roi_input
        self.coordinate_input = coordinate_input
        in_channels = 3 + int(roi_input) + 2 * int(coordinate_input)
        self.widths = [min(base * 2**i, max_channels) for i in range(5)]
        self.high = nn.Sequential(nn.Conv2d(in_channels, base, 1), normalization(base), nn.SiLU())
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, 2, 1, bias=False), normalization(base), nn.SiLU()
        )
        self.down = nn.ModuleList(
            [SeparableBlock(self.widths[i], self.widths[i + 1], 2) for i in range(4)]
        )

    def forward(self, image, roi=None):
        if image.shape[-2:] != (448, 448):
            raise ValueError("MV-SCN 전체 제품 입력은448×448이어야 합니다.")
        parts = [image]
        if self.roi_input:
            if roi is None or roi.shape[-2:] != (448, 448):
                raise ValueError("ROI 입력이 필요합니다.")
            parts.append(roi)
        if self.coordinate_input:
            parts.append(coordinate_channels(image.device).expand(image.shape[0], -1, -1, -1))
        x = torch.cat(parts, 1)
        high = self.high(x)
        x = self.stem(x)
        features = [x]
        for block in self.down:
            x = block(x)
            features.append(x)
        return (high, *features)  # 448/224/112/56/28/14


class HeatmapEncoder(nn.Module):
    """UNKNOWN은 confidence0으로 구분합니다. 계약 채널 H/conf/rare/unseen/ROI를 보존합니다."""

    def __init__(self, channels, mode="cnn"):
        super().__init__()
        self.mode = mode
        if mode not in ["none", "concat", "cnn", "multiscale"]:
            raise ValueError("지원하지 않는 heatmap mode")
        self.direct = nn.Conv2d(5, channels, 1)
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, 3, 1, 1), nn.SiLU(), nn.Conv2d(16, channels, 3, 1, 1)
        )
        self.scales = nn.ModuleList([nn.Conv2d(5, channels, 1) for _ in range(3)])

    def forward(self, heat, size):
        heat = torch.nan_to_num(heat)
        if heat.shape[1:] != (5, 64, 64):
            raise ValueError("공통 5채널64×64 히트맵이 필요합니다.")
        if self.mode == "none":
            return heat.new_zeros((heat.shape[0], self.direct.out_channels, *size))
        if self.mode == "concat":
            x = self.direct(heat)
        elif self.mode == "cnn":
            x = self.cnn(heat)
        else:
            x = (
                sum(
                    F.interpolate(
                        layer(F.adaptive_avg_pool2d(heat, scale)),
                        size=(64, 64),
                        mode="bilinear",
                        align_corners=False,
                    )
                    for layer, scale in zip(self.scales, [64, 32, 16])
                )
                / 3
            )
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class MorphologyEncoder(nn.Module):
    """외부 사용자가 지정한 형태를 인코딩합니다. 지도 정답 마스크를 몰래 입력하지 않습니다."""

    def __init__(self, channels, mode="none"):
        super().__init__()
        self.mode = mode
        if mode not in ["none", "mlp", "mask"]:
            raise ValueError("지원하지 않는 morphology mode")
        self.numeric = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, channels))
        self.mask = nn.Sequential(
            nn.Conv2d(1, 8, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, channels),
        )
        self.channels = channels
        # 내부 embedding의111은 '불량 유형 미지정'입니다. 원본141 taxonomy를 변경하지 않습니다.
        self.defect_type = nn.Embedding(112, channels)

    def forward(self, numeric, mask=None, defect_class_ids=None):
        if self.mode == "none":
            x = numeric.new_zeros(numeric.shape[0], self.channels)
        elif self.mode == "mask":
            if mask is None:
                raise ValueError("외부 형태 조건 마스크가 필요합니다.")
            x = self.mask(mask)
        else:
            if numeric.shape[-1] != 10:
                raise ValueError("정규화 형태 수치10개가 필요합니다.")
            x = self.numeric(numeric)
        if defect_class_ids is not None:
            if (defect_class_ids < 0).any() or (defect_class_ids >= 111).any():
                raise ValueError("기존 불량 ID0~110만 embedding에 전달할 수 있습니다.")
            x = x + self.defect_type(defect_class_ids)
        return x


class CrossViewSpatialFusion(nn.Module):
    """시점의14×14를 서로 픽셀 정렬하지 않습니다. 전역 제품 벡터만 결합합니다."""

    def __init__(self, channels, mode="gated", attention=False):
        super().__init__()
        self.mode = mode
        if mode not in ["none", "mean", "max", "concat", "gated"]:
            raise ValueError("지원하지 않는 fusion")
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // 2), nn.SiLU(), nn.Linear(channels // 2, 1)
        )
        self.concat = nn.Linear(channels * 5, channels)
        self.attention = nn.MultiheadAttention(channels, 4, batch_first=True) if attention else None

    def forward(self, tokens):
        if tokens.shape[1] != 5:
            raise ValueError("C1~C5의 특징5개가 필요합니다.")
        if self.attention is not None:
            tokens = tokens + self.attention(tokens, tokens, tokens, need_weights=False)[0]
        if self.mode == "none":
            return torch.zeros_like(tokens[:, 0])
        if self.mode == "mean":
            return tokens.mean(1)
        if self.mode == "max":
            return tokens.max(1).values
        if self.mode == "concat":
            return self.concat(tokens.flatten(1))
        return (tokens * torch.softmax(self.gate(tokens), dim=1)).sum(1)


class SpatialConditionDecoder(nn.Module):
    """14→28→56→112→224→448. 각 시점 자체 skip과 원본448 특징을 함께 사용합니다.

    highres_skip은448에서 한 번 더 원본 고해상도 특징을 융합합니다. defect_branch는
    224 해상도의 불량 전용 분기를 mask logit에 더합니다. deep_supervision은 56/112의
    보조 logit을 반환해 학습 신호를 중간 해상도에도 전달합니다.
    """

    def __init__(
        self, widths, base, highres_skip=False, defect_branch=False, deep_supervision=False
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SeparableBlock(widths[i + 1] + widths[i], widths[i]) for i in [3, 2, 1, 0]]
        )
        self.high = SeparableBlock(base * 2, base)
        self.mask_head = nn.Conv2d(base, 1, 1)
        self.spatial_head = nn.Conv2d(base, 1, 1)
        self.refine = SeparableBlock(base * 2, base) if highres_skip else None
        self.defect = (
            nn.Sequential(SeparableBlock(widths[0], base), nn.Conv2d(base, 1, 1))
            if defect_branch
            else None
        )
        # deep supervision 보조 head: 56(widths[2])과112(widths[1]) 중간 특징을 지도합니다.
        self.aux = (
            nn.ModuleList([nn.Conv2d(widths[2], 1, 1), nn.Conv2d(widths[1], 1, 1)])
            if deep_supervision
            else None
        )

    def forward(self, x, features, return_features=False):
        high, *skips = features
        middle = []
        for block, skip in zip(self.blocks, reversed(skips[:-1])):
            x = block(
                torch.cat(
                    [
                        F.interpolate(
                            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ],
                    1,
                )
            )
            middle.append(x)  # 28/56/112/224 순서
        x = self.high(
            torch.cat(
                [F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False), high], 1
            )
        )
        if self.refine is not None:
            x = x + self.refine(torch.cat([x, high], 1))
        mask = self.mask_head(x)
        if self.defect is not None:
            mask = mask + F.interpolate(
                self.defect(middle[3]), size=(448, 448), mode="bilinear", align_corners=False
            )
        aux = [head(f) for head, f in zip(self.aux, [middle[1], middle[2]])] if self.aux else []
        if return_features:
            return mask, self.spatial_head(x), aux, x
        return mask, self.spatial_head(x), aux


class ProbeDecoder(nn.Module):
    """어블레이션 S1~S7의 최소 readout입니다. 최종 S8은448 skip decoder로 교체합니다."""

    def __init__(self, channels):
        super().__init__()
        self.head = nn.Conv2d(channels, 2, 1)

    def forward(self, x, features):
        values = F.interpolate(self.head(x), size=(448, 448), mode="bilinear", align_corners=False)
        return values[:, :1], values[:, 1:]


class MVSCN(nn.Module):
    """학습과 생성의 의미는 입력 데이터로 정해집니다. 실제 NG RGB 학습은 정상 위치 예측 검증이 아닙니다."""

    def __init__(
        self,
        base=8,
        max_channels=128,
        heat_mode="cnn",
        morphology_mode="none",
        view_embedding=True,
        fusion="gated",
        visibility_head=True,
        coordinate_head=True,
        attention=False,
        gradient_checkpointing=False,
        decoder_mode="skip",
        highres_skip=False,
        defect_branch=False,
        deep_supervision=False,
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.image_encoder = ImageSpatialEncoder(base, max_channels)
        c = self.image_encoder.widths[-1]
        self.heatmap_encoder = HeatmapEncoder(c, heat_mode)
        self.morphology_encoder = MorphologyEncoder(c, morphology_mode)
        self.view_embedding = nn.Embedding(5, c) if view_embedding else None
        self.category_embedding = nn.Embedding(30, c)
        self.canonical_encoder = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, c))
        self.heat_input_concat = nn.Conv2d(c + 5, c, 1)
        self.fusion = CrossViewSpatialFusion(c, fusion, attention)
        self.join = nn.Sequential(nn.Conv2d(c * 2, c, 1), normalization(c), nn.SiLU())
        self.visibility = nn.Linear(c, 1) if visibility_head else None
        self.coordinate = (
            nn.Sequential(nn.Linear(c, c // 2), nn.SiLU(), nn.Linear(c // 2, 6))
            if coordinate_head
            else None
        )
        self.morphology_head = nn.Linear(c, 10)
        if decoder_mode not in ["skip", "probe"]:
            raise ValueError("decoder_mode는 skip/probe입니다.")
        self.decoder = (
            SpatialConditionDecoder(
                self.image_encoder.widths,
                base,
                highres_skip=highres_skip,
                defect_branch=defect_branch,
                deep_supervision=deep_supervision,
            )
            if decoder_mode == "skip"
            else ProbeDecoder(c)
        )
        self.feature_channels = c

    def forward(
        self,
        views,
        category_ids,
        numeric_condition=None,
        condition_mask=None,
        execution="sequential",
        detach_common=False,
        canonical_position=None,
        defect_class_ids=None,
    ):
        """views는5시점 iterator도 됩니다. target/정답 특징은 이 함수에 받지 않습니다.

        sequential은 읽기/encoder를 순차 실행하되 공동 graph를 유지합니다. detach_common은
        Gradient 차이 실험 전용으로 학습 기본값이 아니며 공동 특징 손실과 동일하지 않습니다.
        """
        b = len(category_ids)
        device = category_ids.device
        if numeric_condition is None:
            numeric_condition = torch.zeros(b, 10, device=device)
        morph = self.morphology_encoder(numeric_condition, condition_mask, defect_class_ids)
        if canonical_position is None:
            canonical_position = torch.full((b, 2), 0.5, device=device)
        if (
            canonical_position.shape != (b, 2)
            or not torch.isfinite(canonical_position).all()
            or (canonical_position < 0).any()
            or (canonical_position > 1).any()
        ):
            raise ValueError("canonical_position은 정규화된 [B,2] 외부 조건입니다.")
        position = self.canonical_encoder(canonical_position)
        cached = []
        heats = []
        if execution == "dense":
            material = list(views)
            if len(material) != 5:
                raise ValueError("5시점이 모두 있어야 합니다.")
            images = torch.cat([v["image"] for v in material])
            rois = torch.cat([v["roi"] for v in material])
            encoded = self.image_encoder(images, rois)
            cached = [tuple(level[j * b : (j + 1) * b] for level in encoded) for j in range(5)]
            heats = [v["heat"] for v in material]
        elif execution == "sequential":
            for view in views:
                if self.gradient_checkpointing and self.training:
                    features = checkpoint(
                        self.image_encoder, view["image"], view["roi"], use_reentrant=False
                    )
                else:
                    features = self.image_encoder(view["image"], view["roi"])
                cached.append(features)
                heats.append(view["heat"])
        else:
            raise ValueError("execution은 sequential/dense입니다.")
        if len(cached) != 5:
            raise ValueError("정해진5시점 입력을 끝까지 읽어야 합니다.")
        features = []
        tokens = []
        for j, (levels, heat) in enumerate(zip(cached, heats)):
            if self.heatmap_encoder.mode == "concat":
                raw = F.interpolate(
                    torch.nan_to_num(heat),
                    size=levels[-1].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                x = self.heat_input_concat(torch.cat([levels[-1], raw], 1))
            else:
                x = levels[-1] + self.heatmap_encoder(heat, levels[-1].shape[-2:])
            condition = self.category_embedding(category_ids) + morph + position
            if self.view_embedding is not None:
                condition = condition + self.view_embedding.weight[j]
            x = x + condition[:, :, None, None]
            features.append(x)
            tokens.append(x.mean((2, 3)))
        tokens = torch.stack(tokens, 1)
        common = self.fusion(tokens.detach() if detach_common else tokens)
        results = []
        for j, (x, levels) in enumerate(zip(features, cached)):
            x = self.join(torch.cat([x, common[:, :, None, None].expand_as(x)], 1))
            if self.gradient_checkpointing and self.training:
                decoded = checkpoint(self.decoder, x, levels, use_reentrant=False)
            else:
                decoded = self.decoder(x, levels)
            mask_logits, spatial_logits = decoded[0], decoded[1]
            aux_masks = list(decoded[2]) if len(decoded) > 2 else []
            vector = x.mean((2, 3))
            vis = (
                self.visibility(vector).squeeze(-1)
                if self.visibility is not None
                else vector.sum(-1) * 0
            )
            coord = self.coordinate(vector) if self.coordinate is not None else vector[:, :6] * 0
            probability = torch.sigmoid(vis)
            entropy = -(
                probability * torch.log2(probability.clamp_min(1e-7))
                + (1 - probability) * torch.log2((1 - probability).clamp_min(1e-7))
            )
            results.append(
                {
                    "mask_logits": mask_logits,
                    "spatial_logits": spatial_logits,
                    "aux_mask_logits": aux_masks,
                    "visibility_logit": vis,
                    "visibility_probability": probability,
                    "visibility_confidence": 1 - entropy,
                    "coordinates": torch.sigmoid(coord[:, :4]),
                    "orientation": F.normalize(coord[:, 4:6], dim=-1, eps=1e-6),
                    "morphology": self.morphology_head(vector),
                    "feature_vector": vector,
                }
            )
        return {
            "views": results,
            "tokens": tokens,
            "common": common,
            "geometry_status": "UNVERIFIED_OBSERVED_FEATURE_FUSION",
        }
