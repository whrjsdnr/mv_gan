"""라벨의 유효성으로 모든 항을 제한합니다. 미확인 좌표 대응을 정답으로 만들지 않습니다."""

import torch
from torch.nn import functional as F


def masked_mean(values, valid):
    """유효 라벨0개이면 분모를1로 두어 loss0과 연결된 zero gradient를 반환합니다."""
    valid = valid.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1)


def spatial_losses(
    result, labels, weights=None, coordinate_supervision="none", approximate_consistency=False
):
    """실제 RGB 마스크 학습과 물리적 cross-view 좌표 지도는 구분합니다.

    좌표 정답이 없는데 coordinate weight를 켜면 실패합니다. consistency는 제품 전역
    벡터의 약한 근사 제약이며 시점 간 픽셀 정렬 손실을 제공하지 않습니다.
    """
    weights = weights or {"mask": 1.0, "dice": 1.0, "spatial": 0.2, "visibility": 0.2}
    if weights.get("coordinate", 0) and coordinate_supervision not in [
        "verified",
        "explicit_approximate",
    ]:
        raise ValueError("좌표 loss에는 검증된 대응 또는 명시적 근사 라벨 승인이 필요합니다.")
    if weights.get("consistency", 0) and not approximate_consistency:
        raise ValueError(
            "물리 대응이 없는 특징 consistency는 approximate_consistency를 명시해야 합니다."
        )
    terms = {
        key: []
        for key in ["mask", "dice", "spatial", "visibility", "coordinate", "morphology", "roi"]
    }
    zero = result["tokens"].sum() * 0
    for prediction, label in zip(result["views"], labels):
        logits = prediction["mask_logits"]
        device = logits.device
        target = label["mask"].to(device)
        prob = torch.sigmoid(logits)
        valid = float(label["mask_valid"])
        terms["mask"].append(F.binary_cross_entropy_with_logits(logits, target) * valid)
        intersection = (prob * target).sum((1, 2, 3))
        denom = (prob + target).sum((1, 2, 3))
        terms["dice"].append((1 - (2 * intersection + 1) / (denom + 1)).mean() * valid)
        small = F.adaptive_max_pool2d(prediction["spatial_logits"], (64, 64))
        terms["spatial"].append(
            F.binary_cross_entropy_with_logits(small, label["spatial_target"].to(device))
            * float(label["spatial_valid"])
        )
        vis = prediction["visibility_logit"]
        terms["visibility"].append(
            F.binary_cross_entropy_with_logits(vis, vis.new_full(vis.shape, label["visibility"]))
            * float(label["visibility_valid"])
        )
        terms["coordinate"].append(
            F.smooth_l1_loss(prediction["coordinates"], label["coordinates"].to(device))
            * float(label["coordinate_valid"])
        )
        terms["morphology"].append(
            F.smooth_l1_loss(prediction["morphology"][:, :8], label["morphology"].to(device)[:, :8])
            * float(label["morphology_valid"])
        )
        terms["roi"].append(
            (prob * (1 - label["roi"].to(device))).mean() * float(label["roi_valid"])
        )
    # 분모는 전체5시점이 아니라 실제로 지도 가능한 시점 수입니다.
    valid_names = {
        "mask": "mask_valid",
        "dice": "mask_valid",
        "spatial": "spatial_valid",
        "visibility": "visibility_valid",
        "coordinate": "coordinate_valid",
        "morphology": "morphology_valid",
        "roi": "roi_valid",
    }
    losses = {
        key: sum(values) / max(1, sum(bool(v[valid_names[key]]) for v in labels))
        for key, values in terms.items()
    }
    tokens = result["tokens"]
    losses["consistency"] = (
        1 - F.cosine_similarity(tokens, tokens.mean(1, keepdim=True), dim=-1)
    ).mean()
    total = zero + sum(
        weights.get(key, 0) * value for key, value in losses.items() if weights.get(key, 0) != 0
    )
    return total, losses
