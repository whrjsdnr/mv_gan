"""라벨의 유효성으로 모든 항을 제한합니다. 미확인 좌표 대응을 정답으로 만들지 않습니다.

마스크 항은 bce/focal, 영역 항은 dice/tversky를 선택할 수 있습니다. pos_weight는 실제
Train 유효 픽셀 분포에서 계산한 값을 설정으로 전달해야 하며, 코드가 임의로 만들지 않습니다.
"""

import torch
from torch.nn import functional as F

from .debug_losses import segmentation_loss


def masked_mean(values, valid):
    """유효 라벨0개이면 분모를1로 두어 loss0과 연결된 zero gradient를 반환합니다."""
    valid = valid.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1)


def mask_pixel_loss(logits, target, options=None):
    """픽셀 분류 항을 계산합니다. 극단 가중치의 불안정을 볼 수 있게 유효값만 평균합니다."""
    options = options or {}
    kind = options.get("type", "bce")
    pos_weight = options.get("pos_weight")
    if pos_weight is not None and not 0 < float(pos_weight) <= 10000:
        raise ValueError("pos_weight는 실제 Train 픽셀 분포로 계산한 양의 값이어야 합니다.")
    if kind == "bce":
        weight = torch.as_tensor(float(pos_weight), device=logits.device) if pos_weight else None
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    if kind == "focal":
        gamma = float(options.get("gamma", 2.0))
        alpha = options.get("alpha")
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        prob = torch.sigmoid(logits)
        pt = prob * target + (1 - prob) * (1 - target)
        loss = (1 - pt).clamp_min(1e-7) ** gamma * ce
        if alpha is not None:
            alpha = float(alpha)
            if not 0 < alpha < 1:
                raise ValueError("focal alpha는 (0,1)이어야 합니다.")
            loss = loss * (alpha * target + (1 - alpha) * (1 - target))
        return loss.mean()
    raise ValueError(f"지원하지 않는 mask loss: {kind}")


def region_overlap_loss(prob, target, options=None):
    """Dice/Tversky 영역 항을 계산합니다. 빈 정답 마스크는 예측 확률을 0으로 누르는 항이 됩니다."""
    options = options or {}
    kind = options.get("type", "dice")
    smooth = float(options.get("smooth", 1.0))
    intersection = (prob * target).sum((1, 2, 3))
    if kind == "dice":
        denom = (prob + target).sum((1, 2, 3))
        return 1 - (2 * intersection + smooth) / (denom + smooth)
    if kind == "tversky":
        alpha = float(options.get("alpha", 0.5))
        beta = float(options.get("beta", 0.5))
        fp = (prob * (1 - target)).sum((1, 2, 3))
        fn = ((1 - prob) * target).sum((1, 2, 3))
        return 1 - (intersection + smooth) / (intersection + alpha * fp + beta * fn + smooth)
    raise ValueError(f"지원하지 않는 region loss: {kind}")


def spatial_losses(
    result,
    labels,
    weights=None,
    coordinate_supervision="none",
    approximate_consistency=False,
    options=None,
):
    """실제 RGB 마스크 학습과 물리적 cross-view 좌표 지도는 구분합니다.

    좌표 정답이 없는데 coordinate weight를 켜면 실패합니다. consistency는 제품 전역
    벡터의 약한 근사 제약이며 시점 간 픽셀 정렬 손실을 제공하지 않습니다.
    options.mask/region으로 픽셀·영역 손실 종류를 고릅니다. 기본값은 기존 BCE+Dice입니다.
    """
    options = options or {}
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
        if options.get("preset"):
            if weights.get("dice", 0):
                raise ValueError(
                    "preset은 영역 손실을 포함하므로 loss_weights.dice=0으로 중복을 방지하세요."
                )
            terms["mask"].append(
                segmentation_loss(
                    logits, target, kind=options["preset"], pos_weight=options.get("pos_weight")
                )
                * valid
            )
            terms["dice"].append(logits.sum() * 0)
        else:
            terms["mask"].append(mask_pixel_loss(logits, target, options.get("mask")) * valid)
            terms["dice"].append(
                region_overlap_loss(prob, target, options.get("region")).mean() * valid
            )
        small = F.adaptive_max_pool2d(prediction["spatial_logits"], (64, 64))
        # native_presence는 원본의 작은 양성을 보존하는 기존 경로입니다.
        # mask448_pool은448 마스크와 같은 격자를 사용하여 두 지도 신호의 경계 차이를 피합니다.
        policy = options.get("spatial_target_policy", "native_presence")
        if policy == "native_presence":
            spatial_target = label["spatial_target"].to(device)
            spatial_valid = float(label["spatial_valid"])
        elif policy == "mask448_pool":
            spatial_target = F.adaptive_max_pool2d(target, (64, 64))
            spatial_valid = float(label["mask_valid"])
        else:
            raise ValueError("spatial_target_policy는 native_presence/mask448_pool이어야 합니다.")
        terms["spatial"].append(
            F.binary_cross_entropy_with_logits(small, spatial_target) * spatial_valid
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
        "spatial": "mask_valid"
        if options.get("spatial_target_policy") == "mask448_pool"
        else "spatial_valid",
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
    # Multi-scale deep supervision: 보조 해상도 logit이 있으면 같은 영역 손실로 지도합니다.
    aux_weight = float(options.get("deep_supervision_weight", 0.0))
    losses["deep_supervision"] = zero
    if aux_weight and any("aux_mask_logits" in p for p in result["views"]):
        aux_terms = []
        for prediction, label in zip(result["views"], labels):
            if "aux_mask_logits" not in prediction:
                continue
            target = label["mask"].to(prediction["mask_logits"].device)
            valid = float(label["mask_valid"])
            for aux in prediction["aux_mask_logits"]:
                size = aux.shape[-2:]
                small_target = (
                    F.adaptive_max_pool2d(target, size) if target.shape[-2:] != size else target
                )
                aux_terms.append(
                    (
                        mask_pixel_loss(aux, small_target, options.get("mask"))
                        + region_overlap_loss(
                            torch.sigmoid(aux), small_target, options.get("region")
                        ).mean()
                    )
                    * valid
                )
        if aux_terms:
            known = max(1, sum(bool(v["mask_valid"]) for v in labels))
            losses["deep_supervision"] = sum(aux_terms) / (
                known * len(result["views"][0].get("aux_mask_logits", [1]))
            )
    total = zero + sum(
        weights.get(key, 0) * value for key, value in losses.items() if weights.get(key, 0) != 0
    )
    if aux_weight:
        total = total + aux_weight * losses["deep_supervision"]
    return total, losses
