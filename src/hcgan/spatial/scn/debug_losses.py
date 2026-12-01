"""실제 유효 Train 픽셀의 비율을 사용하는 진단용 마스크 손실입니다."""

import math

import torch
from torch.nn import functional as F

PRESETS = (
    "bce",
    "weighted_bce",
    "dice",
    "focal",
    "tversky",
    "weighted_bce_dice",
    "balanced_bce_dice",
    "bce_dice",
    "focal_tversky",
)


def segmentation_loss(
    logits,
    target,
    valid=None,
    *,
    kind="weighted_bce_dice",
    pos_weight=None,
    gamma=2.0,
    alpha=0.3,
    beta=0.7,
):
    """입력은 같은 Shape의 logit/정답/유효 픽셀입니다. UNKNOWN은 모든 항에서 제외합니다.

    빈 정답은 유효한 음성 관측입니다. UNKNOWN과 달리 거짓 양성을 억제합니다.
    양성 가중치는 호출자가 실제 Train 유효 픽셀로 계산해야 하며 임의 추정하지 않습니다.
    """
    if (
        not all(math.isfinite(v) for v in (gamma, alpha, beta))
        or gamma < 0
        or min(alpha, beta) < 0
        or alpha + beta <= 0
    ):
        raise ValueError("Focal/Tversky 계수는 유한한 비음수이며 alpha+beta>0이어야 합니다.")
    if kind not in PRESETS:
        raise ValueError(f"지원하지 않는 손실: {kind}")
    if logits.shape != target.shape:
        raise ValueError("logit과 정답 Shape가 다릅니다.")
    keep = torch.ones_like(target, dtype=torch.bool) if valid is None else valid.bool()
    if keep.shape != target.shape:
        raise ValueError("유효 픽셀 Shape가 다릅니다.")
    if not keep.any():
        return logits[keep].sum() * 0
    z, y = logits[keep], target[keep]
    p = z.sigmoid()
    if kind == "balanced_bce_dice":
        positive = y > 0.5
        negative = ~positive

        ce = F.binary_cross_entropy_with_logits(
            z, y, reduction="none"
        )

        if not positive.any():
            return ce.mean()

        pos_loss = ce[positive].mean()

        if negative.any():
            neg_loss = ce[negative].mean()
            bce = 0.5 * pos_loss + 0.5 * neg_loss
        else:
            bce = pos_loss

        intersection = (p * y).sum()
        dice = 1 - (
            (2 * intersection + 1)
            / (p.sum() + y.sum() + 1)
        )

        return bce + dice

    components = []
    if kind in ("bce", "bce_dice", "weighted_bce", "weighted_bce_dice"):
        weight = None
        if kind not in ("bce", "bce_dice"):
            if pos_weight is None or not 0 < float(pos_weight) < float("inf"):
                raise ValueError("Weighted BCE에는 실제 Train 유효 픽셀의 pos_weight가 필요합니다.")
            weight = z.new_tensor(float(pos_weight))
        components.append(F.binary_cross_entropy_with_logits(z, y, pos_weight=weight))
    if kind in ("focal", "focal_tversky"):
        ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        pt = torch.where(y.bool(), p, 1 - p)
        components.append(((1 - pt).pow(gamma) * ce).mean())
    intersection = (p * y).sum()
    if kind in ("dice", "bce_dice", "weighted_bce_dice"):
        components.append(1 - (2 * intersection + 1) / (p.sum() + y.sum() + 1))
    if kind in ("tversky", "focal_tversky"):
        fp, fn = (p * (1 - y)).sum(), ((1 - p) * y).sum()
        components.append(1 - (intersection + 1) / (intersection + alpha * fp + beta * fn + 1))
    return sum(components)
