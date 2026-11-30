"""원본 Crop에서 직접 448로 변환합니다. 저해상도 제품을 다시 확대하지 않습니다."""

import numpy as np
import torch
from torch.nn import functional as F

SIZE = 448


def transform(rgb, mask, roi, crop, size=SIZE):
    """기존 MV 정책인 RGB bilinear+antialias, mask/ROI nearest를 적용합니다.

    Crop은 원본 XYXY exclusive입니다. 마스크의 다계조 의미는 호출자가 기존 정책으로
    해석한 뒤 bool로 넘깁니다. 소실된 마스크를 임의 팽창해 복구하지 않습니다.
    """
    if size != SIZE:
        raise ValueError("최종 제품 해상도는 448이어야 합니다. Patch 검증과 혼동하지 마세요.")
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = map(int, crop)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("원본 Crop 범위를 벗어났습니다.")
    if roi.shape != (h, w) or (mask is not None and mask.shape != (h, w)):
        raise ValueError("원본 RGB/ROI/mask shape가 다릅니다.")
    image = torch.tensor(rgb[y0:y1, x0:x1].transpose(2, 0, 1), dtype=torch.float32)[None] / 255
    image = F.interpolate(
        image, size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True
    ).clamp(0, 1)

    def nearest(a):
        return F.interpolate(
            torch.tensor(a[y0:y1, x0:x1], dtype=torch.float32)[None, None],
            size=(SIZE, SIZE),
            mode="nearest",
        ).bool()

    r = nearest(roi)
    m = nearest(mask) if mask is not None else torch.zeros_like(r)
    cropped = mask[y0:y1, x0:x1] if mask is not None else None
    before = int(cropped.sum()) if cropped is not None else 0
    sx, sy = SIZE / (x1 - x0), SIZE / (y1 - y0)
    flags = {
        "mask_pixels_before": before,
        "mask_pixels_448": int(m.sum()),
        "mask_erased": bool(before and not m.any()),
        "crop_removed_pixels": int(mask.sum() - before) if mask is not None else 0,
        "original_shape": [h, w],
        "crop": list(crop),
        "padding_lrtb": [0, 0, 0, 0],
        "rgb_interpolation": "BILINEAR_ALIGN_FALSE_ANTIALIAS_TRUE",
        "mask_interpolation": "NEAREST",
        "original_to_patch": [
            [sx, 0, -x0 * sx],
            [0, sy, -y0 * sy],
            [0, 0, 1],
        ],
    }
    return image, m, r, flags


def coordinate_channels(device="cpu"):
    """제품 448 좌표의 x/y를 [-1,1] 채널로 제공합니다. 물리 표면 좌표가 아닙니다."""
    axis = torch.linspace(-1, 1, SIZE, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([x, y])[None]


def normalized_bbox(mask):
    """실제 bool 마스크의 중심/너비/높이를 정규화합니다. 빈 마스크는 지도하지 않습니다."""
    y, x = np.nonzero(mask)
    if not len(x):
        return np.zeros(4, np.float32), False
    h, w = mask.shape
    return np.array(
        [
            (x.min() + x.max() + 1) / (2 * w),
            (y.min() + y.max() + 1) / (2 * h),
            (x.max() + 1 - x.min()) / w,
            (y.max() + 1 - y.min()) / h,
        ],
        np.float32,
    ), True


def localize_heatmap(full_heat, original_shape, crop, grid=64):
    """공통 계약의 원본 전체64 prior를 원본 좌표로 되돌린 후 같은 Crop으로 정렬합니다.

    RGB를 저해상도로 바꾸는 함수가 아닙니다. 숫자 prior만 명시된 원본→Crop 좌표로 옮깁니다.
    """
    import cv2

    h, w = map(int, original_shape)
    x0, y0, x1, y1 = map(int, crop)
    if full_heat.shape != (5, 64, 64) or not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("히트맵 좌표/shape 계약이 맞지 않습니다.")
    return np.stack(
        [
            cv2.resize(
                cv2.resize(channel, (w, h), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1],
                (grid, grid),
                interpolation=cv2.INTER_NEAREST,
            )
            for channel in full_heat
        ]
    ).astype(np.float32)
