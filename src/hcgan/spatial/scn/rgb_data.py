"""RGB 사전학습의 실제 유효 픽셀 분포를 원본 마스크만 순차 읽어 계산합니다."""

import numpy as np

from hcgan.common import guard
from hcgan.data import source
from hcgan.geometry import decode_mask, read


def pixel_distribution(dataset, selected_view=None):
    """ROI는 사용하지 않습니다. UNKNOWN과 완전 소실/잘린 양성을 분모에서 제외합니다."""
    positive = valid = known = unknown = 0
    for product in dataset.products:
        guard()
        for row in dataset.rows(product["product_id"]):
            if selected_view and row["view"] != selected_view:
                continue
            if not row["mask_path"]:
                if row["status"] == "OK":
                    valid += 448 * 448
                    known += 1
                else:
                    unknown += 1
                continue
            raw = decode_mask(read(source(dataset.state["data_root"], row["mask_path"]), True))
            x0, y0, x1, y1 = [row[k] for k in ("x0", "y0", "x1", "y1")]
            crop = raw[y0:y1, x0:x1]
            ys = (np.arange(448) * crop.shape[0] / 448).astype(int)
            xs = (np.arange(448) * crop.shape[1] / 448).astype(int)
            mask = crop[ys[:, None], xs[None, :]]
            if raw.any() and not mask.any():
                unknown += 1
                continue
            positive += int(mask.sum())
            valid += mask.size
            known += 1
    return {
        "positive_pixels": positive,
        "valid_pixels": valid,
        "negative_pixels": valid - positive,
        "known_views": known,
        "unknown_views": unknown,
        "positive_fraction": positive / max(1, valid),
        "pos_weight": (valid - positive) / positive if positive else None,
        "coordinate": "CROP_448_FULL_LABELLED_IMAGE",
        "roi_used": False,
    }
