"""이미지 수와 무관하게 메모리가 일정한 픽셀 분할 통계입니다."""

import numpy as np


class PixelMetrics:
    """65,536개 확률 구간으로 AP를 근사합니다. 이진 지표는 원래 float32/임계값0.5로 정확히 계산합니다."""

    def __init__(self, bins=65536):
        self.bins = bins
        self.positive = np.zeros(bins, np.int64)
        self.negative = np.zeros(bins, np.int64)
        self.tp = self.fp = self.fn = self.views = 0

    def update(self, prob, target):
        """한 이미지의 유효 픽셀만 전달합니다. 원본 배열/이미지를 보관하지 않습니다."""
        p = np.asarray(prob, dtype=np.float32).ravel()
        y = np.asarray(target, dtype=bool).ravel()
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("확률/정답 Shape 또는 유한값 오류")
        pred = p > 0.5
        self.tp += int((pred & y).sum())
        self.fp += int((pred & ~y).sum())
        self.fn += int((~pred & y).sum())
        self.views += 1
        index = np.clip((p * self.bins).astype(np.int64), 0, self.bins - 1)
        self.positive += np.bincount(index[y], minlength=self.bins)
        self.negative += np.bincount(index[~y], minlength=self.bins)

    def result(self):
        """GT 양성이 없으면 AP는None입니다. 정답 없음/UNKNOWN을 성능1로 만들지 않습니다."""
        tp, fp, fn = self.tp, self.fp, self.fn
        positive = int(self.positive.sum())
        total = positive + int(self.negative.sum())
        cumulative_tp = np.cumsum(self.positive[::-1])
        cumulative_count = np.cumsum((self.positive + self.negative)[::-1])
        precision = cumulative_tp / np.maximum(1, cumulative_count)
        ap = float((self.positive[::-1] * precision).sum() / positive) if positive else None
        return {
            "known_views": self.views,
            "valid_pixels": total,
            "positive_pixels": positive,
            "positive_fraction": positive / max(1, total),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "iou": tp / max(1, tp + fp + fn),
            "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "auprc": ap,
            "auprc_method": f"HISTOGRAM_{self.bins}_BINS",
            "probability_resolution": 1 / self.bins,
        }
