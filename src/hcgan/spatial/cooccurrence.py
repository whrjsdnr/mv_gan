"""개발자 A: 제공된 마스크의 관측 동시 출현만 계산합니다."""

import numpy as np

from hcgan.contracts import VIEWS


def observed_cooccurrence(visibility_rows):
    """쌍별 양성 동시 관측 수와 분모를 분리하여 UNKNOWN을 음성으로 세지 않습니다."""
    positive = np.zeros((5, 5), int)
    known = np.zeros((5, 5), int)
    for row in visibility_rows:
        for i in range(5):
            for j in range(5):
                if row[i] != "UNKNOWN" and row[j] != "UNKNOWN":
                    known[i, j] += 1
                    positive[i, j] += int(
                        row[i] in ["VISIBLE", "PARTIALLY_VISIBLE"]
                        and row[j] in ["VISIBLE", "PARTIALLY_VISIBLE"]
                    )
    ratio = np.full((5, 5), np.nan)
    np.divide(positive, known, out=ratio, where=known > 0)
    return {
        "view_order": VIEWS,
        "positive": positive,
        "known": known,
        "probability": ratio,
        "interpretation": "관측 동시 출현이며 동일 불량 인스턴스의 기하학적 대응이 아닙니다.",
    }
