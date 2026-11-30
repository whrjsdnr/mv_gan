"""제품 외곽 후보, 학습 유효 영역, 생성 허용 영역을 분리합니다.

GT는 제품 ROI 계산에 받지 않습니다. 색상 기반 외곽 후보는 실제 재질 표면의 정답이 아니므로
생성 영역은 사람이 검수하기 전까지 비워 둡니다. 학습 유효성은 ROI가 아니라 라벨 상태로 정합니다.
"""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

ROI_VERSION = "rgb-silhouette-v1"


def product_regions(rgb):
    """RGB만 받아 외곽/불확실한 내부/생성 후보를 반환합니다. 검수 없는 생성은 허용하지 않습니다."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    background = np.median(border, axis=0)
    noise = np.linalg.norm(border - background, axis=1)
    center = float(np.median(noise))
    mad = float(np.median(np.abs(noise - center)))
    threshold = max(6.0, center + 6 * max(mad, 1.0))
    distance = np.linalg.norm(lab - background, axis=2)
    foreground = (distance > threshold).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.007) | 1)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    product = np.zeros((h, w), bool)
    status = "REVIEW_REQUIRED"
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        dominant = (labels == largest).astype(np.uint8)
        radius = max(3, int(min(h, w) * 0.02) | 1)
        nearby = cv2.dilate(dominant, np.ones((radius, radius), np.uint8)).astype(bool)
        for i in range(1, n):
            component = labels == i
            if stats[i, cv2.CC_STAT_AREA] >= max(16, h * w * 0.0002) and (component & nearby).any():
                product |= component
        # 내부 흰 부분이 곧 제품 외부라는 잘못된 가정을 제거합니다. 실제 구멍 여부는 별도 검수합니다.
        product = binary_fill_holes(product)
    if not 0.01 < float(product.mean()) < 0.98:
        status = "UNRELIABLE_PRODUCT_CANDIDATE"
    material = product & foreground.astype(bool)
    candidate = cv2.erode(material.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return {
        "product_roi": product,
        "material_evidence": material,
        "uncertain_interior": product & ~material,
        "generation_candidate": candidate,
        "generation_roi": np.zeros_like(product),
        "status": status,
        "version": ROI_VERSION,
        "threshold": threshold,
        "generation_status": "BLOCKED_PENDING_INDEPENDENT_SURFACE_REVIEW",
    }


def valid_learning_region(mask, known):
    """관측된 mask이면 배경까지 유효, UNKNOWN이면 전부 무효입니다. 제품 ROI와 결합하지 않습니다."""
    return np.full(mask.shape, bool(known), dtype=bool)
