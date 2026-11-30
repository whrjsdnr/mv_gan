"""기존 실제 형태와 샘플러를448 조건 생성에 재사용합니다. 생성 조건은 학습 정답이 아닙니다."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from hcgan.common import dump, output
from hcgan.geometry import bbox, decode_mask, read
from hcgan.morphology import transform
from hcgan.spatial import sample

from .data import SpatialDataset
from .preprocess import localize_heatmap


def sample_condition(prepared, product_id, view, source_mask, policy, destination, seed=42):
    """448 ROI와 전체 불량 footprint 포함을 검사합니다. UNKNOWN 위치는 기존 sampler가 제외합니다."""
    data = SpatialDataset(prepared, "internal_validation")
    index = next((i for i, p in enumerate(data.products) if p["product_id"] == product_id), None)
    if index is None:
        raise ValueError("내부 검증 제품 ID가 없습니다.")
    j = int(view[1:]) - 1
    frame = next(f for k, f in enumerate(data.iter_views(index)) if k == j)
    with np.load(data.folder / f"heatmaps/{frame['row']['category']}/{view}.npz") as z:
        pos = z["positive"]
        known = z["known"]
        h = np.zeros((64, 64), np.float32)
        np.divide(pos, known, out=h, where=known > 0)
        conf = np.minimum(known / 5, 1)
        arrays = np.stack([h, known, pos, conf, known > 0]).astype(np.float32)
    aligned = localize_heatmap(
        arrays, frame["transform"]["original_shape"], frame["transform"]["crop"], 448
    )
    roi = frame["roi"][0, 0].numpy().astype(bool)
    maps = {
        "defect_probability": aligned[0],
        "occupancy_known": aligned[1],
        "occupancy_positive": aligned[2],
        "confidence_map": aligned[3],
        "roi_mask": roi & aligned[4].astype(bool),
    }
    raw = decode_mask(read(source_mask, True))
    small = cv2.resize(raw.astype(np.uint8), (448, 448), interpolation=0) > 0
    if not small.any():
        raise ValueError("448 nearest 변환에서 실제 형태가 소실되었습니다.")
    x0, y0, x1, y1 = bbox(small)
    footprint = small[y0:y1, x0:x1]
    x, y = sample(maps, policy, footprint=footprint, seed=seed)[0]
    hh, ww = footprint.shape
    target = np.zeros((448, 448), bool)
    target[y - hh // 2 : y - hh // 2 + hh, x - ww // 2 : x - ww // 2 + ww] = footprint
    if (target & ~roi).any():
        raise ValueError("마스크 전체의 ROI 검증에 실패했습니다.")
    folder = output(Path(destination) / "condition.json").parent
    if (folder / "target_mask.png").exists():
        raise ValueError("기존 조건을 덮지 않습니다.")
    Image.fromarray(target.astype(np.uint8) * 255).save(folder / "target_mask.png")
    result = {
        "policy": policy,
        "source": "EXISTING_REAL_MASK_FOOTPRINT",
        "position": [int(x), int(y)],
        "bbox": bbox(target),
        "area_ratio": float(target.mean()),
        "seed": seed,
        "status": "REVIEW_REQUIRED",
        "scope": "REQUEST_CONDITION_NOT_GROUND_TRUTH",
        "counterfactual": policy in ["rare", "unseen"],
        "physical_rules": "NO_VERIFIED_PART_RULES_AVAILABLE",
    }
    dump(folder / "condition.json", result)
    return result


def morphology_condition(source_mask, destination, scale=1.0, angle=0.0, operation=None, seed=42):
    """실제 마스크 변형만 기본 제공하며 결과를 원래 데이터셋 정답에 편입하지 않습니다."""
    raw = decode_mask(read(source_mask, True))
    m = cv2.resize(raw.astype(np.uint8), (448, 448), interpolation=0) > 0
    result = transform(m, scale=scale, angle=angle, operation=operation, seed=seed)
    if not result.any():
        raise ValueError("형태 변환 후 마스크가 소실되었습니다.")
    folder = output(Path(destination) / "condition.json").parent
    if (folder / "mask.png").exists():
        raise ValueError("기존 형태 조건을 덮지 않습니다.")
    Image.fromarray(result.astype(np.uint8) * 255).save(folder / "mask.png")
    info = {
        "source_mask": str(source_mask),
        "scale": scale,
        "angle": angle,
        "operation": operation,
        "seed": seed,
        "scope": "EXTERNAL_MORPHOLOGY_CONDITION_NOT_GROUND_TRUTH",
        "image_shape": [448, 448],
    }
    dump(folder / "condition.json", info)
    return info
